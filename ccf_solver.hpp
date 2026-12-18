#pragma once
#include "ccf_expand.hpp"

namespace app::ccf {
struct Context {
    Batch& batch;
    const Options& opt;
    Model m;
    map<string,Family> families;
    set<string> validParameters;
    using CacheKey=std::tuple<string,Mask,vector<double>>;
    map<CacheKey,Table> tables;
    size_t hits=0,words=0;
    void prepare() {
        auto validation=audit(m);
        if(m.errors) {
            for(auto& x:validation.at("issues")) if(x.at("severity")=="error")
                throw runtime_error("CCF input rejected: "+x.dump()+" (run --ccf-audit)");
        }
        require(validation.at("overlap_members").empty(),"overlapping CCF groups require a dependence model");
        require(!m.counts.count("correlation_not_audited") || opt.independentGroups,
                "XML correlation is unsupported; --independent-ccf-groups explicitly assumes group independence");
        for(auto& [key,g]:m.groups) {
            auto f=family(m,key,opt);
            if(f.first) {
                for(auto& p:f.first->parameters) if(!p.ref.empty()) validParameters.insert(p.ref);
                for(auto& e:f.events) for(auto tf:e.offsets) if(tf && !tf->ref.empty()) validParameters.insert(tf->ref);
                for(auto& p:g.parameters) if(!p.ref.empty()) validParameters.insert(p.ref);
            }
            families.emplace(key,std::move(f));
        }
    }
    void submit(Layout& src,Binding b,Json info,vector<string> missing,const set<string>& fixed,const Patch& changes) {
        for(auto& [k,v]:changes) {
            if(m.memberGroups.count(k)) throw runtime_error("use "+*m.memberGroups.at(k).begin()+" to override group Q_total instead of "+k);
            if(starts(k,"param:")) require(validParameters.count(k)!=0,"unknown CCF parameter "+k);
            if(starts(k,"ccf_event:")) require(!m.causes.at(k).group.empty(),"unlinked cause "+k);
        }
        missing.erase(std::remove_if(missing.begin(),missing.end(),[&](auto& k){return m.memberGroups.count(k)!=0;}),missing.end());
        Layout l;
        if(batch.gradient)l.index=src.index;
        l.graph=src.graph;
        l.edges=src.edges;
        int maxOrder=0,count=0,events=0;
        set<string> active;
        for(auto& [k,i]:src.index) {
            auto it=m.memberGroups.find(k);
            if(it!=m.memberGroups.end() && !fixed.count(k)) active.insert(*it->second.begin());
        }
        bool topologyOnly=batch.planOnly || !missing.empty();
        for(auto& k:active) {
            auto& f=families.at(k);
            if(!batch.planOnly && f.first && !supportedBasis(f.first->model))
                throw runtime_error("unsupported RS reliability model "+f.first->model+" in "+k);
            auto p=project(f,src,fixed);
            ++count;
            maxOrder=std::max(maxOrder,int(p.nodes.size()));
            events+=int(p.events.size());
            vector<double> q;
            if(!topologyOnly) {
                q=quantify(f,opt,changes);
                if(opt.rsDetails) for(size_t i=0;i<q.size();++i)
                    info["rs_causes"][f.events[i].key]=q[i];
            }
            if(opt.ccfMode=="expand") {
                if(batch.gradient) {
                    int next=int(l.graph.nodes.size());
                    for(auto& entry:p.events)
                        require(l.index.emplace(f.events[entry.first].key,next++).second,"CCF cause name collides with model ID");
                }
                expand(l,b,p,q,topologyOnly);
            } else {
                require(int(p.nodes.size())<=opt.maxOrder,"joint order exceeds --ccf-max-order in "+k);
                l.graph.joint.push_back(p.nodes);
                if(!topologyOnly) {
                    auto [it,created]=tables.try_emplace(CacheKey{k,p.active,std::move(q)});
                    if(opt.rsDetails) info["rs_table_cache"][k]=created?"built":"hit";
                    if(created) {
                        auto size=size_t(1)<<p.nodes.size();
                        require(words+size<=(size_t(1)<<26),"CCF table cache exceeds 512 MiB; split sample batch");
                        it->second=distribution(p,std::get<2>(it->first));
                        words+=size;
                    } else ++hits;
                    b.joint.push_back(it->second);
                    for(int node:p.nodes) b.value[node]=-1;
                }
            }
        }
        info["ccf_groups"]=count;
        info["ccf_causes"]=events;
        info["ccf_max_order"]=maxOrder;
        validate(l.graph);
        batch.submitRaw(l,std::move(b),std::move(info),missing,fixed);
    }
    Json process(const Path& file,bool rs,RsReader* loaded=nullptr) {
        RsReader local;
        auto& reader=loaded?*loaded:local;
        if(rs) {
            reader.keepCcf=reader.withSolver=true;
            if(!loaded) readRs(reader,file,batch.profile);
            loadObjects(m,reader.root.at("objects"));
            if(opt.draws || !opt.values.empty() || !opt.samples.empty()) {
                const auto& objects=reader.root.at("objects");
                for(auto& [key,member]:m.basics) if(member.group.empty() && (opt.draws || member.model!="frequency")) {
                    auto& node=objects.at(key);
                    if(node.contains("parameters")) for(auto& p:node.at("parameters")) {
                        auto ref=optionalRef(p,"parameter_ref");
                        if(!ref.empty()) validParameters.insert(ref);
                    }
                }
            }
        } else loadXml(m,file,batch.profile);
        prepare();
        batch.transform=[&](Layout& l,Binding b,Json info,vector<string> missing,const set<string>& fixed,const Patch& changes){
            submit(l,std::move(b),std::move(info),std::move(missing),fixed,changes);
        };
        if(rs) addRsObjects(batch,opt,reader);
        else addXml(batch,file);
        batch.transform={};
        batch.mode=rs?"RS CCF, conditional on initiator, logical success":"static fault trees with CCF";
        return {{"source",file.filename().u8string()},{"groups",families.size()},{"warnings",m.counts},
                {"cached_tables",tables.size()},{"cache_hits",hits},{"table_bytes",8*words}};
    }
};
} // namespace app::ccf
