#pragma once
// Included by rs_input.hpp after RsModel. All added objects are request-local.
namespace app {
inline string consequenceKey(const Json& objects,const string& target) {
    if(starts(target,"consequence:") && objects.contains(target)) return target;
    string key;
    for(auto& x:objects.items()) if(starts(x.key(),"consequence:") && x.value().at("id")==target) {
        require(key.empty(),"ambiguous consequence name; use consequence:ID");
        key=x.key();
    }
    require(!key.empty(),"unknown consequence "+target);
    return key;
}

// Bind the source case once. Approximation, cutoffs and success-module
// treatment belong to the RS MCS algorithm and are reported, not inferred.
inline Json resolveConsequenceCase(const Json& objects,Options& opt) {
    string selected;
    const Json* record=nullptr;
    for(auto& item:objects.items()) if(starts(item.key(),"consequence:") && item.value().contains("analysis_cases")) {
        for(auto& c:item.value().at("analysis_cases")) if(c.at("Type")=="33" && c.at("Num")==opt.rsCase) {
            require(!record,"ambiguous RS consequence case "+opt.rsCase);
            record=&c;
            selected=item.key();
        }
    }
    require(record,"unknown RS consequence case "+opt.rsCase);
    require(!record->value("has_case_boundary",false),"unresolved global boundary at case "+opt.rsCase);
    require(opt.consequence.empty() || consequenceKey(objects,opt.consequence)==selected,"case and consequence disagree");
    opt.consequence=selected;
    require(record->contains("mcs_setups") && record->at("mcs_setups").is_array() &&
            record->at("mcs_setups").size()==1,"need one active MCS setup; re-export the model or supply --consequence and --hours");
    auto& setup=record->at("mcs_setups").at(0);
    opt.hours=parseDouble(field(setup,"Time"));
    require(*opt.hours>=0,"negative RS setup time");
    string include=field(setup,"IncCCF");
    require(include=="-1" || include=="1" || include=="0","unknown IncCCF value");
    const bool enabled=include!="0";
    if(enabled && opt.ccfMode=="off" && !opt.explicitCcfOff) opt.ccfMode="joint";
    require(!opt.rsDetails || opt.ccfMode!="off","--rs-details requires --ccf joint or expand");
    return {{"number",opt.rsCase},{"target",selected},{"setup",setup},
        {"ccf_overridden",enabled!=(opt.ccfMode!="off")},{"method","Boolean union with frequency initiators"},
        {"mcs_approximation_applied",false},{"mcs_cutoffs_applied",false},{"mcs_negation_policy_applied",false}};
}

class ConsequenceBuilder {
    // A literal is an original event key and its logical negation flag.
    using Term=map<string,bool>;
    struct Source {
        string boundary;
        map<string,bool> clamps;
        set<Term> terms;
        size_t candidates=0,contradictions=0,duplicateInputs=0,duplicateTerms=0;
    };
    Json& g;
    const Options& opt;
    Batch& batch;
    RsModel& rs;
    map<string,vector<string>> producers;
    map<string,Source> sources;
    set<string> active,defaults;
    size_t serial=0,visits=0;
    string unit;
    bool haveUnit=false;

    string fresh(const string& prefix) {
        string id;
        do {id=prefix+"__TN_"+std::to_string(++serial);} while(g.contains(id));
        return id;
    }
    map<string,bool> boundary(const string& key) const {
        map<string,bool> values;
        if(key.empty()) return values;
        for(auto& a:g.at(key).at("assignments")) {
            auto k=field(a,"event_ref");
            require(g.contains(k) && (starts(k,"basic:") || starts(k,"gate:")),"unsupported boundary input "+k);
            bool v=booleanValue(a.at("value"))!=0;
            require(values.emplace(k,v).second || values.at(k)==v,"conflicting boundary "+key);
        }
        return values;
    }
    void registerUnit(const Json& event) {
        string value;
        for(auto& p:event.at("parameters")) {
            auto ref=ccf::optionalRef(p,"parameter_ref");
            if(ref.empty()) continue;
            auto& param=g.at(ref);
            if(param.at("parameter")!="frequency" || !param.contains("rs")) continue;
            const auto& meta=param.at("rs");
            if(meta.contains("Unit") && !meta.at("Unit").is_null()) {
                auto& u=meta.at("Unit");
                value=u.is_string()?u.get<string>():u.dump();
            }
        }
        require(!haveUnit || unit==value,"incompatible or missing initiating frequency units");
        unit=value;
        haveUnit=true;
    }
    void expand(const string& key,Term term,bool impossible,size_t repeated) {
        require(++visits<=1000000,"too many linked RS paths at "+key);
        if(starts(key,"consequence:")) {
            require(active.size()<256,"RS consequence nesting exceeds 256 at "+key);
            require(active.insert(key).second,"cyclic consequence reference at "+key);
            auto it=producers.find(key);
            require(g.contains(key) && it!=producers.end() && !it->second.empty(),
                    "no source sequences for "+key+"; use the complete RS export");
            if(g.at(key).contains("source_sequence_count"))
                require(g.at(key).at("source_sequence_count")==it->second.size(),"incomplete sequence export for "+key);
            for(auto& seq:it->second) expand(seq,term,impossible,repeated);
            active.erase(key);
            return;
        }
        auto& path=g.at(key).at("path");
        require(path.is_array() && !path.empty() && path.at(0).at("outcome")=="initiating","invalid linked path "+key);
        auto ie=field(path.at(0),"input_ref");
        auto bc=ccf::optionalRef(path.at(0),"bc_ref");
        for(size_t i=1;i<path.size();++i) {
            const auto& step=path.at(i);
            const auto& chosen=branchInput(step,key);
            if(&chosen!=&step || step.value("resolution","")=="default_alt_1")
                defaults.insert(key+"/"+std::to_string(i));
            auto ref=field(chosen,"input_ref");
            require(g.contains(ref) && (starts(ref,"gate:") || starts(ref,"basic:")),"invalid event "+ref+" at "+key);
            require(boundary(ccf::optionalRef(chosen,"bc_ref")).empty(),"unsupported local branch boundary at "+key);
            auto outcome=field(step,"outcome");
            require(outcome=="success" || outcome=="failure","unsupported outcome at "+key);
            bool neg=outcome=="success";
            if(neg && opt.ignoreSuccess) continue;
            auto [it,inserted]=term.emplace(ref,neg);
            if(!inserted) {
                if(it->second!=neg) impossible=true;
                else ++repeated;
            }
        }
        if(starts(ie,"consequence:")) {
            require(boundary(bc).empty(),"unsupported boundary across linked trees at "+key);
            expand(ie,std::move(term),impossible,repeated);
            return;
        }
        require(starts(ie,"basic:") && g.contains(ie) && g.at(ie).at("model")=="frequency",
                "consequence requires a frequency initiator at "+key);
        auto& init=g.at(ie);
        require(!term.count(ie) && init.value("state","normal")=="normal","invalid frequency state at "+key);
        auto& src=sources[ie];
        auto clamps=boundary(bc);
        require(!clamps.count(ie),"cannot clamp initiating frequency "+ie);
        if(!src.candidates) {
            src.boundary=bc;
            src.clamps=clamps;
            registerUnit(init);
        } else require(src.clamps==clamps,"different boundary conditions for initiator "+ie);
        ++src.candidates;
        src.duplicateInputs+=repeated;
        if(impossible) ++src.contradictions;
        else if(!src.terms.insert(std::move(term)).second) ++src.duplicateTerms;
    }
    // Only split sums with a proof of disjointness. Terms without a
    // complementary literal are connected, even if they look independent.
    static bool exclusive(const Term& a,const Term& b) {
        for(auto& [k,neg]:a) {
            auto other=b.find(k);
            if(other!=b.end() && other->second!=neg) return true;
        }
        return false;
    }
    using Block=vector<const Term*>;
    static vector<Block> partition(const set<Term>& terms) {
        Block rows;
        for(auto& term:terms) rows.push_back(&term);
        if(rows.empty()) return {{}};
        if(rows.size()>4096) return {rows}; // fall back to the exact Boolean union
        std::sort(rows.begin(),rows.end(),[](auto a,auto b){return a->size()<b->size();});
        Block kept;
        for(auto row:rows) {
            bool absorbed=false;
            for(auto subset:kept) {
                if(subset->size()==row->size()) break;
                if(std::includes(row->begin(),row->end(),subset->begin(),subset->end())) {absorbed=true;break;}
            }
            if(!absorbed) kept.push_back(row);
        }
        vector<Block> result;
        while(!kept.empty()) {
            Block component{kept.back()};
            kept.pop_back();
            for(size_t i=0;i<component.size();++i) {
                for(size_t j=0;j<kept.size();) {
                    if(exclusive(*component[i],*kept[j])) {++j;continue;}
                    component.push_back(kept[j]);
                    kept[j]=kept.back();
                    kept.pop_back();
                }
            }
            result.push_back(std::move(component));
        }
        return result;
    }
    string gate(const char* op,const Term& literals) {
        auto key=fresh("gate:");
        Json inputs=Json::array();
        for(auto& [ref,neg]:literals) inputs.push_back({{"event_ref",ref},{"negated",neg}});
        g[key]={{"id",key},{"operator",op},{"inputs",std::move(inputs)}};
        return key;
    }
    void emit(const string& target,const string& ie,const Source& src,const Block& block,
              size_t index,size_t blocks,size_t retained) {
        Json path=Json::array();
        auto edge=[&](const string& ref,const string& outcome,Json bc=nullptr) {
            path.push_back({{"input_ref",ref},{"outcome",outcome},{"bc_ref",bc}});
        };
        edge(ie,"initiating",src.boundary.empty()?Json(nullptr):Json(src.boundary));
        if(block.empty()) {
            // Preserve an explicitly zero result for an entirely impossible source.
            auto zero=fresh("basic:");
            g[zero]={{"id",zero},{"model","probability"},{"state","false"}};
            edge(zero,"failure");
        } else if(block.size()==1) {
            for(auto& [k,neg]:*block.front()) edge(k,neg?"success":"failure");
        } else {
            Term alternatives;
            for(auto term:block) alternatives.emplace(gate("AND",*term),false);
            edge(gate("OR",alternatives),"failure");
        }
        auto job=fresh("seq:");
        g[job]={{"id",field(g.at(target),"id")},{"tree_id","union"},{"sequence_no",index},{"path",std::move(path)}};
        size_t start=batch.meta.size();
        rs.sequence(job);
        g.erase(job);
        for(size_t i=start;i<batch.meta.size();++i) {
            auto& row=batch.meta[i];
            row["key"]=target;
            row["initiator"]=ie;
            row["component"]=index;
            row["component_paths"]=block.size();
            if(index==1) row["source_summary"]={{"components",blocks},{"candidate_paths",src.candidates},
                {"contradictions",src.contradictions},{"duplicate_inputs",src.duplicateInputs},
                {"duplicate_paths",src.duplicateTerms},{"absorbed_paths",src.terms.size()-retained},
                {"retained_paths",retained}};
        }
    }
public:
    ConsequenceBuilder(Json& graph,const Options& o,Batch& b,RsModel& solver):g(graph),opt(o),batch(b),rs(solver) {
        for(auto& item:g.items()) if(starts(item.key(),"seq:")) {
            set<string> seen;
            for(auto& k:ccf::refs(item.value(),"consequence_refs"))
                if(seen.insert(k).second) producers[k].push_back(item.key());
        }
    }
    void submit(const string& target) {
        sources.clear();defaults.clear();visits=0;haveUnit=false;
        expand(target,{},false,0);
        size_t first=batch.meta.size();
        for(auto& [ie,src]:sources) {
            auto blocks=partition(src.terms);
            // Mutually exclusive paths can yield additional signed prime
            // implicants across their union. Do not rank blocks separately.
            if(opt.topK&&blocks.size()>1){
                Block all;
                for(auto& b:blocks)all.insert(all.end(),b.begin(),b.end());
                blocks={std::move(all)};
            }
            size_t retained=0;
            for(auto& block:blocks) retained+=block.size();
            for(size_t j=0;j<blocks.size();++j) emit(target,ie,src,blocks[j],j+1,blocks.size(),retained);
        }
        require(batch.meta.size()>first,"empty RS target "+target);
        batch.meta[first]["target_summary"]={{"key",target},{"id",field(g.at(target),"id")},
            {"sequences",starts(target,"seq:")?size_t(1):producers.at(target).size()},
            {"defaulted_steps",defaults.size()},{"frequency_unit_code",unit.empty()?Json(nullptr):Json(unit)},
            {"success",opt.ignoreSuccess?"ignore":"exact"},{"ccf",opt.ccfMode},
            {"demand",opt.additiveDemand?"additive":"combined"}};
    }
};

// Per-sample aggregation is deliberately outside the tensor kernel. Never
// publish a partial sum when any component of a source was not evaluated.
inline void summarizeConsequences(Json& report,const vector<Json>& rows,bool planned) {
    struct Sum {
        Json summary;
        bool complete=true;
        double probability=0,frequency=0;
    };
    Json targets=Json::array();
    for(size_t first=0;first<rows.size();) {
        if(!rows[first].contains("target_summary")) {++first;continue;}
        Json target=rows[first].at("target_summary");
        map<int,map<string,Sum>> samples;
        size_t next=first;
        while(next<rows.size() && (next==first || !rows[next].contains("target_summary")) && rows[next].contains("initiator")) {
            auto& row=rows[next++];
            auto& sum=samples[row.value("sample",-1)][field(row,"initiator")];
            if(row.contains("source_summary")) sum.summary=row.at("source_summary");
            if(row.at("status")!="ok") {sum.complete=false;continue;}
            sum.frequency=row.at("initiating_frequency").get<double>();
            sum.probability+=row.at("probability").get<double>();
        }
        for(auto& [index,bySource]:samples) {
            Json answer=target;
            if(index>=0) answer["sample"]=index;
            double total=0;
            bool complete=true;
            for(auto& [ie,sum]:bySource) {
                auto& entry=sum.summary;
                if(sum.complete) {
                    require(sum.probability<=1+1e-10,"non-disjoint component sum for "+ie);
                    double p=std::min(1.,sum.probability);
                    entry["conditional_probability"]=p;
                    entry["initiating_frequency"]=sum.frequency;
                    entry["frequency"]=sum.frequency*p;
                    total+=sum.frequency*p;
                } else complete=false;
                entry["status"]=planned?"planned":sum.complete?"ok":"missing";
                answer["by_initiator"][ie]=std::move(entry);
            }
            require(std::isfinite(total),"invalid consequence frequency");
            answer["status"]=planned?"planned":complete?"ok":"missing";
            answer["frequency"]=complete?Json(total):Json(nullptr);
            targets.push_back(std::move(answer));
        }
        first=next;
    }
    if(!targets.empty()) report["consequences"]=std::move(targets);
}
} // namespace app
