#pragma once
#include "ccf_input.hpp"

namespace app::ccf {
inline bool sameSource(const Parameter& a,const Parameter& b) {
    return a.kind==b.kind && a.ref==b.ref && (!a.ref.empty() || a.raw==b.raw);
}
inline const Parameter* baseParam(const vector<Parameter>& ps) {
    auto q=findParam(ps,"q");
    return q?q:findParam(ps,"rate");
}
inline bool supportedBasis(const string& model) {
    return model=="probability" || model=="non_repairable" || model=="mission_time" || model=="tested" || model=="repairable";
}
inline void checkTestTimes(Model& m,const string& key,const Cause& cause) {
    vector<const Parameter*> times;
    for(auto& p:cause.parameters) if(p.code==19 && p.present()) times.push_back(&p);
    vector<const Parameter*> available;
    for(auto& b:cause.members) {
        auto it=m.basics.find(b);
        if(it==m.basics.end() || it->second.model!="tested") continue;
        if(auto p=findParam(it->second.parameters,"time_to_first_test")) available.push_back(p);
    }
    for(auto p:times) {
        auto it=std::find_if(available.begin(),available.end(),[&](auto q){return sameSource(*p,*q);});
        if(it==available.end()) {m.issue("unexpected_first_test_time",key,p->ref);return;}
        available.erase(it);
    }
    if(!available.empty()) m.issue("missing_first_test_time",key,available.front()->ref);
}
inline void checkSource(Model& m,const string& key,const vector<Parameter>& basis,
                        const vector<Parameter>& other) {
    for(auto name:{"q","rate","mttr","mission_time","test_interval"}) {
        auto a=findParam(basis,name),b=findParam(other,name);
        if((a || b) && (!a || !b || !sameSource(*a,*b))) m.issue("inconsistent_basis_source",key,name);
    }
}
inline Json audit(Model& m) {
    map<string,string> owners,gateOwners;
    map<string,int> models,sizes;
    map<string,Json> groups,causes,members;
    map<string,set<set<string>>> combinations;
    vector<string> orphans,unusedGates,overlaps;
    size_t linked=0;
    for(auto& [k,g]:m.groups) {
        ++models[g.model]; ++sizes[std::to_string(g.members.size())];
        if(g.model!="MGL" && g.model!="beta-factor" && g.model!="alpha-factor")
            m.issue("unsupported_model",k,g.model);
        set<string> seen;
        for(auto& b:g.members) {
            if(!seen.insert(b).second) m.issue("duplicate_member",k,b);
            if(!m.basics.count(b)) {m.issue("missing_member",k,b);continue;}
            m.memberGroups[b].insert(k);
            if(m.rs && m.basics.at(b).group!=k) m.issue("member_group_mismatch",b,k);
        }
        if(seen.size()<2) m.issue("too_few_members",k);
        if(m.rs) {
            if(g.derived.empty()) m.issue("missing_derived_events",k);
            for(auto& r:g.derived) {
                if(!owners.emplace(r,k).second) m.issue("duplicate_derived_ref",k,r);
                if(!m.causes.count(r)) m.issue("missing_derived_event",k,r);
                else if(m.causes.at(r).group!=k) m.issue("derived_group_mismatch",k,r);
            }
            if(g.model=="MGL" || g.model=="beta-factor") {
                if(!findParam(g.parameters,"beta")) m.issue("missing_beta",k);
                if(g.model=="beta-factor") {
                    for(auto& p:g.parameters) if(p.present() && p.kind!="beta")
                        m.issue("unexpected_beta_parameter",k,p.kind);
                } else if(findParam(g.parameters,"delta") && !findParam(g.parameters,"gamma"))
                    m.issue("missing_gamma",k);
            } else m.issue("unsupported_rs_parameter_schema",k,g.model);
        }
        Json f=Json::object();
        for(auto& [level,v]:g.factors) f[std::to_string(level)]=v;
        groups[k]={{"id",g.id},{"model",g.model},{"members",g.members},{"derived",g.derived},
                   {"parameters",g.parameters},{"factors",f}};
        if(g.distribution) groups[k]["distribution"]=*g.distribution;
        if(m.rs && !g.members.empty() && m.basics.count(g.members.front())) {
            const auto& basis=m.basics.at(g.members.front()).model;
            groups[k]["basis_model"]=basis;
            groups[k]["basis_model_supported"]=supportedBasis(basis);
            if(!supportedBasis(basis)) m.warn("unsupported_reliability_model",k,basis);
            else {
                auto& ps=m.basics.at(g.members.front()).parameters;
                auto missing=missingBasis(basis,ps);
                if(!missing.empty()) m.issue("missing_basis_parameter",k,basis+" "+missing);
                else try { resolveBasis(basis,ps,{},k); }
                catch(const std::exception& e) {m.issue("invalid_basis",k,e.what());}
                // Older single-base exports may omit non-leading member data.
                if(basis=="tested" || basis=="repairable" || (findParam(ps,"q") && findParam(ps,"rate"))) {
                    for(auto& b:g.members) if(m.basics.count(b)) {
                        auto& member=m.basics.at(b);
                        if(member.model!=basis) m.issue("inconsistent_member_model",b,basis);
                        checkSource(m,b,ps,member.parameters);
                    }
                }
                for(auto& id:g.derived) if(m.causes.count(id)) checkSource(m,id,ps,m.causes.at(id).parameters);
            }
        }
    }
    for(auto& [k,c]:m.causes) {
        causes[k]={{"group",c.group},{"members",c.members},{"parameters",c.parameters}};
        if(c.group.empty() && !owners.count(k)) {
            orphans.push_back(k);m.warn("unlinked_ccf_event",k);continue;
        }
        if(!m.groups.count(c.group)) {m.issue("unknown_cause_group",k,c.group);continue;}
        if(!owners.count(k) || owners.at(k)!=c.group) {m.issue("unlisted_derived_event",k,c.group);continue;}
        ++linked;
        auto& g=m.groups.at(c.group);
        set<string> mask;
        for(auto& b:c.members) {
            if(!mask.insert(b).second) m.issue("duplicate_cause_member",k,b);
            if(!m.memberGroups.count(b) || !m.memberGroups.at(b).count(c.group))
                m.issue("cause_outside_group",k,b);
            else m.memberCauses[b].insert(k);
        }
        if(mask.empty()) m.issue("empty_cause",k);
        checkTestTimes(m,k,c);
        if(g.model=="beta-factor" && mask.size()!=1 && mask.size()!=g.members.size())
            m.issue("invalid_beta_cause_order",k,std::to_string(mask.size()));
        if(!combinations[c.group].insert(mask).second) m.issue("duplicate_cause_membership",k,c.group);
        if(!baseParam(c.parameters)) m.issue("missing_cause_base",k);
        causes[k]["compound_basis"]=bool(findParam(c.parameters,"q") && findParam(c.parameters,"rate"));
        for(auto kind:{"beta","gamma","delta"}) {
            auto a=findParam(g.parameters,kind),b=findParam(c.parameters,kind);
            if((a || b) && (!a || !b || !sameSource(*a,*b))) m.issue("cause_factor_mismatch",k,kind);
        }
    }
    // Beta uses n distinct singleton causes and exactly one all-member cause.
    if(m.rs) for(auto& [k,g]:m.groups) if(g.model=="beta-factor") {
        auto& masks=combinations[k];
        for(auto& b:g.members) if(!masks.count(set<string>{b})) m.issue("missing_beta_singleton",k,b);
        if(!masks.count(set<string>(g.members.begin(),g.members.end()))) m.issue("missing_beta_common",k);
    }
    for(auto& [b,x]:m.basics) {
        if(!m.memberGroups.count(b)) {
            if(!x.group.empty() || !x.gate.empty()) m.issue("unlisted_member",b,x.group);
            continue;
        }
        auto& related=m.memberGroups.at(b);
        if(related.size()>1) {overlaps.push_back(b);m.warn("overlapping_groups",b);}
        auto& expected=m.memberCauses[b];
        members[b]={{"groups",related},{"causes",expected},{"gate",x.gate},{"model",x.model},{"parameters",x.parameters}};
        if(!m.rs) continue;
        auto base=x.model=="non_repairable" ? findParam(x.parameters,"rate") :
                  x.model=="probability" ? findParam(x.parameters,"q") : baseParam(x.parameters);
        if(!base) m.warn("missing_member_base",b,x.group);
        if(expected.empty()) m.issue("no_member_causes",b);
        for(auto& r:expected) {
            auto p=baseParam(m.causes.at(r).parameters);
            if(base && p && !sameSource(*p,*base)) {m.warn("member_cause_base_difference",b,r);break;}
        }
        if(!m.gates.count(x.gate)) {m.issue("missing_ccf_gate",b,x.gate);continue;}
        if(!gateOwners.emplace(x.gate,b).second) m.issue("reused_ccf_gate",b,x.gate);
        auto& v=m.gates.at(x.gate).inputs;
        members[b]["gate_inputs"]=v;
        if(set<string>(v.begin(),v.end())!=expected) m.issue("gate_inputs_mismatch",b,x.gate);
    }
    for(auto& [k,g]:m.gates) {
        if(!gateOwners.count(k)) {unusedGates.push_back(k);m.warn("unlinked_ccf_gate",k);}
        set<string> seen;
        for(auto& r:g.inputs) {
            if(!m.causes.count(r)) m.issue("missing_gate_cause",k,r);
            if(!seen.insert(r).second) m.issue("duplicate_gate_input",k,r);
        }
    }
    Json summary={{"groups",groups.size()},{"models",models},{"group_sizes",sizes},{"members",members.size()},
        {"total_causes",causes.size()},{"linked_causes",linked},{"unlinked_causes",orphans.size()},
        {"gates",m.gates.size()},{"unlinked_gates",unusedGates.size()},{"overlap_members",overlaps.size()},
        {"errors",m.errors},{"warnings",m.issues.size()-m.errors},{"issue_counts",m.counts}};
    return {{"schema","tn.ccf.audit.v1"},{"mode","CCF structure audit"},{"format",m.rs?"RS":"XML"},
        {"status",m.errors?"error":m.issues.empty()?"ok":"warning"},{"summary",summary},
        {"issues",std::move(m.issues)},{"groups",groups},{"causes",causes},{"members",members},
        {"unlinked_causes",orphans},{"unlinked_gates",unusedGates},{"overlap_members",overlaps}};
}
} // namespace app::ccf
