#pragma once
#include "ccf_model.hpp"

namespace app {
using Patch=map<string,double>;
inline string field(const Json& node,const char* name) {return node.at(name).get<string>();}
inline bool emptyRef(const Json& node) {
    return node.is_null() || (node.is_string() && node.get_ref<const string&>().empty());
}
namespace ccf {
inline string optionalRef(const Json& n,const char* name) {
    return !n.contains(name) || emptyRef(n.at(name)) ? "" : field(n,name);
}
inline vector<string> refs(const Json& n,const char* name) {
    if(!n.contains(name)) return {};
    require(n.at(name).is_array(),string("expected array ")+name);
    return n.at(name).get<vector<string>>();
}
inline vector<Parameter> parameters(Model& m,const Json& objects,const string& key,const Json& node,bool independent=false) {
    static const map<int,string> types={{14,"q"},{15,"rate"},{16,"frequency"},{17,"mttr"},
                                        {18,"test_interval"},{19,"time_to_first_test"},{20,"mission_time"},
                                        {43,"beta"},{44,"gamma"},{45,"delta"}};
    vector<Parameter> result;
    set<int> seen;
    if(!node.contains("parameters")) return result;
    require(node.at("parameters").is_array(),"invalid parameters at "+key);
    for(auto& x:node.at("parameters")) {
        Parameter p;
        if(x.contains("type_code") && x.at("type_code").is_number_integer()) p.code=x.at("type_code").get<int>();
        if(!x.contains("type_code") && x.contains("parameter_ref") && !emptyRef(x.at("parameter_ref"))) {
            auto ref=field(x,"parameter_ref");
            if(objects.contains(ref)) for(auto& [code,name]:types)
                if(optionalRef(objects.at(ref),"parameter")==name) p.code=code;
        }
        if(!types.count(p.code)) m.issue("unknown_parameter_type",key,std::to_string(p.code));
        else p.kind=types.at(p.code);
        // Shared tested causes can carry one first-test time per member.
        // Their multiplicity and sources are checked after resolving members.
        if(!seen.insert(p.code).second && !(p.code==19 && starts(key,"ccf_event:")))
            m.issue("duplicate_parameter_type",key,p.kind);
        p.ref=optionalRef(x,"parameter_ref");
        if(x.contains("value_raw") && !emptyRef(x.at("value_raw"))) p.raw=x.at("value_raw");
        if(!p.ref.empty()) {
            if((!independent && !starts(p.ref,"param:")) || !objects.contains(p.ref)) m.issue("missing_parameter",key,p.ref);
            else {
                const auto& src=objects.at(p.ref);
                if(optionalRef(src,"parameter")!=p.kind) m.issue("parameter_type_mismatch",key,p.ref);
                if((p.code==15 || (p.code>=17 && p.code<=20)) && src.contains("rs") && src.at("rs").contains("Unit")) {
                    auto& unit=src.at("rs").at("Unit");
                    if(unit!="3" && unit!=3) m.issue("expected_hour_unit",key,p.ref);
                }
                if(src.contains("mean")) p.mean=src.at("mean");
                if(!independent && p.mean.is_null()) m.issue("missing_mean",key,p.ref);
            }
        }
        auto validate=[&](const Json& v,const string& source)->std::optional<double> {
            if(v.is_null()) return {};
            try {
                require(v.is_string() || v.is_number(),"expected numeric parameter");
                double d=v.is_string()?parseDouble(v.get<string>()):v.get<double>();
                bool bounded=p.code==14 || p.code==43 || p.code==44 || p.code==45;
                if(std::isfinite(d) && d>=0 && d<=(bounded?1.:1e32) &&
                   ((p.code!=17 && p.code!=18) || d>0))
                    return d;
            } catch(const std::exception&) {}
            m.issue("invalid_parameter_value",key,source+" "+p.kind+" "+p.ref);
            return {};
        };
        auto a=validate(p.mean,"mean"),b=validate(p.raw,"value_raw");
        if(a && b && *a!=*b) m.warn("raw_mean_difference",key,p.kind+" "+p.ref);
        result.push_back(std::move(p));
    }
    return result;
}

inline const Parameter* findParam(const vector<Parameter>& list,const string& kind) {
    for(auto& p:list) if(p.kind==kind && p.present()) return &p;
    return nullptr;
}
inline double number(const Parameter& p,const Patch& changes) {
    if(!p.ref.empty() && changes.count(p.ref)) return changes.at(p.ref);
    const auto& v=p.ref.empty()?p.raw:p.mean;
    return v.is_string()?parseDouble(v.get<string>()):v.get<double>();
}

} // namespace ccf
} // namespace app
