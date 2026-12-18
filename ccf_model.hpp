#pragma once
#include "frontend.hpp"

namespace app::ccf {
// Stable input keys are the identity. Display names can collide in an RS project.
struct Parameter {
    string kind,ref;
    int code=0;
    Json raw=nullptr,mean=nullptr;
    bool present() const {return !ref.empty() || !raw.is_null();}
};
inline void to_json(Json& j,const Parameter& p) {
    j={{"type_code",p.code},{"kind",p.kind},{"ref",p.ref},{"mean",p.mean},{"value_raw",p.raw}};
}
struct Member {
    string group,gate,model;
    vector<Parameter> parameters;
};
struct Group {
    string id,model;
    vector<string> members,derived;
    vector<Parameter> parameters;
    map<int,double> factors;
    std::optional<double> distribution;
};
struct Cause {
    string group;
    vector<string> members;
    vector<Parameter> parameters;
};
struct Gate {
    vector<string> inputs;
};
struct Model {
    bool rs=false;
    map<string,Group> groups;
    map<string,Member> basics;
    map<string,Cause> causes;
    map<string,Gate> gates;
    map<string,set<string>> memberGroups,memberCauses;
    Json issues=Json::array();
    map<string,int> counts;
    size_t errors=0;
    void issue(string code,const string& key,string detail="",bool warning=false) {
        ++counts[code];
        if(!warning) ++errors;
        issues.push_back({{"severity",warning?"warning":"error"},{"code",code},{"key",key},{"detail",detail}});
    }
    void warn(string code,const string& key,string detail="") { issue(code,key,detail,true); }
};
} // namespace app::ccf
