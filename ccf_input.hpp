#pragma once
#include "ccf_model.hpp"
#include "rs_input.hpp"
#include "xml_input.hpp"

namespace app::ccf {
inline void loadObjects(Model& m,const Json& objects) {
    m.rs=true;
    for(auto& item:objects.items()) {
        const string& k=item.key();
        auto& n=item.value();
        if(!starts(k,"group:") && !starts(k,"ccf_event:") && !starts(k,"ccf_gate:") && !starts(k,"basic:")) continue;
        require(n.is_object(),"invalid RS object "+k);
        if(n.contains("key") && n.at("key")!=k) m.issue("object_key_mismatch",k);
        if(starts(k,"group:")) {
            auto& g=m.groups[k];
            g.id=optionalRef(n,"id");
            g.model=optionalRef(n,"model");
            g.members=refs(n,"members_refs");
            g.derived=refs(n,"derived_refs");
            g.parameters=parameters(m,objects,k,n);
        } else if(starts(k,"ccf_event:")) {
            auto& c=m.causes[k];
            c.group=optionalRef(n,"group_ref");
            c.members=refs(n,"member_refs");
            c.parameters=parameters(m,objects,k,n);
        } else if(starts(k,"ccf_gate:")) {
            auto& gate=m.gates[k];
            if(optionalRef(n,"operator")!="OR") m.issue("invalid_ccf_operator",k);
            if(!n.contains("inputs") || !n.at("inputs").is_array()) { m.issue("missing_gate_inputs",k);continue; }
            for(auto& e:n.at("inputs")) {
                gate.inputs.push_back(optionalRef(e,"event_ref"));
                if(e.contains("negated") && booleanValue(e.at("negated"))) m.issue("negated_ccf_input",k);
            }
        } else {
            auto& b=m.basics[k];
            b.group=optionalRef(n,"ccf_group_ref");
            b.gate=optionalRef(n,"ccf_gate_ref");
            b.model=optionalRef(n,"model");
        }
    }
    // Only CCF members are in scope. Independent events may have missing parameters.
    set<string> members;
    for(auto& [k,g]:m.groups) members.insert(g.members.begin(),g.members.end());
    for(auto& [k,b]:m.basics) if(!b.group.empty() || !b.gate.empty() || members.count(k))
        b.parameters=parameters(m,objects,k,objects.at(k));
}

inline void loadRs(Model& m,const Path& file,Profile* profile) {
    RsReader reader;
    reader.keepCcf=true;
    readRs(reader,file,profile);
    loadObjects(m,reader.root.at("objects"));
}

using Element=tinyxml2::XMLElement;
inline string attr(Element* e,const char* name) {
    auto v=e->Attribute(name);
    return v?v:"";
}
inline std::optional<double> constant(Model& m,Element* e,const string& k) {
    auto f=string(e->Name())=="float"?e:e->FirstChildElement();
    if(f && (f==e || !f->NextSiblingElement()) && string(f->Name())=="float") {
        try {return probability(parseDouble(attr(f,"value")));} catch(const runtime_error&) {}
    }
    m.issue("invalid_xml_constant",k,e->Name());
    return {};
}
inline void xmlGroup(Model& m,Element* e) {
    auto k=attr(e,"name");
    if(k.empty()) {m.issue("missing_group_name","XML",std::to_string(e->GetLineNum()));return;}
    if(m.groups.count(k)) {m.issue("duplicate_group",k);return;}
    auto& g=m.groups[k];
    g.id=k;
    g.model=attr(e,"model");
    if(g.model=="mgl") g.model="MGL";
    auto members=e->FirstChildElement("members");
    if(members) {
        if(members->NextSiblingElement("members")) m.issue("duplicate_members_block",k);
        for(auto v=members->FirstChildElement();v;v=v->NextSiblingElement()) {
            if(string(v->Name())!="basic-event") m.issue("invalid_member_tag",k,v->Name());
            g.members.push_back(attr(v,"name"));
        }
    }
    auto d=e->FirstChildElement("distribution");
    if(!d) m.issue("missing_distribution",k);
    else {
        g.distribution=constant(m,d,k);
        if(d->NextSiblingElement("distribution")) m.issue("duplicate_distribution",k);
    }
    auto factor=[&](Element* f) {
        auto level=attr(f,"level");
        int l=0;
        auto end=level.data()+level.size();
        auto r=std::from_chars(level.data(),end,l);
        if(r.ec!=std::errc{} || r.ptr!=end || l<1 || size_t(l)>g.members.size()) {
            m.issue("invalid_factor_level",k,level);return;
        }
        auto value=constant(m,f,k);
        if(value && !g.factors.emplace(l,*value).second) m.issue("duplicate_factor",k,level);
    };
    for(auto v=e->FirstChildElement();v;v=v->NextSiblingElement()) {
        string tag=v->Name();
        if(tag=="factor") factor(v);
        else if(tag=="alpha-factors" || tag=="factors") {
            if(tag=="alpha-factors" && g.model!="alpha-factor") m.issue("factor_model_mismatch",k);
            for(auto f=v->FirstChildElement();f;f=f->NextSiblingElement()) {
                if(string(f->Name())=="float" || string(f->Name())=="factor") factor(f);
                else m.issue("unsupported_factor",k,f->Name());
            }
        }
    }
    if(g.factors.empty()) m.issue("missing_factor",k);
    if(g.model=="alpha-factor") {
        double sum=0;
        for(auto& [level,x]:g.factors) sum+=x;
        if(std::abs(sum-1)>1e-9) m.issue("invalid_alpha_sum",k,std::to_string(sum));
    }
    if(g.model=="beta-factor" && g.factors.size()>1) m.issue("multiple_beta_factors",k);
    if(g.model=="MGL" && !g.factors.empty()) {
        int expected=2;
        for(auto& [level,x]:g.factors) {
            if(level!=expected++) {m.issue("invalid_mgl_levels",k);break;}
        }
    }
}
inline void loadXml(Model& m,const Path& file,Profile* profile) {
    tinyxml2::XMLDocument doc;
    auto root=readXml(doc,file,profile);
    std::function<void(Element*)> visit=[&](Element* e) {
        string tag=e->Name();
        if(tag=="define-CCF-group") {xmlGroup(m,e);return;}
        if(tag=="define-CCF-correlation") {m.warn("correlation_not_audited",file.filename().u8string());return;}
        if(tag=="define-basic-event") {
            auto k=attr(e,"name");
            if(k.empty() || !m.basics.emplace(k,Member{}).second) m.issue("invalid_basic_definition",k);
        }
        for(auto c=e->FirstChildElement();c;c=c->NextSiblingElement()) visit(c);
    };
    visit(root);
}
} // namespace app::ccf
