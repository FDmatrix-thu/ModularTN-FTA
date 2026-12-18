#pragma once
#include "frontend.hpp"
#include "vendor/tinyxml2.h"

namespace app {
inline string attribute(tinyxml2::XMLElement* e,const char* key) {
    const char* v=e->Attribute(key);
    if (!v || !*v) throw runtime_error(string("missing XML attribute ")+key);
    return v;
}
inline tinyxml2::XMLElement* readXml(tinyxml2::XMLDocument& doc,const Path& file,Profile* profile) {
    auto buf=readFile(file,profile);
    Watch timer(profile!=nullptr);
    if (doc.Parse(buf.data(),buf.size())!=tinyxml2::XML_SUCCESS)
        throw runtime_error(file.u8string()+": malformed XML");
    if(profile) profile->parse+=timer.ms();
    auto root=doc.FirstChildElement("opsa-mef");
    require(root!=nullptr,"expected opsa-mef");
    return root;
}
inline void addXml(Batch& batch,const Path& file,bool explicitCcfOff=false) {
    tinyxml2::XMLDocument doc;
    auto root=readXml(doc,file,batch.profile);
    auto tree=root?root->FirstChildElement("define-fault-tree"):nullptr;
    require(tree && !tree->NextSiblingElement("define-fault-tree"),"expected one independent fault tree");
    std::function<void(tinyxml2::XMLElement*)> check=[&](auto e) {
        if (std::strcmp(e->Name(),"define-CCF-group")==0) {
            if(batch.transform) return;
            if(!explicitCcfOff) throw runtime_error("CCF groups require --ccf expand, --ccf joint, --ccf-audit or explicit --ccf off");
            batch.mode="static fault trees, independent events (CCF disabled)";
        }
        for(auto c=e->FirstChildElement();c;c=c->NextSiblingElement()) check(c);
    };
    check(root);
    Defs defs;
    auto create=[&](const string& key)->Def& {
        auto entry=defs.emplace(key,Def{key});
        require(entry.second,"duplicate XML event "+key);
        return entry.first->second;
    };
    for(auto block=root->FirstChildElement("model-data");block;block=block->NextSiblingElement("model-data")) {
        for(auto e=block->FirstChildElement("define-basic-event");e;e=e->NextSiblingElement("define-basic-event")) {
            auto f=e->FirstChildElement("float");
            require(f!=nullptr,"expected a constant probability");
            create(attribute(e,"name")).value=probability(parseDouble(attribute(f,"value")));
        }
    }
    string top;
    for(auto e=tree->FirstChildElement("define-gate");e;e=e->NextSiblingElement("define-gate")) {
        string key=attribute(e,"name");
        if (top.empty()) top=key;
        auto& d=create(key);
        auto op=e->FirstChildElement();
        require(op && !op->NextSiblingElement(),"expected one operator at "+key);
        string tag=op->Name();
        bool multi=tag=="and" || tag=="or" || tag=="atleast";
        auto add=[&](tinyxml2::XMLElement* item) {
            bool neg=string(item->Name())=="not";
            if(neg) {
                item=item->FirstChildElement();
                require(item && !item->NextSiblingElement(),"invalid NOT at "+key);
            }
            string type=item->Name();
            require(type=="gate" || type=="basic-event","unsupported XML operand "+type);
            d.edge(attribute(item,"name"),neg);
        };
        if(multi) {
            for(auto c=op->FirstChildElement();c;c=c->NextSiblingElement()) add(c);
        } else add(op);
        d.k=tag=="and"?int(d.children.size()):1;
        if(tag=="atleast") {
            string v=attribute(op,"min");
            auto end=v.data()+v.size();
            auto r=std::from_chars(v.data(),end,d.k);
            require(r.ec==std::errc{} && r.ptr==end,"invalid voting threshold");
        }
        require(d.k>0 && d.k<=int(d.children.size()),"invalid gate "+key);
    }
    require(!top.empty(),"no root gate");
    Layout layout(defs,top);
    batch.submit(layout,std::move(layout.base),Json{{"key",file.stem().u8string()}});
}
} // namespace app
