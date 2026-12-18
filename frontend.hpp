#pragma once
#include "decoder.hpp"
#include "vendor/json.hpp"
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <optional>
#include <charconv>
#include <thread>

namespace app {
namespace fs=std::filesystem;
using namespace tn;
using Json=nlohmann::json;
using Path=fs::path;
using std::map;
using std::set;

struct ModuleCache;
struct Options {
    Settings settings;
    Profile* profile=nullptr;
    bool planOnly=false,reuse=true;
    bool ccfAudit=false,explicitCcfOff=false,rsMean=false,rsDetails=false;
    string ccfMode="off";
    int topK=0;
    bool pruneGroups=true;
    int xmlConcurrency=1;
    string topMethod="auto";
    int maxOrder=16;
    bool staggered=false, independentGroups=false;
    vector<Path> inputs;
    Path output,save,samples,values,uncertainty,rsUncertainty;
    const Json* draws=nullptr;
    ModuleCache* moduleCache=nullptr;
    vector<string> sequences;
    string consequence,rsCase;
    bool rsFrequency=false, ignoreSuccess=false, additiveDemand=false;
    std::optional<double> hours;
};

inline void require(bool test,const string& error) {
    if(!test) throw runtime_error(error);
}
inline string readFile(const Path& path,Profile* profile=nullptr) {
    Watch timer(profile!=nullptr);
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    if (!in) throw runtime_error("cannot open "+path.u8string());
    auto size=in.tellg();
    if(size<0) throw runtime_error("cannot read "+path.u8string());
    string data(size_t(size),'\0');
    in.seekg(0);
    if (!in.read(data.data(),std::streamsize(data.size()))) throw runtime_error("short read "+path.u8string());
    if(profile) profile->read+=timer.ms();
    return data;
}
inline Json readJson(const Path& path,Profile* profile) {
    auto text=readFile(path,profile);
    Watch timer(profile!=nullptr);
    auto result=Json::parse(text);
    if(profile) profile->parse+=timer.ms();
    return result;
}
inline void writeFile(const Path& path,const string& bytes) {
    std::ofstream out(path,std::ios::binary);
    out.write(bytes.data(),std::streamsize(bytes.size()));
    out.close();
    if (!out) throw runtime_error("cannot write "+path.u8string());
}
inline double parseDouble(const string& s) {
    double value;
    auto end=s.data()+s.size();
    auto r=std::from_chars(s.data(),end,value);
    require(r.ec==std::errc{} && r.ptr==end && std::isfinite(value),"invalid number "+s);
    return value;
}
inline double probability(double x) {
    require(x>=0 && x<=1,"probability outside [0,1]");
    return x;
}
inline bool starts(const string& name,const char* prefix) {return name.rfind(prefix,0)==0;}
inline void putInt(string& data,int i) {data.append(reinterpret_cast<const char*>(&i),sizeof(i));}
inline string shapeKey(const Graph& g) {
    string data;
    data.reserve(g.nodes.size()*16+8);
    putInt(data,int(g.nodes.size()));putInt(data,g.root);
    for (const Node& n:g.nodes) {
        putInt(data,int(n.children.size()));putInt(data,n.k);
        if (!n.children.empty()) data.append(reinterpret_cast<const char*>(n.children.data()),n.children.size()*4);
    }
    if(!g.joint.empty() || !g.chainNodes.empty()) putInt(data,int(g.joint.size()));
    for(const auto& scope:g.joint) {
        putInt(data,int(scope.size()));
        for(int v:scope) putInt(data,v);
    }
    for(int v:g.chainNodes) putInt(data,v);
    return data;
}

struct Def {
    string name;
    int k=0;
    double value=-1;
    bool fixed=false;
    vector<string> children;
    string signs;
    void edge(const string& key,bool neg) {
        children.push_back(key);
        signs+=neg?'1':'0';
    }
};
using Defs=std::unordered_map<string,Def>;
struct Layout {
    Graph graph;
    Binding base;
    std::unordered_map<string,int> index;
    vector<string> missing;
    int slot=-1,rootEdge=0;
    size_t edges=0;
    // Original IDs determine elimination tie-breaking. Signs and overrides
    // belong to the binding, never to the topology cache key.
    Layout()=default;
    Layout(const Defs& defs,const string& top) {
        vector<string> keys;
        std::function<void(const string&)> visit=[&](const string& key) {
            if (!index.emplace(key,0).second) return;
            auto it=defs.find(key);
            if (it==defs.end()) throw runtime_error("missing event "+key);
            keys.push_back(key);
            for (auto& child:it->second.children) visit(child);
        };
        visit(top);
        std::sort(keys.begin(),keys.end(),[&](const string& a,const string& b) {
            const auto& x=defs.at(a).name;
            const auto& y=defs.at(b).name;
            return x==y?a<b:x<y;
        });
        for(int i=0;i<int(keys.size());++i) index[keys[i]]=i;
        graph.root=index.at(top);
        graph.nodes.reserve(keys.size());
        base.value.reserve(keys.size());
        base.neg.reserve(keys.size()*2);
        vector<int> seen(keys.size(),-1);
        for (auto& key:keys) {
            const Def& d=defs.at(key);
            int arity=int(d.children.size());
            if (d.k<(arity?1:0) || d.k>arity || d.signs.size()!=arity)
                throw runtime_error("invalid threshold at "+key);
            if (!arity && d.value<0) missing.push_back(key);
            Node node{d.k,int(base.neg.size()),{}};
            node.children.reserve(arity);
            for(auto& c:d.children) {
                int id=index.at(c);
                if (seen[id]==int(graph.nodes.size())) throw runtime_error("duplicate input at "+key);
                seen[id]=int(graph.nodes.size());
                node.children.push_back(id);
            }
            graph.nodes.push_back(std::move(node));
            base.neg+=d.signs;
            base.value.push_back(d.value);
        }
        std::sort(missing.begin(),missing.end());
        validate(graph);
        rootEdge=graph.nodes.at(graph.root).edge;
        edges=base.neg.size();
    }
};
struct Batch {
    Profile* profile;
    Workload data;
    vector<Json> meta;
    std::unordered_map<string,int> slots;
    string mode;
    Json hours=nullptr;
    bool gradient=false;
    // Names belong to the job, not the shared topology plan.
    vector<vector<std::pair<int,string>>> inputNames;
    bool planOnly=false,reuse=true,singleInput=false;
    explicit Batch(const Options& o):profile(o.profile),gradient(o.topK>0 || o.settings.gradient.enabled || !o.uncertainty.empty()),planOnly(o.planOnly),reuse(o.reuse) {
        if(o.hours)hours=*o.hours;
        data.jobs.reserve(o.inputs.size());
        meta.reserve(o.inputs.size());
    }
    using Changes=map<string,double>;
    std::function<void(Layout&,Binding,Json,vector<string>,const set<string>&,const Changes&)> transform;
    void submit(Layout& l,Binding b,Json info,const vector<string>& issue={},
                const set<string>& fixed={},const Changes& changes={}) {
        if(transform) return transform(l,std::move(b),std::move(info),issue,fixed,changes);
        submitRaw(l,std::move(b),std::move(info),issue,fixed);
    }
    void submitRaw(Layout& l,Binding b,Json info,const vector<string>& issue={},const set<string>& fixed={}) {
        int id=l.slot;
        if (!reuse || id<0) {
            id=int(data.graphs.size());
            if(reuse && !singleInput) {
                id=slots.emplace(shapeKey(l.graph),id).first->second;
                l.slot=id;
            }
            if (id==int(data.graphs.size())) {
                require(id<100000,"too many topologies");
                if(reuse || singleInput) data.graphs.push_back(std::move(l.graph));
                else data.graphs.push_back(l.graph);
                data.edges.push_back(int(l.edges));
            }
        }
        bool run=!planOnly && issue.empty();
        info["plan"]=id;
        info["issue"]=issue.empty()?Json(nullptr):Json(issue);
        require(data.jobs.size()<1000000,"too many jobs");
        if(gradient) {
            auto& names=inputNames.emplace_back();
            if(run)for(const auto& [key,j]:l.index)
                if(!data.graphs[id].nodes[j].k && !fixed.count(key) && b.value[j]>=0)
                    names.emplace_back(j,key);
            std::sort(names.begin(),names.end());
        }
        data.jobs.push_back({id,run,run?std::move(b):Binding{}});
        meta.push_back(std::move(info));
    }
};
} // namespace app
