#pragma once
#include "engine.hpp"

namespace tn {
// The legacy pipe and the TNB2 snapshot share the same TN02 payload.
struct Decoder {
    const char* cursor=nullptr;
    size_t remaining=0;
    template<class T> void load(T* dest,size_t n) {
        if (!n) return;
        if (!cursor) {
            if (std::fread(dest,sizeof(T),n,stdin)!=n) throw runtime_error("incomplete TN batch");
        } else {
            if (n>remaining/sizeof(T)) throw runtime_error("truncated TN payload");
            std::memcpy(dest,cursor,sizeof(T)*n);
            cursor+=sizeof(T)*n;
            remaining-=sizeof(T)*n;
        }
    }
    int number(int lo,int hi) {
        int x;
        load(&x,1);
        if (x<lo || x>hi) throw runtime_error("invalid batch index or count");
        return x;
    }
    Workload read(Settings& settings) {
        static_assert(sizeof(int)==4 && sizeof(double)==8);
        char magic[4]; load(magic,4);
        bool sparse=std::string(magic,4)=="TN02";
        if (!sparse && std::string(magic,4)!="TN01") throw runtime_error("unknown TN batch format");
        settings.threads=number(1,1024);
        settings.rounds=number(1,10000);
        int groups=number(1,100000), count=number(1,1000000);
        vector<Graph> graphs(groups);
        vector<int> edges(groups);
        for (int i=0;i<groups;++i) {
            auto& g=graphs[i];
            int size=number(1,1000000);
            g.root=number(0,size-1);
            g.nodes.resize(size);
            vector<int> seen(size,-1);
            for (auto& v:g.nodes) {
                int arity=number(0,size);
                v.k=number(arity?1:0,arity);
                if (arity>INT32_MAX-edges[i]) throw runtime_error("too many edges");
                v.edge=edges[i]; edges[i]+=arity;
                int tag=int(&v-g.nodes.data());
                v.children.reserve(arity);
                for (int j=0;j<arity;++j) {
                    int id=number(0,size-1);
                    if (seen[id]==tag) throw runtime_error("duplicate input in gate");
                    seen[id]=tag;
                    v.children.push_back(id);
                }
            }
            validate(g);
        }
        vector<Job> jobs(count);
        for (auto& j:jobs) {
            j.group=number(0,groups-1); int kind=number(0,sparse?2:1);
            j.run=kind!=0;
            if (!j.run) continue;
            auto& b=j.binding;
            const auto& nodes=graphs[j.group].nodes;
            if (kind==2) {
                // Reconstruct a sample from an earlier complete job and sparse changes.
                int ref=number(0,int(&j-jobs.data())-1);
                if (!jobs[ref].run || jobs[ref].group!=j.group) throw runtime_error("bad sample reference");
                b=jobs[ref].binding;
                int changes=number(0,int(nodes.size()));
                for(int k=0;k<changes;++k) {
                    int index=number(0,int(nodes.size())-1);
                    if(nodes[index].k) throw runtime_error("sample override on gate");
                    load(&b.value[index],1);
                    if (!(b.value[index]>=0 && b.value[index]<=1)) throw runtime_error("bad sample probability");
                }
                continue;
            }
            if (edges[j.group]) {
                b.neg.resize(edges[j.group]);
                load(b.neg.data(),b.neg.size());
                if (b.neg.find_first_not_of("01")!=std::string::npos) throw runtime_error("bad sign mask");
            }
            b.value.resize(nodes.size());
            load(b.value.data(),b.value.size());
            for (size_t i=0;i<nodes.size();++i) {
                const auto& node=nodes[i];
                double p=b.value[i];
                if (!std::isfinite(p) ||
                    (node.k ? !(p==-1||p==0||p==1) : !(0<=p && p<=1))) throw runtime_error("bad numeric binding");
            }
        }
        return {std::move(graphs),std::move(jobs),std::move(edges)};
    }
};
} // namespace tn
