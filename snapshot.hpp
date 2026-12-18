#pragma once
#include "frontend.hpp"
#include <bcrypt.h>
#pragma comment(lib,"bcrypt.lib")

namespace app {
inline string digest(const char* bytes,size_t size) {
    BCRYPT_ALG_HANDLE alg=nullptr;
    BCRYPT_HASH_HANDLE hash=nullptr;
    string out(32,'\0');
    NTSTATUS s=BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,0);
    if (s>=0) s=BCryptCreateHash(alg,&hash,nullptr,0,nullptr,0,0);
    while (s>=0 && size) {
        auto n=ULONG(std::min<size_t>(size,1<<26));
        s=BCryptHashData(hash,reinterpret_cast<PUCHAR>(const_cast<char*>(bytes)),n,0);
        size-=n; bytes+=n;
    }
    if (s>=0) s=BCryptFinishHash(hash,reinterpret_cast<PUCHAR>(out.data()),32,0);
    if(hash) BCryptDestroyHash(hash);
    if(alg) BCryptCloseAlgorithmProvider(alg,0);
    require(s>=0,"cannot hash TN snapshot");
    return out;
}

inline void saveSnapshot(const Batch& b,const Path& path) {
    const auto& graphs=b.data.graphs;
    const auto& jobs=b.data.jobs;
    string wire="TN02";
    putInt(wire,1); putInt(wire,1);
    putInt(wire,int(graphs.size())); putInt(wire,int(jobs.size()));
    for (auto& g:graphs) wire+=shapeKey(g);
    vector<int> anchor(graphs.size(),-1);
    for(int i=0;i<int(jobs.size());++i) {
        auto& j=jobs[i];
        putInt(wire,j.group);
        if(!j.run) { putInt(wire,0);continue; }
        int prev=anchor[j.group];
        const auto& v=j.binding.value;
        if (prev>=0 && jobs[prev].binding.neg==j.binding.neg) {
            const auto& orig=jobs[prev].binding.value;
            vector<int> delta;
            bool compatible=true;
            for(int k=0;k<int(v.size());++k) if (v[k]!=orig[k]) {
                if (graphs[j.group].nodes[k].k) { compatible=false;break; }
                delta.push_back(k);
            }
            if (compatible && 8+12*delta.size()<8*v.size()+j.binding.neg.size()) {
                putInt(wire,2);putInt(wire,prev);putInt(wire,int(delta.size()));
                for(int k:delta) {
                    putInt(wire,k);
                    wire.append(reinterpret_cast<const char*>(&v[k]),8);
                }
                continue;
            }
        }
        anchor[j.group]=i;
        putInt(wire,1);
        wire+=j.binding.neg;
        wire.append(reinterpret_cast<const char*>(v.data()),8*v.size());
    }
    Json meta={{"mode",b.mode},{"hours",b.hours},{"plan_only",b.planOnly},
               {"groups",graphs.size()},{"jobs",b.meta}};
    auto text=meta.dump();
    wire+=text;
    std::uint64_t size=text.size();
    wire.append(reinterpret_cast<const char*>(&size),8);
    wire+=digest(wire.data(),wire.size());
    wire+="TNB2";
    writeFile(path,wire);
}

inline void restoreSnapshot(Batch& b,const Path& path) {
    auto bytes=readFile(path,b.profile);
    Watch timer(b.profile!=nullptr);
    size_t n=bytes.size();
    require(n>=64 && bytes.compare(0,4,"TN02")==0 && bytes.compare(n-4,4,"TNB2")==0 &&
            digest(bytes.data(),n-36)==bytes.substr(n-36,32),"invalid or damaged TN snapshot");
    std::uint64_t length;
    std::memcpy(&length,bytes.data()+n-44,8);
    require(length<=n-64,"invalid metadata size");
    size_t payload=n-44-size_t(length);
    auto meta=Json::parse(bytes.data()+payload,bytes.data()+n-44);
    if (b.profile) b.profile->parse+=timer.ms();
    b.mode=meta.at("mode").get<string>();
    b.hours=meta.at("hours");
    b.planOnly=meta.at("plan_only").get<bool>();
    b.meta=meta.at("jobs").get<vector<Json>>();
    Settings ignored;
    Decoder input{bytes.data(),payload};
    b.data=input.read(ignored);
    require(!input.remaining && meta.at("groups")==b.data.graphs.size() && b.meta.size()==b.data.jobs.size(),
            "inconsistent snapshot metadata");
    for(size_t i=0;i<b.meta.size();++i) {
        const auto& item=b.meta[i];
        auto& j=b.data.jobs[i];
        require(item.at("plan")==j.group && item.at("key").is_string() &&
                j.run==(!b.planOnly && item.at("issue").is_null()),"invalid snapshot job");
    }
}
} // namespace app
