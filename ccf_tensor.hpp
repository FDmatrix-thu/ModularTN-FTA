#pragma once
#include "ccf_probability.hpp"

namespace app::ccf {
using Table=std::shared_ptr<const vector<double>>;
struct Projection {
    vector<int> nodes;
    vector<std::pair<int,Mask>> events; // position in Family and local mask
    Mask active=0;
};
inline Projection project(const Family& f,const Layout& layout,const set<string>& fixed) {
    Projection p;
    vector<int> pos;
    for(int bit=0;bit<int(f.group->members.size());++bit) {
        const auto& key=f.group->members[bit];
        auto it=layout.index.find(key);
        if(it==layout.index.end() || fixed.count(key)) continue;
        p.nodes.push_back(it->second);
        pos.push_back(bit);
        p.active|=Mask(1)<<bit;
    }
    if(p.nodes.empty()) return p;
    for(int i=0;i<int(f.events.size());++i) {
        Mask full=f.events[i].bits,local=0;
        for(int j=0;j<int(pos.size());++j) if(full&(Mask(1)<<pos[j])) local|=Mask(1)<<j;
        if(local) p.events.emplace_back(i,local);
    }
    return p;
}
// Marginalize unused members before allocating. Masks that become identical
// still represent distinct independent causes and must all be processed.
inline Table distribution(const Projection& p,const vector<double>& q) {
    size_t len=size_t(1)<<p.nodes.size();
    auto out=std::make_shared<vector<double>>(len);
    auto& a=*out;
    vector<double> b(len);
    a[0]=1;
    vector<double> marginal(p.nodes.size());
    for(auto& [index,bits]:p.events) {
        double x=q.at(index);
        if(!x) continue;
        for(int j=0;j<int(marginal.size());++j)
            if(bits&(Mask(1)<<j)) marginal[j]+=(1-marginal[j])*x;
        std::fill(b.begin(),b.end(),0.);
        for(size_t s=0;s<len;++s) if(a[s]) {
            b[s]+=a[s]*(1-x);
            b[s|bits]+=a[s]*x;
        }
        a.swap(b);
    }
    double sum=std::accumulate(a.begin(),a.end(),0.);
    require(std::abs(sum-1)<1e-10,"joint probability mass mismatch");
    for(int j=0;j<int(marginal.size());++j) {
        double x=0;
        for(size_t s=0;s<len;++s) if(s&(Mask(1)<<j)) x+=a[s];
        require(std::abs(x-marginal[j])<1e-10,"joint marginal mismatch");
    }
    return out;
}
} // namespace app::ccf
