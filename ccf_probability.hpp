#pragma once
#include "ccf_audit.hpp"

namespace app::ccf {
using Mask=std::uint64_t;
struct Event {
    string key;
    Mask bits;
    int order;
    vector<const Parameter*> offsets;
};
struct Family {
    string key;
    const Group* group=nullptr;
    vector<Event> events;
    vector<double> alphaShare;
    map<int,double> greek;
    const Member* first=nullptr;
    int lastGreek=0;
};
inline double choose(int n,int k) {
    double r=1;
    for(int j=1;j<=std::min(k,n-k);++j) r=r*(n-j+1)/j;
    return r;
}
// RS Theory Manual, CCF Models, eqs. 47-60. Q_k is per subset, not
// the probability of the union of all order-k events.
inline Family family(const Model& m,const string& key,const Options& opt) {
    auto& g=m.groups.at(key);
    Family f{key,&g};
    int n=int(g.members.size());
    require(n>=2 && n<=63,"CCF group must have 2..63 members: "+key);
    if(m.rs) {
        f.first=&m.basics.at(g.members.front());
        bool beta=g.model=="beta-factor";
        require(beta || g.model=="MGL","unsupported RS CCF model "+key);
        f.lastGreek=beta?2:std::min(4,n);
        for(int l=2;l<=f.lastGreek;++l) {
            auto kind=l==2?"beta":l==3?"gamma":"delta";
            require(findParam(g.parameters,kind)!=nullptr,"missing "+string(kind)+" in "+key);
        }
        map<int,int> counts;
        for(auto& id:g.derived) {
            auto& c=m.causes.at(id);
            int k=int(c.members.size());
            require((k>=1 && k<f.lastGreek) || k==n,"unsupported RS cause order "+id);
            Mask bits=0;
            for(auto& b:c.members) {
                auto it=std::find(g.members.begin(),g.members.end(),b);
                require(it!=g.members.end(),"invalid cause member "+id);
                bits|=Mask(1)<<(it-g.members.begin());
            }
            f.events.push_back({id,bits,k});
            if(f.first->model=="tested") for(auto& b:c.members)
                f.events.back().offsets.push_back(findParam(m.basics.at(b).parameters,"time_to_first_test"));
            ++counts[k];
        }
        for(int k=1;k<=n;++k) if(k<f.lastGreek || k==n)
            require(counts[k]==choose(n,k),"incomplete "+g.model+" combinations in "+key);
    } else {
        f.greek=g.factors;
        if(g.model=="beta-factor") f.greek={{2,g.factors.begin()->second}};
        if(g.model=="alpha-factor") {
            double denom=0;
            for(auto& [k,a]:g.factors) denom+=(opt.staggered?1:k)*a;
            require(denom>0,"invalid Alpha distribution "+key);
            f.alphaShare.resize(n+1);
            for(auto& [k,a]:g.factors) f.alphaShare[k]=(opt.staggered?1:k)*a/denom;
        }
        for(int k=1;k<=n;++k) {
            if(g.model=="alpha-factor" ? f.alphaShare[k]==0 : (k!=n && k>=f.greek.rbegin()->first)) continue;
            require(choose(n,k)+f.events.size()<=100000,"too many XML causes in "+key);
            std::function<void(int,int,Mask)> add=[&](int lo,int left,Mask bits) {
                if(!left) {f.events.push_back({key+"/"+std::to_string(bits),bits,k});return;}
                for(int i=lo;i<=n-left;++i) add(i+1,left-1,bits|(Mask(1)<<i));
            };
            add(0,k,0);
        }
    }
    return f;
}
inline vector<double> quantify(const Family& f,const Options& opt,const Patch& changes) {
    const auto& g=*f.group;
    const int n=int(g.members.size());
    double total=g.distribution.value_or(0);
    auto rho=f.greek;
    Reliability basis;
    bool stagger=false;
    if(f.first) {
        require(supportedBasis(f.first->model),
                "unsupported RS reliability model "+f.first->model+" in "+f.key);
        if(changes.count(f.key)) total=changes.at(f.key);
        else {
            basis=resolveBasis(f.first->model,f.first->parameters,changes,f.key);
            stagger=f.first->model=="tested" && !opt.rsMean;
            if(!stagger) total=unavailability(basis,f.first->model,opt,f.key);
        }
        for(int k=2;k<=f.lastGreek;++k)
            rho[k]=probability(number(*findParam(g.parameters,k==2?"beta":k==3?"gamma":"delta"),changes));
    }
    vector<double> share=f.alphaShare;
    if(share.empty()) {
        share.resize(n+1);
        double remaining=1;
        for(auto& [level,r]:rho) {
            share[level-1]=remaining*(1-r);
            remaining*=r;
        }
        share[n]=remaining; // residual probability belongs to the all-members event
    }
    vector<double> q,check(n);
    q.reserve(f.events.size());
    for(auto& e:f.events) {
        if(stagger) {
            // Use the original mask even when only a subset of members is queried.
            basis.first.clear();
            for(auto tf:e.offsets) basis.first.push_back(tf?number(*tf,changes):basis.interval);
            total=unavailability(basis,"tested",opt,e.key);
        }
        double weight=share[e.order]/choose(n-1,e.order-1);
        double p=probability(total*weight);
        for(int j=0;j<n;++j) if(e.bits&(Mask(1)<<j)) check[j]+=weight;
        q.push_back(changes.count(e.key)?changes.at(e.key):p);
    }
    for(auto x:check) require(std::abs(x-1)<=1e-11,"CCF allocation mismatch "+f.key);
    return q;
}
} // namespace app::ccf
