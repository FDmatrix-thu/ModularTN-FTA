#pragma once
#include "ccf_tensor.hpp"

namespace app::ccf {
// A cause is allocated once, even when several projected members use it.
inline void expand(Layout& l,Binding& b,const Projection& p,const vector<double>& q,bool planOnly) {
    auto& nodes=l.graph.nodes;
    vector<vector<int>> causes(p.nodes.size());
    for(auto& [idx,mask]:p.events) {
        int id=int(nodes.size());
        nodes.push_back({0,int(l.edges),{}});
        if(!planOnly) b.value.push_back(q.at(idx));
        for(int j=0;j<int(causes.size());++j) if(mask&(Mask(1)<<j)) causes[j].push_back(id);
    }
    for(int j=0;j<int(causes.size());++j) {
        int id=p.nodes[j];
        if(p.nodes.size()>4) l.graph.chainNodes.push_back(id);
        auto& c=causes[j];
        require(!c.empty(),"CCF member without a cause");
        if(!planOnly) {
            b.value[id]=-1;
            b.neg.append(c.size(),'0');
        }
        nodes[id]={1,int(l.edges),std::move(c)};
        l.edges+=nodes[id].children.size();
    }
}
} // namespace app::ccf
