#pragma once
#include "importance.hpp"
#include <mutex>
#include <typeindex>
#include <tuple>
#include <set>

// A cache entry cannot outlive the identity of its topology. ModuleCache
// interns only exact graph keys. The extra discriminator covers mode-specific
// inputs such as recipe budgets, polarities and fixed Boolean values.
namespace tn {
class ReuseCache {
    using Key=std::tuple<Modules,std::type_index,std::string>;
    struct Entry {std::shared_ptr<const void> ptr;size_t bytes;std::uint64_t access;};
    std::map<Key,Entry> slots;
    std::set<Modules> admitted;
    std::mutex mutex;
    size_t bytes=0;
    std::uint64_t tick=0;
    static constexpr size_t limit=128u<<20;
public:
    // An active calculation keeps its own references. Once its DAG is
    // evicted, late publishers must not pin an unreachable plan or table.
    void admit(const Modules& dag){
        std::lock_guard<std::mutex> guard(mutex);
        admitted.insert(dag);
    }
    void remove(const Modules& dag){
        std::lock_guard<std::mutex> guard(mutex);
        admitted.erase(dag);
        for(auto it=slots.begin();it!=slots.end();){
            if(std::get<0>(it->first)==dag){bytes-=it->second.bytes;it=slots.erase(it);}
            else ++it;
        }
    }
    template<class T> std::shared_ptr<const T> get(const Modules& dag,const std::string& key={}){
        std::lock_guard<std::mutex> guard(mutex);
        auto it=slots.find(Key{dag,typeid(T),key});
        if(it==slots.end())return {};
        it->second.access=++tick;
        return std::static_pointer_cast<const T>(it->second.ptr);
    }
    template<class T> void put(const Modules& dag,const std::string& key,const std::shared_ptr<T>& ptr,size_t size){
        if(!dag||!ptr)return;
        size+=sizeof(T)+key.size()+192;
        if(size>limit)return;
        std::lock_guard<std::mutex> guard(mutex);
        if(!admitted.count(dag))return;
        Key id{dag,typeid(T),key};
        auto it=slots.find(id);
        if(it!=slots.end()){bytes-=it->second.bytes;slots.erase(it);}
        while(slots.size()>=512||bytes+size>limit){
            auto oldest=std::min_element(slots.begin(),slots.end(),[](const auto& a,const auto& b){
                return a.second.access<b.second.access;
            });
            bytes-=oldest->second.bytes;
            slots.erase(oldest);
        }
        slots.emplace(std::move(id),Entry{ptr,size,++tick});
        bytes+=size;
    }
};
template<class T> size_t storage(const vector<T>& v){return v.capacity()*sizeof(T);}
inline size_t planBytes(const Plan& p){
    size_t size=storage(p.parts);
    for(auto& m:p.parts){
        size+=storage(m.steps)+storage(m.index)+storage(m.offsets)+storage(m.seeds);
        for(auto& s:m.steps){
            size+=storage(s.operands);
            for(auto& x:s.operands)size+=storage(x.positions);
        }
    }
    return size;
}
using FrozenPlan=std::shared_ptr<const Plan>;
inline FrozenPlan obtainPlan(const Graph& graph,bool numeric,const Modules& dag,int threads,
                             ReuseCache* cache,bool& hit,PlanTimes* work=nullptr){
    if(numeric&&cache&&dag){
        if(auto p=cache->get<Plan>(dag)){hit=true;return p;}
    }
    auto p=std::make_shared<Plan>(compile(graph,numeric,work,nullptr,dag,threads));
    if(numeric&&cache&&dag&&p->workspace)cache->put(dag,"",p,planBytes(*p));
    return p;
}
using Recipes=vector<grad::Recipe>;
inline std::shared_ptr<const Recipes> obtainRecipes(const Plan& p,const GradientOptions& opt,ReuseCache* cache,bool& hit){
    auto key=opt.mode+"/"+std::to_string(opt.memoryMB);
    if(cache)if(auto r=cache->get<Recipes>(p.structure,key)){hit=true;return r;}
    auto r=std::make_shared<Recipes>(grad::prepareRecipes(p,opt));
    if(cache){
        size_t size=storage(*r);
        for(auto& x:*r)size+=storage(x.blocks)+storage(x.offset)+storage(x.active);
        cache->put(p.structure,key,r,size);
    }
    return r;
}
inline void publish(ReuseCache* cache,const Plan& p,const std::shared_ptr<ModuleState>& state){
    if(!cache||!state)return;
    auto& b=state->binding;
    size_t size=storage(b.value)+b.neg.capacity()+storage(b.joint)+storage(state->outputs)
                +storage(state->local)+storage(state->localValid);
    for(auto& x:b.joint)if(x)size+=storage(*x)+64;
    cache->put(p.structure,"",state,size);
}
} // namespace tn
