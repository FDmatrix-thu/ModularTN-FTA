#pragma once
#include "profile.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>

namespace tn {
using std::vector;
using std::runtime_error;
using std::size_t;

// Nodes are in stable name order. k=0 denotes a basic event.
// Every edge has a runtime sign slot, including sequence outcomes.
struct Node { int k, edge; vector<int> children; };
struct Graph {
    int root;
    vector<Node> nodes;
    vector<vector<int>> joint;
    vector<int> chainNodes; // expansion: ORs ordered by global cause id
};
struct Binding {
    vector<double> value; // basic probability or gate override (-1 means compute)
    std::string neg;
    vector<std::shared_ptr<const vector<double>>> joint;
};

// Integer-indexed implementation of branchingUsingSGS and transforming.
// Only reachable, acyclic graphs with unique gate inputs are accepted.
inline vector<int> modules(const Graph& graph) {
    const int n = int(graph.nodes.size());
    vector<int> label(n), parent(n, -1), order(n), stack{graph.root};
    std::iota(label.begin(), label.end(), 0);
    int tick = 1;
    order.at(graph.root) = tick;
    while (!stack.empty()) {
        int u = stack.back(); stack.pop_back();
        for (int v : graph.nodes[u].children) {
            if (parent[v] < 0) {
                parent[v] = u;
                stack.push_back(v);
                order[v] = ++tick;
                continue;
            }
            int a = label[parent[v]], b = label[u];
            vector<int> changed;
            while (a != b) {
                int& w = order[a] < order[b] ? b : a;
                changed.push_back(w);
                if (parent[w] < 0) throw runtime_error("invalid SGS ancestry");
                w = label[parent[w]];
            }
            parent[v] = a;
            for (int i : changed) label[i] = a;
        }
    }
    if (tick != n) throw runtime_error("unreachable input");
    return label;
}

// Immutable, binding-independent topology. A part owns its internal nodes
// and only reads the roots of its children. Indices are in postorder.
struct ModuleGraph {
    struct Part {int root,depth;vector<int> ids,children;};
    vector<Part> parts;
    vector<vector<int>> levels;
    vector<int> jointOf,rootPart;
    size_t breadth=1;
};
using Modules=std::shared_ptr<const ModuleGraph>;
inline Modules discover(const Graph& graph){
    const int count=int(graph.nodes.size());
    auto out=std::make_shared<ModuleGraph>();
    // One virtual shared child per group prevents SGS from cutting across
    // correlated leaves. Virtual children never become numerical variables.
    auto& jointOf=out->jointOf;
    auto label=[&] {
        if(graph.joint.empty()) return modules(graph);
        Graph augmented=graph;
        jointOf.assign(count,-1);
        for(int i=0;i<int(graph.joint.size());++i) {
            const auto& scope=graph.joint[i];
            if(scope.empty() || scope.size()>22) throw runtime_error("invalid joint order");
            int dummy=int(augmented.nodes.size());
            augmented.nodes.push_back(Node{});
            for(int v:scope) {
                if(jointOf.at(v)!=-1 || graph.nodes[v].k) throw runtime_error("invalid joint member");
                jointOf[v]=i;
                augmented.nodes[v].children.push_back(dummy);
            }
        }
        return modules(augmented);
    }();
    vector<int> owner(count,-1);
    out->rootPart.assign(count,-1);
    std::function<int(int)> build=[&](int root){
        ModuleGraph::Part part{root,0};
        std::function<void(int)> visit=[&](int v){
            if(v!=root){
                if(owner[v]==root)return;
                if(owner[v]!=-1)throw runtime_error("shared module input");
                owner[v]=root;
            }
            part.ids.push_back(v);
            if(v!=root&&label[v]==v&&graph.nodes[v].k){
                int child=build(v);
                part.children.push_back(child);
                part.depth=std::max(part.depth,1+out->parts[child].depth);
                return;
            }
            for(int c:graph.nodes[v].children)visit(c);
        };
        visit(root);
        std::sort(part.ids.begin(),part.ids.end());
        const int id=int(out->parts.size());
        if(int(out->levels.size())<=part.depth)out->levels.resize(part.depth+1);
        auto& level=out->levels[part.depth];
        level.push_back(id);
        out->breadth=std::max(out->breadth,level.size());
        out->rootPart[root]=id;
        out->parts.push_back(std::move(part));
        return id;
    };
    build(graph.root);
    return out;
}

// A wave never crosses a dependency level. Each job gets an exclusive
// workspace slice. A task larger than the concurrency budget runs alone.
struct ModuleWaves {
    struct Wave {vector<std::pair<int,size_t>> jobs;size_t size=0;};
    vector<Wave> waves;
    size_t peak=0;
    int lanes=1;
};
template<class Size,class Cost>
ModuleWaves packModules(const vector<vector<int>>& levels,int threads,size_t budget,Size words,Cost cost){
    ModuleWaves out;
    for(auto level:levels){
        if(threads>1)std::stable_sort(level.begin(),level.end(),[&](int a,int b){return cost(a)>cost(b);});
        if(level.empty())continue;
        out.waves.emplace_back();
        for(int i:level){
            auto need=words(i);
            auto& prev=out.waves.back();
            if(!prev.jobs.empty()&&(int(prev.jobs.size())>=threads||prev.size+need>budget))
                out.waves.emplace_back();
            auto& w=out.waves.back();
            w.jobs.emplace_back(i,w.size);
            w.size+=need;
            out.peak=std::max(out.peak,w.size);
            out.lanes=std::max(out.lanes,int(w.jobs.size()));
        }
    }
    return out;
}
template<class F> void runWave(const ModuleWaves::Wave& w,F task){
    int n=int(w.jobs.size());
    auto run=[&](int i){task(w.jobs[i].first,w.jobs[i].second);};
    if(n==1)run(0);
    else tbb::parallel_for(0,n,run);
}

enum class Op { Prior, Evidence, Copy, And, Or, JointPrior };
struct Wire { int var, sign = -1; };
struct Seed {
    Op op;
    int source;  // prior/submodule id or original gate id for overrides
    int signA = -1, signB = -1;
};
struct Operand { int factor; vector<int> positions; size_t lut=0, src=0; };
struct Step { int width; vector<Operand> operands; };
struct Module {
    int root;
    vector<Seed> seeds;
    vector<Step> steps;
    vector<size_t> offsets;
    vector<unsigned> index;
    size_t words=0, seedWords=0;
    int width=0;
};
struct Plan {
    int nodes = 0, width = 0, maxNetwork = 0;
    std::uint64_t states = 0;
    size_t workspace=0;
    Modules structure;
    vector<Module> parts; // leaves first
};

// Only optional Top-K probes supply a budget. Regular TN planning and
// explicit Max-Product runs retain the original unrestricted search.
struct PlanBudget {
    size_t work=0,limit=4000000;
    int width=10;
    std::uint64_t states=60000;
};
struct PlanSkipped : runtime_error {using runtime_error::runtime_error;};

inline vector<int> minFill(const vector<vector<int>>& scopes, int n, Plan& plan,const vector<int>& prefix,PlanBudget* budget=nullptr) {
    vector<std::set<int>> adj(n);
    for (auto& scope : scopes)
        for (int x : scope) for (int y : scope) if (x != y) adj[x].insert(y);
    vector<int> order;
    vector<bool> done(n);
    for (int i = 0; i < n; ++i) {
        if(budget&&(budget->work+=size_t(n))>budget->limit)throw PlanSkipped("work");
        int best = -1, cost = INT32_MAX, degree = INT32_MAX;
        if(i<int(prefix.size())) {
            best=prefix[i];
            if(done.at(best)) throw runtime_error("duplicate prefix variable");
            degree=int(adj[best].size());
        } else for (int j = 0; j < n; ++j) {
            if (done[j]) continue;
            int d = int(adj[j].size());
            if (!cost && d >= degree) continue;
            if(budget&&(budget->work+=size_t(d)*d)>budget->limit)throw PlanSkipped("work");
            int fill = 0;
            for (int x : adj[j]) {
                for (int y : adj[j]) if (x < y && !adj[x].count(y)) ++fill;
                if (fill > cost) break;
            }
            if (fill < cost || (fill == cost && d < degree)) {
                best = j; degree = d; cost = fill;
            }
        }
        if(budget&&degree>budget->width)throw PlanSkipped("width");
        if (degree > 60) throw runtime_error("width exceeds planning capacity");
        plan.width = std::max(plan.width, degree);
        auto visits = std::uint64_t{1} << (degree + 1);
        if (UINT64_MAX - plan.states < visits) throw runtime_error("state count overflow");
        plan.states += visits;
        if(budget&&plan.states>budget->states)throw PlanSkipped("states");
        for (int x : adj[best]) {
            adj[x].erase(best);
            for (int y : adj[best]) if (x != y) adj[x].insert(y);
        }
        done[best] = true;
        order.push_back(best);
    }
    return order;
}

// Schedule each factor exactly once, at its first eliminated variable.
// local bit 0 is the summation bit. No factor searches during execution.
inline void schedule(Module& m, vector<vector<int>>& scopes, int n, Plan& plan,PlanTimes* times,const vector<int>& prefix,PlanBudget* budget=nullptr) {
    Watch timer(times!=nullptr);
    const auto order = minFill(scopes, n, plan,prefix,budget);
    if(times) times->order+=timer.split();
    vector<int> rank(n);
    vector<vector<int>> queue(n);
    for (int i=0; i<n; ++i) rank[order[i]] = i;
    auto enqueue = [&](int id) {
        int pos = n;
        for (int v : scopes[id]) pos = std::min(pos, rank[v]);
        if (pos < n) queue[pos].push_back(id);
    };
    for (int i=0; i<int(scopes.size()); ++i) enqueue(i);
    for (int i=0; i<n; ++i) {
        vector<int> local{order[i]};
        Step step{};
        step.operands.reserve(queue[i].size());
        if (queue[i].empty()) throw runtime_error("unconstrained variable");
        for (int id : queue[i]) {
            Operand op{id, {}};
            op.positions.reserve(scopes[id].size());
            for (int v : scopes[id]) {
                auto it = std::find(local.begin(), local.end(), v);
                op.positions.push_back(int(it - local.begin()));
                if (it == local.end()) local.push_back(v);
            }
            step.operands.push_back(std::move(op));
        }
        step.width = int(local.size()) - 1;
        m.steps.push_back(std::move(step));
        scopes.emplace_back(local.begin()+1, local.end());
        enqueue(int(scopes.size())-1);
    }
    if(times) times->schedule+=timer.ms();
}

// Factors have a single consumer. Allocate the destination before
// returning its input slots, so all outputs can be computed concurrently.
inline void layout(Module& m, Plan& plan) {
    vector<size_t> freeSlots[23];
    auto reserve=[&](int w) {
        auto& slots=freeSlots[w];
        if (slots.empty()) {
            m.offsets.push_back(m.words);
            m.words+=size_t(1)<<w;
        } else {
            m.offsets.push_back(slots.back());
            slots.pop_back();
        }
    };
    for (const auto& s:m.seeds)
        reserve(s.op==Op::JointPrior?s.signA:s.op==Op::Copy?2:s.op==Op::And||s.op==Op::Or?3:1);
    m.seedWords=m.words;
    for (auto& step:m.steps) {
        m.width=std::max(m.width,step.width);
        reserve(step.width);
        for (auto& in:step.operands) {
            in.src=m.offsets[in.factor];
            freeSlots[in.positions.size()].push_back(in.src);
            // Split a 23-bit index into at most three byte lookups.
            in.lut=m.index.size();
            for (int shift=0;shift<=step.width;shift+=8) {
                unsigned len=1u<<std::min(8,step.width+1-shift);
                size_t start=m.index.size();
                m.index.resize(start+len);
                unsigned bit[8]={};
                for (int j=0;j<int(in.positions.size());++j) {
                    int k=in.positions[j]-shift;
                    if (k>=0 && k<8) bit[k]=1u<<j;
                }
                for (unsigned mask=1,b=0;mask<len;mask*=2,++b)
                    for (unsigned i=0;i<mask;++i)
                        m.index[start+mask+i]=m.index[start+i]|bit[b];
            }
        }
    }
    plan.workspace=std::max(plan.workspace,m.words);
}

inline Plan compile(const Graph& graph,bool numeric=true,PlanTimes* times=nullptr,PlanBudget* budget=nullptr,
                    Modules structure={},int planningThreads=1){
    Watch timer(times!=nullptr);
    Plan plan;
    plan.nodes = int(graph.nodes.size());
    plan.structure=structure?std::move(structure):discover(graph);
    if(times)times->sgs=timer.split();
    const auto& dag=*plan.structure;
    const auto& jointOf=dag.jointOf;
    const std::set<int> chains(graph.chainNodes.begin(),graph.chainNodes.end());
    const size_t count=dag.parts.size();
    plan.parts.resize(count);
    auto build=[&](size_t i,Plan& metrics,PlanTimes* work){
        const auto& part=dag.parts[i];
        int root=part.root;
        Module m{root};
        std::map<int,int> ids;
        for(int v:part.ids)ids.emplace(v,0);
        int n=0;
        for (auto& p : ids) p.second=n++;
        vector<vector<int>> scopes;
        scopes.reserve(ids.size()*2+1);
        m.seeds.reserve(ids.size()+1);
        auto binary = [&](Op op, Wire a, Wire b, int z, int src=-1) {
            scopes.push_back({a.var,b.var,z});
            m.seeds.push_back({op,src,a.sign,b.sign});
            return Wire{z};
        };
        std::map<int,vector<int>> beforeCause;
        for (auto [v,y] : ids) {
            const Node& node=graph.nodes[v];
            if(!jointOf.empty() && jointOf[v]>=0) {
                int slot=jointOf[v];
                const auto& members=graph.joint[slot];
                if(v==members.front()) {
                    vector<int> scope;
                    for(int member:members) {
                        if(!ids.count(member)) throw runtime_error("joint prior crosses a module boundary");
                        scope.push_back(ids.at(member));
                    }
                    scopes.push_back(std::move(scope));
                    m.seeds.push_back({Op::JointPrior,slot,int(members.size())});
                }
                continue;
            }
            if (!node.k || (v!=root && dag.rootPart[v]>=0)) {
                scopes.push_back({y});
                m.seeds.push_back({Op::Prior,v});
                continue;
            }
            vector<Wire> x;
            x.reserve(node.children.size());
            for (int c : node.children) x.push_back({ids.at(c),node.edge+int(x.size())});
            const int count=int(x.size());
            if(!chains.empty() && chains.count(v)) {
                // Track one running OR per member. Consume old accumulators
                // before summing out their shared cause; keep final outputs.
                int prev=count==1?y:n++;
                scopes.push_back({x[0].var,prev});
                m.seeds.push_back({Op::Copy,count==1?v:-1,x[0].sign});
                beforeCause.try_emplace(node.children[0]);
                for(int i=1;i<count;++i) {
                    beforeCause[node.children[i]].push_back(prev);
                    bool last=i==count-1;
                    prev=binary(Op::Or,Wire{prev},x[i],last?y:n++,last?v:-1).var;
                }
            } else if (count==1) {
                scopes.push_back({x[0].var,y});
                m.seeds.push_back({Op::Copy,v,x[0].sign});
            } else if (node.k==1 || node.k==count) {
                std::function<Wire(int,int)> split = [&](int a,int b) {
                    if (b-a==1) return x[a];
                    int mid=(a+b)/2;
                    Wire left=split(a,mid), right=split(mid,b);
                    bool last=a==0 && b==count;
                    return binary(node.k==1?Op::Or:Op::And,left,right,last?y:n++,last?v:-1);
                };
                split(0,count);
            } else {
                // D(i,j) = D(i-1,j) OR (X_i AND D(i-1,j-1)).
                std::map<std::pair<int,int>,Wire> memo;
                std::function<Wire(int,int)> ge = [&](int i,int j) {
                    if (i==1) return x[0];
                    auto key=std::make_pair(i,j);
                    if (memo.count(key)) return memo.at(key);
                    bool last=i==count && j==node.k;
                    int z=last?y:n++;
                    if (j==1 || j==i) {
                        Wire a=ge(i-1,std::min(i-1,j));
                        binary(j==1?Op::Or:Op::And,a,x[i-1],z,last?v:-1);
                    } else {
                        Wire a=ge(i-1,j-1), b=ge(i-1,j);
                        Wire t=binary(Op::And,a,x[i-1],n++);
                        binary(Op::Or,b,t,z,last?v:-1);
                    }
                    return memo[key]=Wire{z};
                };
                ge(count,node.k);
            }
        }
        scopes.push_back({ids.at(root)});
        m.seeds.push_back({Op::Evidence,-1});
        metrics.maxNetwork=std::max(metrics.maxNetwork,n);
        m.steps.reserve(n);
        vector<int> prefix;
        for(auto& [cause,accumulators]:beforeCause) {
            prefix.insert(prefix.end(),accumulators.begin(),accumulators.end());
            prefix.push_back(ids.at(cause));
        }
        schedule(m,scopes,n,metrics,work,prefix,budget);
        plan.parts[i]=std::move(m);
    };
    // Only the numerical values depend on children. Planning uses their
    // *IDs*, so even parent and child schedules may be compiled together.
    // Optional Top-K probes retain their single cumulative planning budget.
    if(!budget&&planningThreads>1&&count>1){
        vector<size_t> order(count);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){
            return dag.parts[a].ids.size()>dag.parts[b].ids.size();
        });
        vector<Plan> metrics(count);
        vector<PlanTimes> work(times?count:0);
        auto dispatch=[&](auto fn){
            std::atomic<size_t> cursor{0};
            tbb::parallel_for(0,std::min(int(count),planningThreads),[&](int){
                for(;;){
                    size_t slot=cursor.fetch_add(1,std::memory_order_relaxed);
                    if(slot>=count)break;
                    fn(order[slot]);
                }
            });
        };
        dispatch([&](size_t i){
            Watch w(times!=nullptr);
            build(i,metrics[i],times?&work[i]:nullptr);
            if(times)work[i].network=std::max(0.,w.ms()-work[i].order-work[i].schedule);
        });
        for(size_t i=0;i<count;++i){
            const auto& m=metrics[i];
            plan.width=std::max(plan.width,m.width);
            plan.maxNetwork=std::max(plan.maxNetwork,m.maxNetwork);
            if(UINT64_MAX-plan.states<m.states)throw runtime_error("state count overflow");
            plan.states+=m.states;
            if(times){
                times->order+=work[i].order;times->schedule+=work[i].schedule;times->network+=work[i].network;
            }
        }
        if(numeric&&plan.width<=22&&plan.states<=80000000){
            dispatch([&](size_t i){
                Watch w(times!=nullptr);
                layout(plan.parts[i],metrics[i]);
                if(times)work[i].layout=w.ms();
            });
            for(size_t i=0;i<count;++i){
                plan.workspace=std::max(plan.workspace,metrics[i].workspace);
                if(times)times->layout+=work[i].layout;
            }
        }
        return plan;
    }
    for(size_t i=0;i<count;++i)build(i,plan,times);
    if(times) times->network=std::max(0.,timer.split()-times->order-times->schedule);
    if (numeric && plan.width<=22 && plan.states<=80000000)
        for (auto& m:plan.parts) layout(m,plan);
    if(times) times->layout=timer.ms();
    return plan;
}

inline double checked(double scale) {
    if (!std::isfinite(scale) || scale<0 || scale>1+1e-10)
        throw runtime_error("invalid contraction result");
    return std::min(1.0,scale);
}

inline void seed(const Module& m,const Binding& inputs,const vector<double>& values,double* data) {
    auto neg=[&](int k){return k>=0 && inputs.neg.at(k)=='1';};
    for (size_t j=0;j<m.seeds.size();++j) {
        const auto& s=m.seeds[j];
        double* f=data+m.offsets[j];
        if (s.op==Op::JointPrior) {
            const auto& table=inputs.joint.at(s.source);
            if(!table || table->size()!=(size_t(1)<<s.signA)) throw runtime_error("joint prior size mismatch");
            std::copy(table->begin(),table->end(),f);
        } else if (s.op==Op::Prior) {
            double p=values.at(s.source);
            if (!(p>=0 && p<=1)) throw runtime_error("invalid prior");
            f[0]=1-p; f[1]=p;
        } else if (s.op==Op::Evidence) {
            f[0]=0; f[1]=1;
        } else {
            int count=s.op==Op::Copy?2:4;
            bool na=neg(s.signA), nb=neg(s.signB);
            double clamp=s.source>=0 ? inputs.value[s.source] : -1;
            for (int i=0;i<count;++i) {
                bool a=bool(i&1)^na, b=bool(i&2)^nb;
                bool o=s.op==Op::And ? a&&b : s.op==Op::Or ? a||b : a;
                if (clamp>=0) o=clamp==1;
                f[i]=!o; f[i+count]=o;
            }
        }
    }
}

inline double contract(const Module& m,double* data,bool parallel) {
    double scale=1;
    size_t next=m.seeds.size();
    for (const auto& step:m.steps) {
        double* dst=data+m.offsets[next++];
        unsigned len=1u<<step.width;
        auto loop=[&](const tbb::blocked_range<unsigned>& range) {
            for (unsigned i=range.begin();i<range.end();++i) {
                double sum=0;
                for (unsigned a=i*2;a<i*2+2;++a) {
                    double prod=1;
                    for (const auto& in:step.operands) {
                        const unsigned* lut=m.index.data()+in.lut;
                        unsigned k=lut[a&255];
                        if (len>=256) k|=lut[256+((a>>8)&255)];
                        if (len>=65536) k|=lut[512+(a>>16)];
                        prod*=data[in.src+k];
                        if (prod==0) break;
                    }
                    sum+=prod;
                }
                dst[i]=sum;
            }
        };
        tbb::blocked_range<unsigned> range(0,len,512);
        if (parallel && len>=4096) tbb::parallel_for(range,loop);
        else loop(range);
        if (!step.width) scale*=dst[0];
    }
    return checked(scale);
}

inline ModuleWaves numericWaves(const Plan& p,int threads,size_t bytes){
    if(threads<2||p.structure->breadth<2||!p.workspace)return {};
    return packModules(p.structure->levels,threads,bytes/sizeof(double),
        [&](int i){return p.parts[i].words;},
        [&](int i){return p.parts[i].words+p.parts[i].steps.size();});
}
struct Influence {double low=0,high=0,slope=0;};
// Immutable after publication. Store only the module interfaces, never a
// contraction tape or a derivative already multiplied by a parent slope.
struct ModuleState {
    Binding binding;
    vector<double> outputs;
    vector<Influence> local;
    vector<char> localValid;
};
struct Delta {
    std::shared_ptr<const ModuleState> previous;
    vector<char> dirty;
    size_t reused=0;
    bool skip(size_t i)const{return !dirty.empty()&&!dirty[i];}
    void restore(const Plan& p,vector<double>& values)const{
        if(previous)for(size_t i=0;i<p.parts.size();++i)
            if(skip(i))values[p.parts[i].root]=previous->outputs[i];
    }
};
inline Delta changes(const Plan& p,const Binding& b,std::shared_ptr<const ModuleState> prior,bool gradient){
    if(!prior)return {};
    Delta d{prior,vector<char>(p.parts.size())};
    const auto& old=prior->binding;
    auto changed=[&](int sign){return sign>=0&&b.neg.at(sign)!=old.neg.at(sign);};
    for(size_t i=0;i<p.parts.size();++i){
        bool dirty=gradient&&(prior->localValid.empty()||!prior->localValid[i]);
        for(int child:p.structure->parts[i].children)dirty|=d.dirty[child]!=0;
        for(const auto& s:p.parts[i].seeds){
            if(dirty)break;
            if(s.op==Op::JointPrior){
                const auto& x=b.joint.at(s.source);const auto& y=old.joint.at(s.source);
                dirty=x!=y&&(!x||!y||*x!=*y);
            }else{
                dirty=(s.source>=0&&b.value.at(s.source)!=old.value.at(s.source))
                    ||changed(s.signA)||changed(s.signB);
            }
        }
        d.dirty[i]=dirty;
        d.reused+=!dirty;
    }
    return d;
}
inline void remember(const Plan& p,const Binding& b,const vector<double>& values,
                     const Delta* delta,ModuleState& next,const vector<Influence>* local=nullptr){
    next.binding=b;
    next.outputs.resize(p.parts.size());
    for(size_t i=0;i<p.parts.size();++i)next.outputs[i]=values[p.parts[i].root];
    if(local){
        next.local=*local;
        next.localValid.assign(p.parts.size(),1);
    }else if(delta&&delta->previous&&!delta->previous->localValid.empty()){
        next.local=delta->previous->local;
        next.localValid=delta->previous->localValid;
        for(size_t i=0;i<p.parts.size();++i)if(!delta->skip(i))next.localValid[i]=0;
    }
}
inline double execute(const Plan& plan,const Binding& inputs,bool parallel=true,const ModuleWaves* schedule=nullptr,
                      const Delta* delta=nullptr,ModuleState* next=nullptr) {
    if (!plan.workspace) throw runtime_error("numerical workload exceeds TN prototype limits");
    if(delta&&delta->reused==plan.parts.size()&&!next)return delta->previous->outputs.back();
    auto values=inputs.value;
    if(delta)delta->restore(plan,values);
    // Job-local storage remains valid even if TBB steals work during a nested loop.
    // Every live slot is overwritten before its first read. Avoid clearing large unused slots.
    const bool split=schedule&&schedule->lanes>1;
    size_t space=split?schedule->peak:plan.workspace;
    if(delta&&delta->reused){
        space=0;
        if(split){
            for(auto& w:schedule->waves)for(auto [i,off]:w.jobs)
                if(!delta->skip(i))space=std::max(space,off+plan.parts[i].words);
        }else for(size_t i=0;i<plan.parts.size();++i)
            if(!delta->skip(i))space=std::max(space,plan.parts[i].words);
    }
    std::unique_ptr<double[]> data(new double[space]);
    if(split){
        for(const auto& wave:schedule->waves)runWave(wave,[&](int i,size_t offset){
            if(delta&&delta->skip(i))return;
            const auto& m=plan.parts[i];
            auto* slice=data.get()+offset;
            seed(m,inputs,values,slice);
            values[m.root]=contract(m,slice,parallel);
        });
    }else for (size_t i=0;i<plan.parts.size();++i) {
        if(delta&&delta->skip(i))continue;
        const auto& m=plan.parts[i];
        seed(m,inputs,values,data.get());
        values[m.root]=contract(m,data.get(),parallel);
    }
    if(next)remember(plan,inputs,values,delta,*next);
    return values.at(plan.parts.back().root);
}
} // namespace tn

