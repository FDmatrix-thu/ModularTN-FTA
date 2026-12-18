#pragma once
#include "frontend.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <atomic>
#include <bitset>
#include <numeric>
#include <queue>
#include <unordered_set>

// A cut is a partial assignment. Its score omits every unspecified event.
// Keep products of the input binary64 values exact, including complements,
// so that integer log-weight rounding cannot reorder the Kth boundary.
namespace app::topk {
using Big=boost::multiprecision::cpp_int;
struct Weight {
    Big m=1;
    int exponent=0,zeros=0,order=0;
    bool valid=true;
    static Weight bad(){Weight w;w.valid=false;return w;}
    static Weight real(double p,bool neg=false) {
        require(std::isfinite(p)&&p>=0&&(!neg||p<=1),"invalid Top-K weight");
        Weight w;
        int exp=0;
        double f=std::frexp(p,&exp);
        w.m=std::uint64_t(std::ldexp(f,53));w.exponent=exp-53;
        if(neg)w.m=(Big(1)<<(-w.exponent))-w.m;
        if(!w.m){w.m=1;w.exponent=0;w.zeros=1;}
        else {int n=boost::multiprecision::lsb(w.m);w.m>>=n;w.exponent+=n;}
        return w;
    }
    int power()const{return exponent+int(boost::multiprecision::msb(m));}
    double fraction()const{
        int shift=int(boost::multiprecision::msb(m))-52;
        return std::ldexp((m>>std::max(0,shift)).convert_to<double>(),-52-std::min(0,shift));
    }
    double number()const{return zeros?0:std::ldexp(fraction(),power());}
    double log10value()const{return std::log10(fraction())+power()*std::log10(2.);}
    friend Weight operator*(const Weight& a,const Weight& b){
        if(!a.valid||!b.valid)return bad();
        return {a.m*b.m,a.exponent+b.exponent,a.zeros+b.zeros,a.order+b.order,true};
    }
    // A proper subset always wins, even in the presence of p=0 or p=1.
    friend bool operator<(const Weight& a,const Weight& b){
        if(!a.valid||!b.valid)return !a.valid&&b.valid;
        if(a.zeros!=b.zeros)return a.zeros>b.zeros;
        if(a.power()!=b.power())return a.power()<b.power();
        int d=a.exponent-b.exponent;
        int cmp=d>0?Big(a.m<<d).compare(b.m):d<0?a.m.compare(Big(b.m<<(-d))):a.m.compare(b.m);
        if(cmp)return cmp<0;
        return a.order>b.order;
    }
};
using IDs=vector<int>;
inline void canonical(IDs& v){
    std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());
}
struct Cut {
    Weight score;
    IDs lits;
};
using Cuts=vector<Cut>;
inline bool better(const Cut& a,const Cut& b){
    if(a.score<b.score)return false;
    return b.score<a.score || a.lits<b.lits;
}
inline Cut join(const Cut& a,const Cut& b){
    Cut c{a.score*b.score,a.lits};
    c.lits.insert(c.lits.end(),b.lits.begin(),b.lits.end());
    std::inplace_merge(c.lits.begin(),c.lits.begin()+a.lits.size(),c.lits.end());
    return c;
}
struct Timings {
    double formula=0,consensus=0,probe=0,simplify=0,partition=0,selection=0,
        originalPlan=0,rewrittenPlan=0,search=0,contracts=0,trace=0,merge=0,rank=0,parallel=0;
    double* active=nullptr;
    // Each millisecond belongs to exactly one stage, including nested
    // module calls and probes that end up being discarded.
    struct Scope {
        Timings& owner;
        double &bucket,*parent;
        TimerClock::time_point start=TimerClock::now();
        Scope(Timings& t,double& b):owner(t),bucket(b),parent(t.active){owner.active=&bucket;}
        ~Scope(){
            double dt=elapsedMs(start);
            owner.active=parent;
            if(parent)*parent-=dt;
            bucket+=dt;
        }
        Scope(const Scope&)=delete;
    };
    Json json()const{
        return {{"formula",formula},{"consensus",consensus},{"low_order",probe},
            {"simplify",simplify},{"partition",partition},{"selection",selection},
            {"plan_original",originalPlan},{"plan_rewritten",rewrittenPlan},
            {"maxsat",search},{"contraction",contracts},{"traceback",trace},
            {"merge",merge},{"ranking",rank},{"parallel_modules",parallel}};
    }
};
struct Stats {
    Timings ms;
    size_t expanded=0,blocked=0,peak=0,modules=0,merges=0,pairs=0,contractions=0,backtracks=0;
    size_t duplicates=0,blockedStates=0,conflicts=0,bounds=0,pruned=0,visited=0;
    size_t probeRows=0,probeHits=0;
    int mixed=0,width=0,lowOrder=0;
    size_t signedNodes=0,signedStreams=0,signedTerms=0,signedSkips=0,signedReleased=0;
    bool certified=false;
    int satCalls=0,tnCalls=0,discarded=0;
    int lanes=1,mergeLanes=1,bddLanes=1;
    size_t logicHits=0,mergeHits=0,bddHits=0,tensorHits=0,cutHits=0;
    double upperMs=0;
    size_t structural=0,levelCount=0,directSplits=0,parallelTasks=0,parallelBytes=0,bddParts=0;
    Json plans=Json::array();
    void absorb(Stats& x){
        expanded+=x.expanded;blocked+=x.blocked;peak=std::max(peak,x.peak);
        merges+=x.merges;pairs+=x.pairs;contractions+=x.contractions;backtracks+=x.backtracks;
        duplicates+=x.duplicates;blockedStates+=x.blockedStates;conflicts+=x.conflicts;
        bounds+=x.bounds;pruned+=x.pruned;visited+=x.visited;width=std::max(width,x.width);
        signedNodes+=x.signedNodes;signedStreams+=x.signedStreams;signedTerms+=x.signedTerms;
        signedSkips+=x.signedSkips;signedReleased+=x.signedReleased;
        satCalls+=x.satCalls;tnCalls+=x.tnCalls;discarded+=x.discarded;
        bddParts+=x.bddParts;bddLanes=std::max(bddLanes,x.bddLanes);
        bddHits+=x.bddHits;tensorHits+=x.tensorHits;
        for(auto& p:x.plans)plans.push_back(std::move(p));
    }
    Json json()const{
        return {{"expanded",expanded},{"blocked",blocked},{"peak_queue",peak},{"modules",modules},
            {"formula_cache_hits",logicHits},{"merge_plan_hits",mergeHits},{"robdd_cache_hits",bddHits},
            {"tensor_plan_hits",tensorHits},{"reused_cut_tasks",cutHits},{"bound_ms",upperMs},
            {"structural_modules",structural},{"module_levels",levelCount},{"sgs_splits",directSplits},
            {"module_lanes",lanes},{"merge_lanes",mergeLanes},{"robdd_lanes",bddLanes},
            {"robdd_parts",bddParts},{"parallel_tasks",parallelTasks},{"estimated_parallel_bytes",parallelBytes},
            {"heap_merges",merges},{"pairs",pairs},{"contractions",contractions},{"backtracks",backtracks},
            {"mixed_variables",mixed},{"max_width",width},{"timings_ms",ms.json()},
            {"cofactor_nodes",signedNodes},{"cofactor_streams",signedStreams},
            {"cofactor_terms",signedTerms},{"cofactor_skips",signedSkips},{"cofactor_released",signedReleased},
            {"states",visited},{"duplicates",duplicates},{"supersets",blockedStates},
            {"conflicts",conflicts},{"tightened_bounds",bounds},{"bound_prunes",pruned},
            {"low_order",lowOrder},{"probe_prefixes",probeRows},{"probe_hits",probeHits},
            {"certified_low_order",certified},{"maxsat_calls",satCalls},{"tensor_calls",tnCalls},
            {"discarded_searches",discarded},{"plans",plans}};
    }
};
struct Term {
    bool all=false;
    IDs in;
    int literal=-1;
};
struct Formula {
    Modules dag;
    ReuseCache* cache=nullptr;
    string key;
    const Binding* binding=nullptr;
    // 0,1 are constants; signed literals are numbered 2*input + polarity.
    vector<Term> nodes=vector<Term>(2);
    map<std::pair<bool,IDs>,int> gates;
    map<int,int> atoms;
    map<int,Weight> costs;
    vector<string> names;
    // Preserve boundaries only for gates whose immediate variables are
    // distinct SGS children or leaf inputs, before any Boolean rewriting.
    std::unordered_set<int> independent,boundaries;
    size_t arcs=0;
    size_t bytes()const{
        size_t size=storage(nodes)+storage(names)+key.size()+arcs*12+
            (gates.size()+atoms.size()+boundaries.size()+independent.size())*112;
        for(auto& n:names)size+=n.capacity();
        return size;
    }
    Formula freeze()const{
        Formula copy=*this;
        copy.cache=nullptr;copy.binding=nullptr;copy.costs.clear();
        // Event labels belong to the current request. Ranking consults
        // only presence in the name vector, output uses batch.inputNames.
        for(auto& n:copy.names)if(!n.empty())n="x";
        return copy;
    }
    void restore(const Formula& saved,ReuseCache* owner,const Binding& b){
        *this=saved;
        cache=owner;binding=&b;
        for(auto [lit,id]:atoms){
            auto w=Weight::real(probability(b.value.at(lit/2)),lit%2!=0);
            w.order=1;costs.emplace(id,std::move(w));
        }
    }
    int atom(int lit,double p){
        auto [i,created]=atoms.emplace(lit,int(nodes.size()));
        if(created){
            nodes.push_back({false,{},lit});
            auto w=Weight::real(probability(p),lit%2!=0);w.order=1;
            costs.emplace(i->second,std::move(w));
        }
        return i->second;
    }
    int gate(bool all,IDs v){
        const int stop=all?0:1;
        if(std::find(v.begin(),v.end(),stop)!=v.end())return stop;
        v.erase(std::remove(v.begin(),v.end(),1-stop),v.end());
        canonical(v);
        if(v.empty())return 1-stop;
        // Absorb A + A B and its dual without distributing terms.
        if(v.size()>=2){
            IDs keep;
            for(int u:v){
                const auto& sub=nodes[u];
                if(sub.all!=all&&std::any_of(sub.in.begin(),sub.in.end(),[&](int c){
                    return std::binary_search(v.begin(),v.end(),c);
                }))continue;
                keep.push_back(u);
            }
            v=std::move(keep);
        }
        if(v.size()==1)return v.front();
        auto [it,created]=gates.emplace(std::make_pair(all,v),int(nodes.size()));
        if(created){
            arcs+=v.size();
            require(arcs<=4000000 && nodes.size()<400000,"Top-K signed logic exceeds the expansion budget");
            nodes.push_back({all,std::move(v),-1});
        }
        return it->second;
    }
    int threshold(IDs v,int k){
        // Do not deduplicate votes until after the cardinality recurrence.
        k-=int(std::count(v.begin(),v.end(),1));
        v.erase(std::remove_if(v.begin(),v.end(),[](int x){return x<2;}),v.end());
        int n=int(v.size());
        if(k<=0)return 1;
        if(k>n)return 0;
        if(k==1||k==n)return gate(k==n,std::move(v));
        require(size_t(k)*(n-k+1)<=300000,"Top-K voting expansion too large");
        IDs dp(k+1);dp[0]=1;
        for(int i=1;i<=n;++i)
            for(int j=std::min(k,i);j>=std::max(1,k-n+i);--j)
                dp[j]=gate(false,{dp[j],gate(true,{dp[j-1],v[i-1]})});
        return dp[k];
    }
    IDs reachable(int root)const{
        IDs order,stack{root};
        vector<char> used(nodes.size());
        while(!stack.empty()){
            int u=stack.back();stack.pop_back();
            if(used[u])continue;
            used[u]=1;order.push_back(u);
            for(int v:nodes[u].in)stack.push_back(v);
        }
        std::sort(order.begin(),order.end());
        return order;
    }
    int build(const Graph& g,const Binding& b,const vector<std::pair<int,string>>& keys,Stats& stats,const ModuleGraph& dag){
        Timings::Scope phase(stats.ms,stats.ms.formula);
        stats.structural=dag.parts.size();stats.levelCount=dag.levels.size();
        require(g.joint.empty(),"Top-K requires expanded independent causes");
        names.resize(g.nodes.size());
        for(auto& [i,k]:keys)names[i]=k;
        IDs memo(g.nodes.size()*2,-1);
        std::function<int(int,bool)> visit=[&](int u,bool invert)->int{
            int& out=memo[2*u+invert];
            if(out>=0)return out;
            const auto& node=g.nodes[u];
            if(!node.k&&!names[u].empty())return out=atom(2*u+invert,b.value[u]);
            if(b.value[u]>=0){
                require(b.value[u]==0||b.value[u]==1,"non-Boolean clamp in Top-K");
                return out=int(b.value[u])^int(invert);
            }
            require(node.k!=0,"missing basic event probability");
            IDs children;
            for(int i=0;i<int(node.children.size());++i)
                children.push_back(visit(node.children[i],invert^(b.neg[node.edge+i]=='1')));
            const int n=int(children.size());
            bool direct=(node.k==1||node.k==n)&&n>1&&
                std::all_of(children.begin(),children.end(),[](int c){return c>=2;});
            out=threshold(std::move(children),invert?n+1-node.k:node.k);
            if(dag.rootPart[u]>=0&&out>=2&&nodes[out].literal<0){
                boundaries.insert(out);
                if(direct&&int(nodes[out].in.size())==n&&
                   std::all_of(node.children.begin(),node.children.end(),[&](int c){
                       return !g.nodes[c].k||dag.rootPart[c]>=0;
                   }))independent.insert(out);
            }
            return out;
        };
        int root=visit(g.root,false);
        for(auto [lit,id]:atoms)if(root>=2&&!(lit%2)&&atoms.count(lit+1)){
            ++stats.mixed;
        }
        return root;
    }
    // Regroup associative gates before SGS. For example,
    // (A+B)(A+C) = A + BC. Factoring a shared tail is especially useful
    // on redundant trains and does not require distributing products.
    int factor(bool all,IDs terms,int depth=0){
        IDs flat;
        for(int u:terms){
            const auto& n=nodes[u];
            if(u>=2&&n.literal<0&&n.all==all&&flat.size()+n.in.size()<=4096)
                flat.insert(flat.end(),n.in.begin(),n.in.end());
            else flat.push_back(u);
        }
        canonical(flat);
        if(flat.size()<2||depth>=12||flat.size()>512)return gate(all,std::move(flat));
        for(int pass=0;pass<32;++pass){
            map<int,int> count;
            int best=1,common=-1;
            for(int u:flat)if(nodes[u].all!=all)for(int c:nodes[u].in){
                int n=++count[c];
                if(n>best){best=n;common=c;}
            }
            if(common<0)break;
            IDs others,group;
            for(int u:flat){
                auto args=nodes[u].in;
                auto pos=std::lower_bound(args.begin(),args.end(),common);
                if(nodes[u].all==all||pos==args.end()||*pos!=common){others.push_back(u);continue;}
                args.erase(pos);
                group.push_back(gate(!all,std::move(args)));
            }
            int sub=factor(all,std::move(group),depth+1);
            others.push_back(gate(!all,{common,sub}));
            flat=std::move(others);
        }
        return gate(all,std::move(flat));
    }
    int simplify(int root){
        if(root<2||nodes[root].literal>=0)return root;
        auto ids=reachable(root);
        if(ids.size()>10000)return root;
        IDs rewrite(nodes.size());
        vector<char> required(nodes.size());
        required[root]=1;
        for(auto it=ids.rbegin();it!=ids.rend();++it)
            if(required[*it]&&nodes[*it].all)for(int v:nodes[*it].in)required[v]=1;
        for(int u:ids){
            rewrite[u]=u;
            if(nodes[u].literal>=0)continue;
            IDs args;
            for(int v:nodes[u].in)
                args.push_back(required[v]&&!(required[u]&&nodes[u].all)?1:rewrite[v]);
            rewrite[u]=factor(nodes[u].all,std::move(args));
        }
        return rewrite[root];
    }
    Weight product(const IDs& v)const{
        Weight w;
        for(int u:v)w=w*costs.at(u);
        return w;
    }
    int opposite(int u)const{
        auto it=atoms.find(nodes[u].literal^1);
        return it==atoms.end()?-1:it->second;
    }
};

struct LogicalTemplate {Formula f;int root,mixed;};
inline int prepareFormula(Formula& f,const Batch& batch,size_t j,Stats& s){
    s.mixed=0; // A discarded bound-pass formula may need rebuilding.
    const auto& job=batch.data.jobs.at(j);
    const auto& g=batch.data.graphs.at(job.group);
    const auto& b=job.binding;
    auto& names=batch.inputNames.at(j);
    auto dag=batch.data.structures.at(job.group);
    auto* cache=batch.data.cache;
    f.cache=cache;f.dag=dag;f.binding=&b;
    if(cache){
        // Full discriminator, not a hash. 0/1-probability inputs are still
        // variables. Only actual constant bindings are folded.
        f.key=b.neg;
        size_t offset=f.key.size();
        for(double x:b.value)f.key.push_back(x<0?'g':x==0?'0':x==1?'1':'?');
        for(auto& [id,name]:names)if(!name.empty())f.key.at(offset+id)='x';
        if(auto saved=cache->get<LogicalTemplate>(dag,f.key)){
            Timings::Scope phase(s.ms,s.ms.formula);
            f.restore(saved->f,cache,b);
            s.mixed=saved->mixed;s.structural=dag->parts.size();s.levelCount=dag->levels.size();
            ++s.logicHits;return saved->root;
        }
    }
    int root=f.build(g,b,names,s,*dag);
    if(cache&&f.bytes()<=(8u<<20)){
        auto saved=std::make_shared<LogicalTemplate>(LogicalTemplate{f.freeze(),root,s.mixed});
        cache->put(dag,f.key,saved,f.bytes());
    }
    return root;
}

#include "topk_signed.hpp"

// Probe small certificates directly on the unmodified signed NNF.
// With a fixed prefix, bit i evaluates the proof with atom i added.
// Singleton and pair tables remove supersets before scoring triples.
struct LowOrder {
    using Word=std::uint64_t;
    const Formula& f;
    Stats& stats;
    int k;
    Cuts heap;
    bool enough(const Weight& upper)const{
        return int(heap.size())==k&&!(heap.front().score<upper);
    }
    void record(IDs members){
        ++stats.probeHits;
        auto w=f.product(members);
        if(enough(w))return;
        if(int(heap.size())==k){
            std::pop_heap(heap.begin(),heap.end(),better);
            heap.pop_back();
        }
        heap.push_back({std::move(w),std::move(members)});
        std::push_heap(heap.begin(),heap.end(),better);
    }
    bool run(int root){
        Timings::Scope phase(stats.ms,stats.ms.probe);
        if(stats.mixed||f.atoms.size()>768||f.nodes.size()>12000)return false;
        IDs atoms,gates;
        size_t edges=0;
        for(int u:f.reachable(root)){
            const auto& node=f.nodes[u];
            if(node.literal>=0)atoms.push_back(u);
            else {gates.push_back(u);edges+=node.in.size();}
        }
        const int n=int(atoms.size()),words=(n+63)/64;
        if(!n)return false;
        // The product of the d largest distinct weights bounds every
        // unseen proof of order >= d, also for unequal and zero priors.
        auto sorted=atoms;
        std::sort(sorted.begin(),sorted.end(),[&](int a,int b){return f.costs.at(b)<f.costs.at(a);});
        std::array<Weight,5> cap;
        for(int i=1;i<=std::min(4,n);++i)cap[i]=cap[i-1]*f.costs.at(sorted[i-1]);
        vector<Word> lane(f.nodes.size()),single(words),pairs(size_t(n)*words);
        const auto bit=[](int x){return Word(1)<<(x%64);};
        const auto covered=[&](int i){return (single[i/64]&bit(i))!=0;};
        const auto pairAt=[&](int i,int w)->Word&{return pairs[size_t(i)*words+w];};
        // Each lane holds values of the selected literals, not truth
        // values of omitted variables. All tested prefixes are canonical.
        auto probe=[&](int order,int x,int y){
            ++stats.probeRows;
            const int first=1+std::max(x,y);
            for(int w=first/64;w<words;++w){
                Word mask=~single[w];
                if(w==first/64)mask&=~Word(0)<<(first%64);
                if(w==words-1&&n%64)mask&=bit(n)-1;
                if(y>=0)mask&=~(pairAt(x,w)|pairAt(y,w));
                if(!mask)continue;
                int end=std::min(n,64*(w+1));
                for(int i=w*64;i<end;++i)lane[atoms[i]]=bit(i);
                if(x>=0)lane[atoms[x]]=~Word(0);
                if(y>=0)lane[atoms[y]]=~Word(0);
                for(int u:gates){
                    const auto& node=f.nodes[u];
                    Word t=node.all?~Word(0):0;
                    if(node.all){for(int v:node.in)t&=lane[v];}
                    else {for(int v:node.in)t|=lane[v];}
                    lane[u]=t;
                }
                Word hits=lane[root]&mask;
                for(int i=w*64;i<end;++i)lane[atoms[i]]=0;
                if(x>=0)lane[atoms[x]]=0;
                if(y>=0)lane[atoms[y]]=0;
                if(!hits)continue;
                if(order==1)single[w]=hits;
                if(order==2)pairAt(x,w)=hits;
                for(int i=std::max(first,w*64);i<end;++i)if(hits&bit(i)){
                    if(order==1)record({atoms[i]});
                    else if(order==2)record({atoms[x],atoms[i]});
                    else record({atoms[x],atoms[y],atoms[i]});
                    if(enough(cap[order]))return true;
                }
            }
            return false;
        };
        stats.lowOrder=1;
        if(probe(1,-1,-1)||n==1||enough(cap[2]))return true;
        const size_t work=(edges+gates.size()+n)*words;
        if(work*n>6000000)return false;
        stats.lowOrder=2;
        for(int i=0;i<n-1;++i)if(!covered(i)&&probe(2,i,-1))return true;
        if(n==2||enough(cap[3]))return true;
        // Avoid a cubic scan on large targets, especially if no
        // one- or two-literal proof exists on a conjunction.
        if(work*size_t(n)*(n-1)/2>48000000 || (heap.empty()&&f.nodes[root].all))return false;
        stats.lowOrder=3;
        for(int i=0;i<n-2;++i)if(!covered(i))
            for(int j=i+1;j<n-1;++j)if(!covered(j)&&!(pairAt(i,j/64)&bit(j))&&probe(3,i,j))return true;
        return n==3||enough(cap[4]);
    }
};

// Specialized weighted partial MaxSAT. Hard clauses use positive-polarity
// Tseitin: assert root, (!g OR child) for AND, (!g OR c1 OR ...) for OR,
// and mutual exclusions for opposite signs. Soft units !literal cost
// -log(p); multiplying exact weights implements the same objective.
// Best-first branching shares one live frontier across all K solves.
struct MaxSat {
    const Formula& f;
    Stats& stats;
    struct State {
        IDs chosen,goals;
        Weight upper;
        bool operator<(const State& b)const{
            if(upper<b.upper)return true;
            if(b.upper<upper)return false;
            if(goals.empty()!=b.goals.empty())return !goals.empty();
            if(chosen.size()!=b.chosen.size())return chosen.size()<b.chosen.size();
            return chosen>b.chosen;
        }
    };
    using Key=std::pair<IDs,IDs>;
    struct KeyHash {
        size_t operator()(const Key& k)const{
            size_t h=k.first.size();
            for(auto ids:{&k.first,&k.second})
                for(int i:*ids)h=(h^size_t(i))*1099511628211ull;
            return h;
        }
    };
    std::priority_queue<State> open;
    std::unordered_set<Key,KeyHash> seen; // full equality check on collisions
    Cuts answer;
    vector<int> mark,processed,neg;
    vector<Weight> memo;
    vector<const Weight*> cost;
    vector<std::uint64_t> support;
    const Weight* floor;
    int tick=0;
    MaxSat(const Formula& f,Stats& s,const Weight* threshold=nullptr):f(f),stats(s),
        mark(f.nodes.size()),processed(mark.size()),neg(mark.size(),-1),memo(mark.size()),
        cost(mark.size()),support(mark.size()),floor(threshold){
        ++stats.satCalls;
        for(const auto& [u,w]:f.costs){cost[u]=&w;neg[u]=f.opposite(u);}
    }
    // Each bound has a witness: the set of unpaid inputs on which it
    // depends. An OR can use any valid alternative, so union its witnesses.
    // An AND must pay for every disjoint witness. A bit collision can only
    // prevent a multiplication, never count the same input twice.
    Weight pack(const IDs& goals,int worst,std::uint64_t& mask){
        if(worst<0){mask=0;return {};}
        mask=support[worst];
        Weight w=memo[worst];
        for(int v:goals)if(v!=worst&&memo[v].order&&!(mask&support[v])){
            w=w*memo[v];mask|=support[v];++stats.bounds;
        }
        return w;
    }
    const Weight& relax(int u){
        if(mark[u]==tick)return memo[u];
        mark[u]=tick;
        auto& w=memo[u];
        auto& mask=support[u];
        const auto& n=f.nodes[u];
        mask=0;
        if(n.literal>=0){
            w=*cost[u];
            mask=std::uint64_t(1)<<((n.literal/2)%64);
        }else if(n.all){
            int worst=-1;
            for(int v:n.in){
                const auto& a=relax(v);
                if(!a.valid)return w=Weight::bad();
                if(a.order&&(worst<0||a<memo[worst]))worst=v;
            }
            w=pack(n.in,worst,mask);
        }else{
            w=Weight::bad();
            for(int v:n.in){
                const auto& a=relax(v);
                if(!a.valid)continue;
                if(!a.order){mask=0;return w=Weight{};}
                mask|=support[v];
                if(w<a)w=a;
            }
        }
        return w;
    }
    bool blocked(const IDs& v)const{
        for(const auto& c:answer)if(v.size()>=c.lits.size()&&
            std::includes(v.begin(),v.end(),c.lits.begin(),c.lits.end()))return true;
        return false;
    }
    void enqueue(IDs chosen,IDs pending){
        if(++tick==INT32_MAX){
            std::fill(mark.begin(),mark.end(),0);
            std::fill(processed.begin(),processed.end(),0);
            tick=1;
        }
        IDs goals;
        while(!pending.empty()){
            int u=pending.back();pending.pop_back();
            if(processed[u]==tick)continue;
            processed[u]=tick;
            auto& node=f.nodes[u];
            if(node.literal>=0)chosen.push_back(u);
            else if(node.all)pending.insert(pending.end(),node.in.begin(),node.in.end());
            else goals.push_back(u);
        }
        canonical(chosen);
        if(blocked(chosen)){++stats.blockedStates;return;}
        Weight paid;
        for(int u:chosen){
            if(mark[u]==tick&&!memo[u].valid){++stats.conflicts;return;}
            mark[u]=tick;memo[u]=Weight{};support[u]=0;
            if(neg[u]>=0){mark[neg[u]]=tick;memo[neg[u]]=Weight::bad();}
            paid=paid*(*cost[u]);
        }
        if(floor&&paid<*floor){++stats.pruned;return;}
        int worst=-1;
        IDs unresolved;
        for(int u:goals){
            const auto& w=relax(u);
            if(!w.valid){++stats.conflicts;return;}
            if(!w.order)continue;
            if(worst<0||w<memo[worst])worst=u;
            unresolved.push_back(u);
        }
        std::uint64_t mask;
        Weight bound=paid*pack(unresolved,worst,mask);
        if(floor&&bound<*floor){++stats.pruned;return;}
        canonical(unresolved);
        if(!seen.emplace(chosen,unresolved).second){++stats.duplicates;return;}
        ++stats.visited;
        if(worst>=0)std::iter_swap(std::find(unresolved.begin(),unresolved.end(),worst),unresolved.end()-1);
        open.push({std::move(chosen),std::move(unresolved),std::move(bound)});
        stats.peak=std::max(stats.peak,open.size());
        require(seen.size()<=1500000,"Top-K MaxSAT frontier limit reached; no unverified ranking returned");
    }
    bool advance(int k,size_t budget){
        while(!open.empty()&&int(answer.size())<k){
            if(seen.size()>=budget)return false;
            auto x=open.top();open.pop();
            if(blocked(x.chosen)){++stats.blockedStates;continue;}
            if(x.goals.empty()){
                // The next hard clause OR(!x for x in chosen) also blocks
                // every nonminimal superset, including queued states.
                answer.push_back({x.upper,std::move(x.chosen)});++stats.blocked;
                continue;
            }
            ++stats.expanded;
            int gate=x.goals.back();x.goals.pop_back();
            for(int c:f.nodes[gate].in){
                x.goals.push_back(c);
                enqueue(x.chosen,x.goals);
                x.goals.pop_back();
            }
        }
        return true;
    }
    Cuts solve(int root,int k){
        if(!tick)enqueue({},{root});
        advance(k,1500001);
        return std::move(answer);
    }
};

// Disjoint modules. The heap holds just one cursor per row of the
// Cartesian product, never all |left|*|right| combinations.
inline Cuts combine(const Cuts& a,const Cuts& b,bool all,int k,Stats& stats,bool signedOrder=false){
    Timings::Scope phase(stats.ms,stats.ms.merge);
    ++stats.merges;
    Cuts out;
    if(!all){
        // A signed subproblem can reduce to true. Its empty implicant
        // subsumes every other input of an OR, irrespective of weights.
        if((!a.empty()&&a.front().lits.empty())||(!b.empty()&&b.front().lits.empty()))return {Cut{}};
        auto prefer=[&](const Cut& x,const Cut& y){
            if(!signedOrder)return better(x,y);
            if(x.score<y.score)return false;
            return y.score<x.score||x.lits>y.lits;
        };
        size_t i=0,j=0;
        while(int(out.size())<k&&(i<a.size()||j<b.size())){
            if(j==b.size()||(i<a.size()&&prefer(a[i],b[j])))out.push_back(a[i++]);
            else out.push_back(b[j++]);
        }
        return out;
    }
    if(a.empty()||b.empty())return {};
    struct Pair{size_t i,j;Weight score;};
    auto lower=[&](const Pair& x,const Pair& y){
        if(x.score<y.score)return true;
        if(y.score<x.score)return false;
        if(signedOrder){
            // Find the first difference of the two sorted unions without
            // materializing either candidate. Supports are disjoint.
            int l=INT_MAX,r=INT_MAX;
            auto inspect=[&](const IDs& v,const IDs& w){
                if(&v==&w)return;
                auto [i,j]=std::mismatch(v.begin(),v.end(),w.begin(),w.end());
                if(i!=v.end())l=std::min(l,*i);
                if(j!=w.end())r=std::min(r,*j);
            };
            inspect(a[x.i].lits,a[y.i].lits);
            inspect(b[x.j].lits,b[y.j].lits);
            if(l!=r)return l<r;
        }
        return std::tie(x.i,x.j)>std::tie(y.i,y.j);
    };
    std::priority_queue<Pair,vector<Pair>,decltype(lower)> heap(lower);
    auto push=[&](size_t i,size_t j){heap.push({i,j,a[i].score*b[j].score});};
    push(0,0);
    while(!heap.empty()&&int(out.size())<k){
        auto [i,j,w]=heap.top();heap.pop();
        ++stats.pairs;
        out.push_back(join(a[i],b[j]));
        if(j+1<b.size())push(i,j+1);
        if(!j&&i+1<a.size())push(i+1,0);
    }
    return out;
}

// Dense local graph from the reachable part of the hash-consed DAG.
struct Local {
    Graph g;
    Binding b;
    IDs ids;
    map<int,int> index;
    Local(const Formula& f,int root,bool conflicts){
        ids=f.reachable(root);
        for(int u:ids){
            index[u]=int(g.nodes.size());
            auto& n=f.nodes[u];
            IDs children;
            for(int c:n.in)children.push_back(index.at(c));
            append(n.literal>=0?0:n.all?int(n.in.size()):1,children);
        }
        g.root=index.at(root);
        if(conflicts){
            IDs must{g.root};
            for(int u:ids)if(f.nodes[u].literal>=0){
                int v=f.opposite(u);
                if(v>u&&index.count(v))must.push_back(append(2,{index.at(u),index.at(v)}));
            }
            if(must.size()>1){
                g.root=append(int(must.size()),must);
                for(size_t i=1;i<must.size();++i)b.neg[b.neg.size()-i]='1';
            }
        }
    }
    int append(int k,const IDs& cs){
        int id=int(g.nodes.size());
        g.nodes.push_back({k,int(b.neg.size()),cs});
        b.neg.append(cs.size(),'0');b.value.push_back(k?-1:.5);
        return id;
    }
};

// Max-product on the existing contraction schedule. A leaf has weights
// [1,p], not [1-p,p]. Store the winning elimination bit for both outputs
// of each child module. Reverse traversal never reconstructs dense factors.
struct Tensor {
    const Formula& f;
    Stats& stats;
    Local local;
    tn::Plan plan;
    struct Tape {vector<unsigned char> bits;};
    vector<std::array<Tape,2>> tapes;
    vector<std::array<Weight,2>> scores;
    vector<Weight> data;
    vector<double> truth,priors;
    map<int,int> part;
    Tensor(const Formula& formula,int root,Stats& stats,bool smallOnly=false):f(formula),stats(stats),local(f,root,true){
        if(smallOnly&&local.g.nodes.size()>1800)throw tn::PlanSkipped("nodes");
        require(local.g.nodes.size()<=6000,"Top-K TN planning size limit");
        tn::PlanBudget budget;
        string key;
        FrozenPlan saved;
        if(f.cache){
            key=(smallOnly?"probe/":"direct/")+shapeKey(local.g);
            saved=f.cache->get<tn::Plan>(f.dag,key);
        }
        if(saved){plan=*saved;++stats.tensorHits;}
        else{
            plan=tn::compile(local.g,true,nullptr,smallOnly?&budget:nullptr);
            if(f.cache&&plan.workspace&&plan.workspace<=1000000&&planBytes(plan)<=(8u<<20))
                f.cache->put(f.dag,key,std::make_shared<tn::Plan>(plan),planBytes(plan));
        }
        if(smallOnly&&(!plan.workspace||plan.workspace>1000000))throw tn::PlanSkipped("workspace");
        require(plan.workspace&&plan.workspace<=1000000&&plan.states<=12000000,
                "Top-K TN tape budget exceeded; choose auto or maxsat");
    }
    void initialize(){
        ++stats.tnCalls;
        stats.width=std::max(stats.width,plan.width);
        data.resize(plan.workspace);truth.resize(plan.workspace);priors.assign(local.g.nodes.size(),.5);
        scores.resize(local.g.nodes.size());tapes.resize(plan.parts.size());
        for(int j=0;j<int(plan.parts.size());++j)part.emplace(plan.parts[j].root,j);
    }
    static unsigned offset(const tn::Operand& op,unsigned x){
        unsigned y=0;
        for(int i=0;i<int(op.positions.size());++i)y|=((x>>op.positions[i])&1u)<<i;
        return y;
    }
    void contract(int j,int target){
        auto& m=plan.parts[j];
        auto& trace=tapes[j][target].bits;
        trace.clear();
        tn::seed(m,local.b,priors,truth.data());
        for(int i=0;i<int(m.seeds.size());++i){
            auto& s=m.seeds[i];
            auto start=m.offsets[i];
            if(s.op==tn::Op::Prior){
                for(int bit:{0,1})data[start+bit]=scores[s.source][bit];
            }else if(s.op==tn::Op::Evidence){
                for(int bit:{0,1})data[start+bit]=bit==target?Weight{}:Weight::bad();
            }else{
                int n=s.op==tn::Op::Copy?4:8;
                for(int t=0;t<n;++t)data[start+t]=truth[start+t]?Weight{}:Weight::bad();
            }
        }
        Weight total;
        size_t dest=m.seeds.size();
        for(const auto& step:m.steps){
            size_t pos=m.offsets[dest++];
            for(unsigned i=0;i<(1u<<step.width);++i){
                Weight best=Weight::bad();
                unsigned char winner=0;
                for(unsigned bit=0;bit<2;++bit){
                    Weight w;
                    for(const auto& op:step.operands){
                        const auto& x=data[op.src+offset(op,2*i+bit)];
                        if(!x.valid){w=Weight::bad();break;}
                        if(x.order)w=w*x;
                    }
                    if(best<w){best=std::move(w);winner=(unsigned char)bit;}
                }
                trace.push_back(winner);
                data[pos+i]=std::move(best);
            }
            if(!step.width)total=total*data[pos];
        }
        scores[m.root][target]=total;
    }
    void trace(int j,int target,IDs& out){
        const auto& m=plan.parts[j];
        const auto& bits=tapes[j][target].bits;
        size_t p=bits.size();
        vector<unsigned> state(m.seeds.size()+m.steps.size());
        for(size_t i=m.steps.size();i-->0;){
            const auto& step=m.steps[i];
            p-=size_t(1)<<step.width;
            unsigned y=state[m.seeds.size()+i];
            unsigned x=2*y+bits.at(p+y);
            for(auto& op:step.operands)state[op.factor]=offset(op,x);
        }
        for(size_t i=0;i<m.seeds.size();++i){
            const auto& s=m.seeds[i];
            if(s.op!=tn::Op::Prior)continue;
            if(part.count(s.source))trace(part.at(s.source),state[i],out);
            else if(state[i])out.push_back(local.ids.at(s.source));
        }
    }
    struct Region{
        IDs required,banned;
        Cut best;
        bool operator<(const Region& b)const{return better(b.best,best);}
    };
    std::priority_queue<Region> queue;
    void push(IDs required,IDs banned){
        ++stats.contractions;
        for(auto [u,i]:local.index)if(f.nodes[u].literal>=0)scores[i]={Weight{},f.costs.at(u)};
        for(int u:required)scores[local.index.at(u)][0]=Weight::bad();
        for(int u:banned)scores[local.index.at(u)][1]=Weight::bad();
        for(int j=0;j<int(plan.parts.size());++j){
            if(plan.parts[j].root!=local.g.root)contract(j,0);
            contract(j,1);
        }
        auto w=scores[local.g.root][1];
        if(!w.valid)return;
        Timings::Scope reverse(stats.ms,stats.ms.trace);
        ++stats.backtracks;
        IDs chosen;
        trace(part.at(local.g.root),1,chosen);
        canonical(chosen);
        auto actual=f.product(chosen);
        require(!(actual<w)&&!(w<actual),"inconsistent Max-Product traceback");
        queue.push({std::move(required),std::move(banned),{w,std::move(chosen)}});
        stats.peak=std::max(stats.peak,queue.size());
    }
    Cuts solve(int k){
        Timings::Scope phase(stats.ms,stats.ms.contracts);
        initialize();
        Cuts answer;
        push({},{});
        while(!queue.empty()){
            auto r=queue.top();queue.pop();
            const Cut* exclude=nullptr;
            for(const auto& c:answer)if(std::includes(r.best.lits.begin(),r.best.lits.end(),c.lits.begin(),c.lits.end())){
                exclude=&c;break;
            }
            if(!exclude){
                answer.push_back(r.best);++stats.blocked;
                if(int(answer.size())>=k)break;
                exclude=&answer.back();
            }
            // Disjoint Lawler regions: fix the prefix and forbid the next
            // member. This removes all supersets without increasing width.
            for(int u:exclude->lits){
                if(std::find(r.required.begin(),r.required.end(),u)!=r.required.end())continue;
                auto banned=r.banned;banned.push_back(u);
                push(r.required,std::move(banned));
                r.required.push_back(u);
            }
        }
        return answer;
    }
};

struct Engine {
    Formula& f;
    Stats& stats;
    int k;
    int original=-1,rewritten=-1;
    std::optional<Weight> floor;
    // Try both representations only where they implement the very same
    // goal. A child block may never borrow the whole tree's plan or floor.
    std::unique_ptr<Tensor> choose(int u,bool direct=false){
        std::unique_ptr<Tensor> best;
        size_t selected=0;
        auto attempt=[&](int id,bool raw){
            Timings::Scope phase(stats.ms,raw?stats.ms.originalPlan:stats.ms.rewrittenPlan);
            const auto start=TimerClock::now();
            Json record={{"graph",raw?"original":"rewritten"},{"node",id},{"selected",false}};
            try{
                auto candidate=std::make_unique<Tensor>(f,id,stats,!direct);
                const auto& p=candidate->plan;
                record["width"]=p.width;
                record["states"]=p.states;
                record["workspace"]=p.workspace;
                record["status"]="ready";
                if(!best||std::tie(p.states,p.width,p.workspace)<
                          std::tie(best->plan.states,best->plan.width,best->plan.workspace)){
                    selected=stats.plans.size();
                    best=std::move(candidate);
                }
            }catch(const tn::PlanSkipped& err){
                if(direct)throw;
                record["status"]=string("limit_")+err.what();
            }
            record["ms"]=elapsedMs(start);
            stats.plans.push_back(std::move(record));
        };
        if(u==rewritten){
            attempt(original,true);
            if(u!=original&&!direct)attempt(u,false);
        }else attempt(u,false);
        if(best)stats.plans[selected]["selected"]=true;
        return best;
    }
    Cuts coupled(int u,size_t size){
        Timings::Scope stage(stats.ms,stats.ms.selection);
        const bool whole=u==rewritten;
        const bool probe=size<=1800&&stats.plans.size()<32;
        // Strongly coupled, large conjunctions with no short proofs can
        // reach the queue budget before producing even a single answer.
        // Avoid paying for that queue when a narrow plan is available.
        // Small blocks instead get the cheap initial search even if they
        // have no pair cut (e.g. a four-way conjunction).
        const bool early=probe&&whole&&f.nodes[original].all&&k>=8&&
            stats.lowOrder>=2&&!stats.probeHits&&size>=256;
        if(early){
            auto tn=choose(u);
            if(tn)return tn->solve(k);
        }
        Timings::Scope searchTime(stats.ms,stats.ms.search);
        MaxSat search(f,stats,whole&&floor?&*floor:nullptr);
        if(!probe||early)return search.solve(u,k);
        search.enqueue({},{u});
        if(search.advance(k,4096))return std::move(search.answer);
        if(int(search.answer.size())<=(k-1)/2){
            auto tn=choose(u);
            if(tn){
                ++stats.discarded;
                return tn->solve(k);
            }
        }
        return search.solve(u,k);
    }
    int threads=1;
    size_t budget=0;
    bool eager=false;
    struct Task {
        int node,left=-1,right=-1,depth=0;
        bool all=false;
        size_t terms=1,capacity=1;
        bool merge()const{return left>=0;}
    };
    // Build and intern every Boolean expression before submitting any
    // worker. The resulting execution tree is immutable and each result
    // has exactly one consumer, including the pairwise merge nodes.
    struct Program {
        Formula& f;
        Stats& stats;
        size_t k;
        vector<Task> tasks;
        vector<IDs> levels;
        int add(Task t){
            int i=int(tasks.size());
            tasks.push_back(t);
            if(int(levels.size())<=t.depth)levels.resize(t.depth+1);
            levels[t.depth].push_back(i);
            return i;
        }
        int reduce(const IDs& children,int begin,int end,bool all){
            if(end==begin+1)return children[begin];
            int mid=begin+(end-begin)/2;
            int a=reduce(children,begin,mid,all);
            int b=reduce(children,mid,end,all);
            auto& x=tasks[a];auto& y=tasks[b];
            return add({-1,a,b,1+std::max(x.depth,y.depth),all,x.terms+y.terms,
                        std::min(k,all?x.capacity*y.capacity:x.capacity+y.capacity)});
        }
        int prepare(int u){
            ++stats.modules;
            if(u<2||f.nodes[u].literal>=0)return add({u});
            const auto children=f.nodes[u].in;
            const bool all=f.nodes[u].all;
            const int n=int(children.size());
            IDs link(n);
            std::iota(link.begin(),link.end(),0);
            auto find=[&](int x){
                while(x!=link[x]){link[x]=link[link[x]];x=link[x];}
                return x;
            };
            if(f.independent.count(u))++stats.directSplits;
            else{
                // A factored, clamped or cardinality-expanded gate may
                // differ from its source. Verify disjoint support, treating
                // both polarities as a single original input. A previously
                // visited shared gate unites the two components immediately.
                std::unordered_map<int,int> owner;
                IDs todo;
                for(int i=0;i<n;++i){
                    todo.push_back(children[i]);
                    while(!todo.empty()){
                        int v=todo.back();todo.pop_back();
                        const auto& node=f.nodes[v];
                        int key=node.literal<0?v:-1-node.literal/2;
                        auto [it,ok]=owner.emplace(key,i);
                        if(!ok){link[find(i)]=find(it->second);continue;}
                        todo.insert(todo.end(),node.in.rbegin(),node.in.rend());
                    }
                }
            }
            map<int,IDs> blocks;
            for(int i=0;i<n;++i)blocks[find(i)].push_back(children[i]);
            if(blocks.size()<=1)return add({u,-1,-1,0,false,f.reachable(u).size(),k});
            IDs inputs;
            for(auto& item:blocks)inputs.push_back(prepare(f.gate(all,std::move(item.second))));
            return reduce(inputs,0,int(inputs.size()),all);
        }
    };
    struct MergePlan {
        Formula logic;
        vector<Task> tasks;
        vector<IDs> levels;
        int target;
        size_t modules,splits;
    };
    struct CutState {
        vector<double> values;
        vector<Cuts> rows;
    };
    Cuts modular(int u,const Graph& graph,const string& method,bool signedAuto){
        Program p{f,stats,size_t(k)};
        int target;
        string key;
        std::shared_ptr<const MergePlan> saved;
        if(f.cache){
            key=f.key+method;
            putInt(key,k);putInt(key,u);
            saved=f.cache->get<MergePlan>(f.dag,key);
        }
        {
            Timings::Scope phase(stats.ms,stats.ms.partition);
            if(saved){
                f.restore(saved->logic,f.cache,*f.binding);
                p.tasks=saved->tasks;p.levels=saved->levels;target=saved->target;
                stats.modules=saved->modules;stats.directSplits=saved->splits;++stats.mergeHits;
            }else{
                target=p.prepare(u);
                // Finish interning gates before sharing the read-only formula.
                if(signedAuto)for(auto& t:p.tasks)if(!t.merge()&&t.node>=2&&f.nodes[t.node].literal<0)
                    t.node=f.simplify(t.node);
                if(f.cache){
                    size_t bytes=f.bytes()+storage(p.tasks)+storage(p.levels);
                    for(auto& level:p.levels)bytes+=storage(level);
                    if(bytes<=(8u<<20)){
                        auto v=std::make_shared<MergePlan>(MergePlan{f.freeze(),p.tasks,p.levels,target,
                            stats.modules,stats.directSplits});
                        f.cache->put(f.dag,key,v,bytes);
                    }
                }
            }
        }
        vector<Cuts> outputs(p.tasks.size());
        // SignedRank resolves ties by the first differing decision:
        // omit, then negative, then positive. Encode in one global order
        // during merging, so a different reduction tree cannot break ties.
        IDs variables,order;
        const bool signedOrder=signedAuto&&p.tasks.size()>1;
        if(signedOrder){
            SignedRank layout(f,stats);
            layout.arrange(graph);
            variables=std::move(layout.vars);order=std::move(layout.order);
            for(int v:f.reachable(u)){
                int x=f.nodes[v].literal;
                if(x>=0&&order[x/2]<0){order[x/2]=int(variables.size());variables.push_back(x/2);}
            }
        }
        auto memory=[&](int i)->size_t{
            const Task& t=p.tasks[i];
            size_t retained=t.capacity*(sizeof(Cut)+64+sizeof(int)*std::min(t.terms,f.atoms.size()));
            if(t.merge())return retained+sizeof(Weight)*t.capacity;
            if(t.node<2||f.nodes[t.node].literal>=0)return sizeof(Cut)+32;
            size_t estimate=retained+f.nodes.size()*16+t.terms*256;
            return estimate+(signedAuto?(size_t(8)<<20):(size_t(1)<<20));
        };
        auto work=[&](int i){
            const Task& t=p.tasks[i];
            return t.capacity*std::min(t.terms,size_t(4096));
        };
        // Bound the retained frontier as well as the worker scratch estimate.
        // If the breadth is too large use depth-first evaluation of the
        // SAME balanced expression, releasing both children after each join.
        size_t live=0,peak=0,effort=0;
        for(auto& level:p.levels){
            for(int i:level){
                auto& t=p.tasks[i];
                live+=t.capacity*(sizeof(Cut)+64+4*std::min(t.terms,f.atoms.size()));
                effort+=work(i);
            }
            peak=std::max(peak,live);
            for(int i:level)if(p.tasks[i].merge())for(int j:{p.tasks[i].left,p.tasks[i].right}){
                auto& child=p.tasks[j];
                live-=child.capacity*(sizeof(Cut)+64+4*std::min(child.terms,f.atoms.size()));
            }
        }
        // Never infer the support from the previous winners. A change to
        // a previously absent event can move a cut above the Kth boundary.
        std::shared_ptr<const CutState> prior;
        std::shared_ptr<CutState> next;
        vector<char> dirty(p.tasks.size(),1);
        if(f.cache){
            size_t predicted=storage(f.binding->value)+storage(outputs);
            for(const auto& t:p.tasks)predicted+=t.capacity*(sizeof(Cut)+128+8*std::min(t.terms,f.atoms.size()));
            if(predicted<=std::min<size_t>(budget/4,4u<<20)){
                prior=f.cache->get<CutState>(f.dag,key);
                if(prior&&prior->rows.size()==p.tasks.size()){
                    vector<char> changed(f.nodes.size());
                    for(size_t i=2;i<f.nodes.size();++i){
                        const auto& term=f.nodes[i];
                        if(term.literal>=0){
                            int v=term.literal/2;
                            changed[i]=prior->values.at(v)!=f.binding->value.at(v);
                        }else for(int child:term.in)changed[i]|=changed[child];
                    }
                    for(size_t i=0;i<p.tasks.size();++i){
                        const auto& t=p.tasks[i];
                        dirty[i]=t.merge()?(dirty[t.left]||dirty[t.right]):changed[t.node];
                        stats.cutHits+=!dirty[i];
                    }
                }
                if(dirty[target]){
                    next=std::make_shared<CutState>();
                    next->values=f.binding->value;
                    next->rows.resize(p.tasks.size());
                }
            }
        }
        auto compute=[&](int i,Stats& s,int inner){
            const Task& t=p.tasks[i];
            if(t.merge()){
                outputs[i]=combine(outputs[t.left],outputs[t.right],t.all,k,s,signedOrder);
                Cuts{}.swap(outputs[t.left]);Cuts{}.swap(outputs[t.right]);
                return;
            }
            int node=t.node;
            if(node<2){if(node)outputs[i].push_back(Cut{});return;}
            if(f.nodes[node].literal>=0){
                int x=f.nodes[node].literal;
                outputs[i]={{f.costs.at(node),{signedOrder?2*order[x/2]+x%2:node}}};
                return;
            }
            if(signedAuto){
                Timings::Scope phase(s.ms,s.ms.consensus);
                SignedRank rank(f,s);
                if(i==target)rank.arrange(graph);
                else{
                    IDs local;
                    for(int c:f.reachable(node)){
                        int x=f.nodes[c].literal;
                        if(x>=0)local.push_back(order[x/2]);
                    }
                    canonical(local);
                    for(int x:local){
                        rank.order[variables[x]]=int(rank.vars.size());
                        rank.vars.push_back(variables[x]);
                    }
                }
                ++s.bddParts;
                outputs[i]=rank.solve(node,k,inner,budget,eager);
                if(signedOrder)for(auto& cut:outputs[i]){
                    for(int& v:cut.lits){
                        int x=f.nodes[v].literal;
                        v=2*order[x/2]+x%2;
                    }
                    std::sort(cut.lits.begin(),cut.lits.end());
                }
            }else if(method=="maxsat"){
                Timings::Scope phase(s.ms,s.ms.search);
                outputs[i]=MaxSat(f,s).solve(node,k);
            }else{
                Engine local{f,s,k};
                local.original=original;local.rewritten=rewritten;
                if(i==target)local.floor=floor;
                outputs[i]=method=="tn"?local.choose(node,true)->solve(k):local.coupled(node,t.terms);
            }
        };
        auto run=[&](int i,Stats& s,int inner){
            if(!dirty[i]){
                outputs[i]=prior->rows[i];
                const auto& t=p.tasks[i];
                if(t.merge()){Cuts{}.swap(outputs[t.left]);Cuts{}.swap(outputs[t.right]);}
            }else compute(i,s,inner);
            if(next)next->rows[i]=outputs[i];
        };
        if(!dirty[target]){
            outputs[target]=prior->rows[target];
        }else if(threads<=1||peak>=budget||(!eager&&effort<1024)){
            // Use an explicit stack to avoid growing the native stack on
            // deeply nested module trees.
            IDs stack{target};
            while(!stack.empty()){
                int i=stack.back();stack.pop_back();
                if(i<0){run(~i,stats,1);continue;}
                const auto& t=p.tasks[i];
                if(!t.merge()){run(i,stats,threads);continue;}
                stack.push_back(~i);stack.push_back(t.right);stack.push_back(t.left);
            }
        }else{
            Timings::Scope parallel(stats.ms,stats.ms.parallel);
            auto schedule=packModules(p.levels,threads,budget-peak,memory,work);
            for(const auto& w:schedule.waves){
                int n=int(w.jobs.size());
                if(n==1){run(w.jobs[0].first,stats,threads);continue;}
                int merges=0,bdds=0;
                for(auto& entry:w.jobs){
                    auto& t=p.tasks[entry.first];
                    if(t.merge())++merges;
                    else if(signedAuto&&t.node>=2&&f.nodes[t.node].literal<0)++bdds;
                }
                stats.lanes=std::max(stats.lanes,n-merges);
                stats.mergeLanes=std::max(stats.mergeLanes,merges);
                stats.bddLanes=std::max(stats.bddLanes,bdds);
                stats.parallelTasks+=n;
                stats.parallelBytes=std::max(stats.parallelBytes,w.size+peak);
                vector<Stats> locals(n);
                tbb::parallel_for(0,n,[&](int j){run(w.jobs[j].first,locals[j],1);});
                for(auto& local:locals)stats.absorb(local);
            }
        }
        if(next){
            size_t bytes=storage(next->rows)+storage(next->values);
            for(const auto& rows:next->rows){
                bytes+=storage(rows);
                for(const auto& row:rows)bytes+=storage(row.lits)+row.score.m.backend().size()*8;
            }
            if(bytes<=(4u<<20))f.cache->put(f.dag,key,next,bytes);
        }
        if(signedOrder)for(auto& cut:outputs[target]){
            for(int& v:cut.lits)v=f.atoms.at(2*variables.at(v/2)+v%2);
            std::sort(cut.lits.begin(),cut.lits.end());
        }
        return std::move(outputs[target]);
    }
    Cuts solve(int root,const string& method,const Graph& graph,const Settings& settings,bool inArena){
        // A low-order certificate often finishes the entire request.
        // Do not start a parallel runtime for such a single-tree query.
        if(!stats.mixed&&method=="auto"&&root>=2&&f.nodes[root].literal<0){
            LowOrder probe{f,stats,k};
            if(probe.run(root)){
                stats.certified=true;
                std::sort(probe.heap.begin(),probe.heap.end(),better);
                return std::move(probe.heap);
            }
            if(int(probe.heap.size())==k)floor=probe.heap.front().score;
        }
        if(threads==1||inArena)return search(root,method,graph);
        if(settings.prepareParallel)settings.prepareParallel();
        tbb::task_arena arena(threads);
        return arena.execute([&]{return search(root,method,graph);});
    }
    Cuts search(int root,const string& method,const Graph& graph){
        Timings::Scope phase(stats.ms,stats.ms.selection);
        if(stats.mixed){
            if(method=="auto")return modular(root,graph,method,true);
            Timings::Scope phaseSigned(stats.ms,stats.ms.consensus);
            SignedRank rank(f,stats);
            rank.arrange(graph);
            int simplified=f.simplify(root);
            int id=rank.diagram(simplified,threads,budget,eager,false);
            stats.signedNodes=rank.nodes.size()-2;
            root=rank.proofs(f,id);
        }
        if(root<2)return root?Cuts{Cut{}}:Cuts{};
        if(f.nodes[root].literal>=0)return {{f.costs.at(root),{root}}};
        original=rewritten=root;
        if(method!="auto"&&f.independent.count(root)&&std::count_if(f.nodes[root].in.begin(),f.nodes[root].in.end(),
            [&](int v){return f.nodes[v].literal<0;})>=2)return modular(root,graph,method,false);
        if(method=="tn")return choose(root,true)->solve(k);
        if(method=="maxsat"){
            Timings::Scope searchTime(stats.ms,stats.ms.search);
            return MaxSat(f,stats).solve(root,k);
        }
        // Keep the unmodified NNF root for planning. simplify only interns
        // additional gates, never changes a node of the original graph.
        {Timings::Scope simplify(stats.ms,stats.ms.simplify);rewritten=f.simplify(root);}
        if(rewritten<2)return rewritten?Cuts{Cut{}}:Cuts{};
        return modular(rewritten,graph,method,false);
    }
};
// Bound outer and nested tasks together. An idle worker can pick up a
// sibling module or an ROBDD fragment of an unfinished group.
template<class F> int parallelFor(size_t count,const Settings& settings,F task){
    const int limit=settings.threads;
    require(count>0 && limit>0,"no Top-K tasks or invalid concurrency");
    const size_t threads=std::min(count,size_t(limit));
    if(threads==1){
        for(size_t i=0;i<count;++i)task(i);
        return 1;
    }
    std::atomic<size_t> next{0};
    vector<std::exception_ptr> errors(count);
    auto worker=[&]{
        for(;;){
            size_t i=next.fetch_add(1,std::memory_order_relaxed);
            if(i>=count)return;
            try{task(i);}
            catch(...){errors[i]=std::current_exception();}
        }
    };
    if(settings.prepareParallel)settings.prepareParallel();
    tbb::task_arena arena(limit);
    arena.execute([&]{tbb::parallel_for(size_t(0),threads,[&](size_t){worker();});});
    for(const auto& err:errors)if(err)std::rethrow_exception(err);
    return int(threads);
}

// An implicant is true for every completion. Choose a default value for
// each variable and complete all omitted variables with those defaults.
// Any proof for that completion can charge only literals that disagree
// with the defaults: each such literal MUST occur in the implicant. At an
// OR take the largest bound. At an AND multiply only bounds certified on
// disjoint event supports. Bit collisions can only prevent multiplication.
// This remains valid for consensus terms (xy OR !xz has the prime yz).
inline Weight groupBound(const Formula& f,int root,bool defaultTrue){
    if(root<2)return Weight::real(double(root));
    struct Bound {Weight w;std::bitset<512> support;};
    vector<Bound> nodes(f.nodes.size());
    for(int u=2;u<=root;++u){
        auto& term=f.nodes[u];
        auto& b=nodes[u];
        if(term.literal>=0){
            const int lit=term.literal;
            if(f.atoms.count(lit^1)&&bool(lit%2)!=defaultTrue)continue;
            b.w=f.costs.at(u);b.w.order=0;
            b.support.set(size_t(lit/2)%b.support.size());
        }else if(!term.all){
            b.w=Weight::bad();
            for(int v:term.in){
                if(b.w<nodes[v].w)b.w=nodes[v].w;
                b.support|=nodes[v].support;
            }
            if(!(b.w<Weight{}))b.support.reset();
        }else{
            IDs order=term.in;
            std::sort(order.begin(),order.end(),[&](int x,int y){return nodes[x].w<nodes[y].w;});
            for(int v:order)if((b.support&nodes[v].support).none()){
                b.support|=nodes[v].support;
                b.w=b.w*nodes[v].w;
            }
        }
    }
    return nodes[root].w;
}
// Conditional scores only. Initiator rates are read again for each call.
// Structure fixes the set of prime implicants. Any cut's increase is at
// most the product of increases in literal weights. Round each ratio UP
// to a power of two. A zero denominator forces a fresh proof bound.
struct GroupCertificate {
    vector<double> values;
    Weight best,kth;
    size_t count;
    bool adjust(const Formula& f,Weight& bound,bool& unchanged)const{
        unchanged=true;
        int shift=0;
        for(auto [lit,u]:f.atoms){
            const double was=values.at(lit/2),now=f.binding->value.at(lit/2);
            if(was==now)continue;
            unchanged=false;
            Weight a=Weight::real(probability(was),lit%2!=0),b=f.costs.at(u);
            b.order=0;
            if(b.zeros)continue;
            if(a.zeros)return false;
            if(!(a<b))continue;
            int extra=b.power()-a.power();
            a.exponent+=extra;
            if(a<b)++extra;
            if(!best.zeros&&best.power()+shift+extra>=0)return false;
            if(!best.zeros)shift+=extra;
        }
        bound=best;
        bound.exponent+=shift;
        return true;
    }
};
inline Json calculate(const Batch& batch,const Options& options){
    struct Group {
        Stats stats;Cuts cuts;
        std::unique_ptr<Formula> formula;
        Weight upper;
        int root=-1;
        Weight floor=Weight::real(0);
        bool certified=false;
        bool skipped=false;
    };
    const size_t n=batch.meta.size();
    vector<Group> groups(n);
    vector<size_t> order(n),paths(n);
    std::iota(order.begin(),order.end(),0);
    vector<Weight> rates(n);
    bool frequency=false;
    set<string> sources;
    for(auto j:order){
        const auto& info=batch.meta[j];
        require(batch.data.jobs.at(j).run,"unresolved Top-K input: "+info.at("issue").dump());
        bool freq=info.contains("initiating_frequency");
        frequency|=freq;
        require(n==1||(freq&&info.contains("initiator")),"Top-K requires a single target");
        if(info.contains("initiator"))
            require(sources.insert(info.at("initiator").get<string>()).second,"unmerged initiating source");
        require(!freq||info.at("initiating_frequency").is_number(),"missing initiating frequency");
        if(freq)rates[j]=Weight::real(info.at("initiating_frequency").get<double>());
        paths[j]=info.value("component_paths",size_t(0));
    }
    const auto start=TimerClock::now();
    const auto& settings=options.settings;
    const int outer=std::min(int(n),settings.threads);
    const bool prune=frequency&&n>1&&options.pruneGroups;
    const size_t bytes=settings.moduleBytes()/options.xmlConcurrency;
    auto prepare=[&](size_t j){
        auto& out=groups[j];
        out.formula=std::make_unique<Formula>();
        out.root=prepareFormula(*out.formula,batch,j,out.stats);
    };
    if(prune){
        parallelFor(n,settings,[&](size_t j){
            prepare(j);
            auto& out=groups[j];
            const auto boundStart=TimerClock::now();
            auto& f=*out.formula;
            bool unchanged=false;
            Weight prior;
            if(f.cache)if(auto saved=f.cache->get<GroupCertificate>(f.dag,f.key)){
                out.certified=saved->adjust(f,prior,unchanged);
                // At least K valid cuts in this group meet this threshold.
                // Use max over such groups, never reinsert into the heap.
                if(out.certified&&unchanged&&saved->count>=size_t(options.topK))
                    out.floor=rates[j]*saved->kth;
            }
            auto upper=out.certified&&unchanged?prior:groupBound(f,out.root,false);
            if(!out.certified||!unchanged){
                if(out.stats.mixed)upper=std::min(upper,groupBound(f,out.root,true));
                if(out.certified)upper=std::min(upper,prior);
            }
            out.upper=rates[j]*upper;
            out.stats.upperMs=elapsedMs(boundStart);
            if(out.formula->bytes()>bytes/4/n)out.formula.reset();
        });
    }
    if(n>1)std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){
        if(prune){
            if(groups[a].upper<groups[b].upper)return false;
            if(groups[b].upper<groups[a].upper)return true;
        }
        return paths[a]>paths[b];
    });
    // The live threshold uses completed exact cuts only. It can only rise.
    // Drop ordering metadata for the strict numeric comparison. Never
    // prune an equality, a zero threshold or a not-yet-full heap.
    Weight floor=Weight::real(0);
    if(prune)for(auto& group:groups)floor=std::max(floor,group.floor);
    std::mutex thresholdLock;
    vector<Weight> best;
    auto worse=[](const Weight& a,const Weight& b){return b<a;};
    int threads=parallelFor(n,settings,[&](size_t task){
        const size_t j=order[task];
        auto& out=groups[j];
        if(prune){
            std::lock_guard<std::mutex> guard(thresholdLock);
            if((!floor.zeros&&out.upper<floor)||
               (best.size()==size_t(options.topK)&&!best.front().zeros&&out.upper<best.front())){
                out.skipped=true;
                out.formula.reset();
                return;
            }
        }
        if(!out.formula)prepare(j);
        auto& f=*out.formula;
        const auto& job=batch.data.jobs.at(j);
        const auto& graph=batch.data.graphs.at(job.group);
        const auto& dag=*batch.data.structures.at(job.group);
        Engine engine{f,out.stats,options.topK};
        engine.eager=settings.parallelMinStates==0;
        engine.budget=bytes/outer;
        if(settings.threads>1&&(engine.eager||graph.nodes.size()>=64||dag.breadth>=4))
            engine.threads=settings.threads;
        const auto certificateKey=prune&&f.cache?f.key:string{};
        out.cuts=engine.solve(out.root,options.topMethod,graph,settings,outer>1||options.xmlConcurrency>1);
        if(prune&&batch.data.cache&&!out.cuts.empty()&&storage(job.binding.value)<=(1u<<20)){
            auto cert=std::make_shared<GroupCertificate>();
            cert->values=job.binding.value;
            cert->best=cert->kth=out.cuts.front().score;
            cert->best.order=cert->kth.order=0;
            cert->count=out.cuts.size();
            for(const auto& cut:out.cuts){
                auto w=cut.score;w.order=0;
                cert->best=std::max(cert->best,w);cert->kth=std::min(cert->kth,w);
            }
            batch.data.cache->put(batch.data.structures.at(job.group),certificateKey,cert,
                storage(cert->values)+(cert->best.m.backend().size()+cert->kth.m.backend().size())*sizeof(std::uint64_t));
        }
        for(auto& c:out.cuts)for(int& u:c.lits)u=f.nodes.at(u).literal;
        out.formula.reset();
        if(prune){
            std::lock_guard<std::mutex> guard(thresholdLock);
            for(auto& cut:out.cuts){
                Weight w=rates[j]*cut.score;
                w.order=0;
                if(best.size()==size_t(options.topK)){
                    if(!(best.front()<w))continue;
                    std::pop_heap(best.begin(),best.end(),worse);
                    best.pop_back();
                }
                best.push_back(std::move(w));
                std::push_heap(best.begin(),best.end(),worse);
            }
        }
    });
    double solveMs=elapsedMs(start);
    int inner=1;
    for(const auto& group:groups){
        const auto& s=group.stats;
        inner=std::max({inner,s.lanes,s.bddLanes,s.mergeLanes});
    }
    if(options.profile&&(threads>1||inner>1))options.profile->parallelExecution=true;

    // The heap root is the worst retained candidate. Break exact ties by
    // original group and local position, matching the former stable sort.
    struct Row {Weight rank;size_t job,index;};
    auto preferred=[](const Row& a,const Row& b){
        if(b.rank<a.rank)return true;
        if(a.rank<b.rank)return false;
        return std::tie(a.job,a.index)<std::tie(b.job,b.index);
    };
    auto rankStart=TimerClock::now();
    vector<Row> ranked;
    size_t candidates=0;
    for(size_t j=0;j<n;++j){
        const auto& cuts=groups[j].cuts;
        candidates+=cuts.size();
        for(size_t i=0;i<cuts.size();++i){
            Row row{rates[j]*cuts[i].score,j,i};
            if(ranked.size()==size_t(options.topK)){
                if(!preferred(row,ranked.front()))continue;
                std::pop_heap(ranked.begin(),ranked.end(),preferred);
                ranked.pop_back();
            }
            ranked.push_back(std::move(row));
            std::push_heap(ranked.begin(),ranked.end(),preferred);
        }
    }
    std::sort_heap(ranked.begin(),ranked.end(),preferred);
    Json rows=Json::array();
    for(const auto& r:ranked){
        const auto& info=batch.meta[r.job];
        const auto& names=batch.inputNames.at(r.job); // sorted by graph node ID
        const auto& c=groups[r.job].cuts[r.index];
        Json members=Json::array();
        for(int lit:c.lits){
            auto key=std::lower_bound(names.begin(),names.end(),lit/2,
                [](const auto& entry,int id){return entry.first<id;});
            require(key!=names.end()&&key->first==lit/2,"missing Top-K input name");
            members.push_back({{"event",key->second},{"negated",bool(lit%2)}});
        }
        const auto& w=r.rank;
        Json row={{"members",std::move(members)},{"order",c.lits.size()},{"probability",c.score.number()},
                  {"score",w.number()},{"log10_score",w.zeros?Json(nullptr):Json(w.log10value())}};
        if(frequency){
            row["initiating_frequency"]=info.at("initiating_frequency");
            row["frequency"]=row.at("score");
            if(info.contains("initiator"))row["initiator"]=info.at("initiator");
        }
        rows.push_back(std::move(row));
    }
    double rankMs=elapsedMs(rankStart);
    Json audit=Json::array(),work=Timings{}.json();
    size_t pruned=0;
    double boundMs=0;
    for(size_t j=0;j<n;++j){
        const auto& info=batch.meta[j];
        auto a=groups[j].stats.json();
        if(prune){
            a["frequency_upper_bound"]=groups[j].upper.number();
            a["bound_cache_hit"]=groups[j].certified;
            a["certified_frequency_floor"]=groups[j].floor.number();
            a["bound_log10"]=groups[j].upper.zeros?Json(nullptr):Json(groups[j].upper.log10value());
            pruned+=groups[j].skipped;
            boundMs+=groups[j].stats.upperMs;
        }
        a["group_pruned"]=groups[j].skipped;
        for(const auto& item:a.at("timings_ms").items())
            work.at(item.key()).get_ref<double&>()+=item.value().get<double>();
        a["key"]=info.at("key");a["returned"]=groups[j].cuts.size();
        if(info.contains("initiator"))a["initiator"]=info.at("initiator");
        audit.push_back(std::move(a));
    }
    Json result={{"k",options.topK},{"method",options.topMethod},{"quantity",frequency?"frequency":"probability"},
                 {"ccf",options.ccfMode},{"threads",threads},{"module_lanes",inner},
                 {"thread_limit",settings.threads},{"jobs",n},{"candidates",candidates},
                 {"group_pruning",prune},{"pruned_groups",pruned},{"solved_groups",n-pruned},
                 {"materialized",rows.size()},{"rows",std::move(rows)},{"stats",std::move(audit)}};
    // Do not count overlapping worker time twice in the wall-clock breakdown.
    if(threads>1){
        result["summed_work_ms"]=std::move(work);
        result["timings_ms"]={{"parallel_solve",solveMs}};
    }else result["timings_ms"]=std::move(work);
    if(prune&&threads==1)result["timings_ms"]["group_bound"]=boundMs;
    result["timings_ms"]["ranking"]=rankMs;
    return result;
}
} // namespace app::topk
