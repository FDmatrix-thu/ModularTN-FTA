#pragma once
#include "frontend.hpp"
#include "distribution.hpp"
#include <future>

namespace app::uq {
using U64=std::uint64_t;
inline U64 mix(U64 x) {
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
inline U64 stream(const string& id,int seed) {
    U64 h=14695981039346656037ULL;
    for(unsigned char c:id)h=(h^c)*1099511628211ULL;
    return mix(h^seed);
}
// Cycle-walk a balanced Feistel permutation on the smallest enclosing
// power of four. Each column visits each stratum once without an N*d matrix.
inline unsigned stratum(unsigned i,unsigned n,U64 key) {
    unsigned bits=1;
    while((1u<<(2*bits))<n)++bits;
    unsigned mask=(1u<<bits)-1;
    do {
        unsigned l=i>>bits,r=i&mask;
        for(unsigned j=0;j<8;++j) {
            unsigned t=l^(unsigned(mix(key^(U64(j)<<32)^r))&mask);
            l=r;r=t;
        }
        i=(l<<bits)|r;
    } while(i>=n);
    return i;
}
inline int integer(const Json& j,const string& key,int def,int low,int high) {
    if(!j.contains(key))return def;
    const auto& x=j.at(key);
    require(x.is_number_integer() && x>=low && x<=high,"invalid "+key);
    return x.get<int>();
}
struct Design {
    int count,batch,seed,reps,block,hostMB;
    bool lhs,save,linear,sobol;
    explicit Design(const Json& c) {
        require(c.is_object() && c.contains("variables") && c.at("variables").is_array() &&
                !c.at("variables").empty(),"supply uncertainty variables");
        count=integer(c,"count",10000,2,10000000);
        batch=integer(c,"batch_size",1024,1,65536);
        hostMB=integer(c,"host_mb",256,1,16384);
        seed=integer(c,"seed",42,0,2147483647);
        auto method=c.value("sampling","lhs");
        require(method=="mc" || method=="lhs","sampling must be mc or lhs");
        lhs=method=="lhs";
        reps=integer(c,"replicates",1,1,count/2);
        require(count%reps==0 && (lhs || reps==1),"equal LHS replicates must divide count; MC uses one run");
        block=count/reps;
        save=c.value("save_samples",false);
        linear=c.value("linear",false);
        sobol=c.value("sobol",false);
        require(!sobol || !lhs,"Sobol estimators require MC");
    }
    double unit(U64 key,int i,bool second=false) const {
        U64 k=mix(key^U64(i/block)^(second?0xbe5466cf34e90c6cULL:0));
        unsigned row=i%block;
        double u=(double(mix(~k^row)>>12)+0.5)*0x1p-52;
        return lhs?std::min(std::nextafter(1.,0.),(stratum(row,block,k)+u)/block):u;
    }
};
struct Target {
    string name,model;
    double hours,scale;
    int node=-1;
    bool product=false,complement=false;
    double center=0,weight=1;
    double convert(double x)const{
        if(model=="mttf")require(x>0,"nonpositive MTTF");
        double p=model=="rate"?-std::expm1(-hours*x):model=="mttf"?-std::expm1(-hours/x):x;
        return probability(p*scale);
    }
};
struct Moments {
    double mean=0,m2=0;
    int n=0;
    void add(double x) {double d=x-mean; mean+=d/(++n); m2+=d*(x-mean);}
    double var()const{return n>1?std::max(0.,m2/(n-1)):0.;}
    double sd()const{return std::sqrt(var());}
};
struct Variable {
    string id,name,family;
    U64 key;
    uqmath::Distribution law;
    vector<Target> targets;
    Moments effect;
    double sensitivity=0;
};
inline void setLaw(Variable& v,const Json& item,double limit) {
    const auto& p=item.at("params");
    auto arg=[&](const string& key)->double {
        require(p.contains(key) && p.at(key).is_number(),"missing numeric "+v.id+"."+key);
        return p.at(key).get<double>();
    };
    auto& f=v.family;
    double x=0,y=0;
    if(f=="uniform"){x=arg("low");y=arg("high");}
    else if(f=="beta"){x=arg("alpha");y=arg("beta");}
    else if(f=="gamma"){x=arg("shape");y=arg("scale");}
    else if(f=="normal"){x=arg("mean");y=arg("sd");}
    else if(f=="lognormal"){x=arg("median");y=arg("ef");}
    else if(f=="fixed")x=arg("value");
    else throw runtime_error("unsupported distribution "+f);
    double lo=item.value("lower",0.),hi=item.value("upper",limit);
    require(lo>=0 && hi<=limit && lo<hi,"invalid support for "+v.id);
    try {v.law=uqmath::make(f,x,y,lo,hi);}
    catch(const std::exception& e){throw runtime_error(v.id+": "+e.what());}
}

inline vector<Variable> variables(const Json& c,const Design& design,const Batch& b) {
    set<string> ids,assigned,available;
    map<string,double> products;
    for(const auto& names:b.inputNames)for(auto& x:names)available.insert(x.second);
    vector<Variable> vars;
    for(const auto& item:c.at("variables")) {
        Variable v;
        v.id=item.at("id").get<string>();
        v.name=item.value("name",v.id);
        v.family=item.at("family").get<string>();
        require(!v.id.empty() && ids.insert(v.id).second,"duplicate or empty variable "+v.id);
        v.key=stream(v.id,design.seed);
        const auto& ts=item.at("targets");
        require(ts.is_array() && !ts.empty(),"missing targets for "+v.id);
        set<string> seen;
        for(auto& t:ts) {
            Target a{t.at("event").get<string>(),t.value("model","probability"),
                     t.value("missionTime",0.),t.value("scale",1.)};
            require(available.count(a.name),"unknown, fixed or joint input "+a.name);
            require(seen.insert(a.name).second,"duplicate target "+a.name);
            a.product=t.value("product",false);
            if(a.product){
                require(a.model=="probability","product requires a probability");
                a.complement=t.value("complement",false);
                a.center=probability(t.at("point").get<double>());
                if(!products.count(a.name)){
                    require(assigned.insert(a.name).second,"duplicate target "+a.name);
                    products[a.name]=a.scale;
                }
                require(products.at(a.name)==a.scale,"conflicting product scales");
            }else require(assigned.insert(a.name).second,"duplicate target "+a.name);
            require(v.targets.empty()||v.targets.front().product==a.product,"mixed product and direct targets");
            require((a.model=="probability" || ((a.model=="rate" || a.model=="mttf") && a.hours>0)) &&
                    a.scale>=0 && a.scale<=1,"invalid target for "+v.id);
            require(v.targets.empty() || a.model==v.targets.front().model,"incompatible shared units "+v.id);
            v.targets.push_back(a);
        }
        setLaw(v,item,v.targets.front().model=="probability"?1.:std::numeric_limits<double>::infinity());
        vars.push_back(std::move(v));
    }
    map<string,vector<Target*>> terms;
    for(auto& v:vars)for(auto& t:v.targets)if(t.product)terms[t.name].push_back(&t);
    for(auto& entry:terms)for(auto t:entry.second){
        t->weight=t->complement?-t->scale:t->scale;
        for(auto u:entry.second)if(u!=t)t->weight*=u->complement?1-u->center:u->center;
    }
    return vars;
}

inline Json summary(const vector<double>& values,const Design& d) {
    Json history=Json::array(),cdf=Json::array();
    Moments all,rep,means;
    for(int i=0;i<d.count;++i) {
        all.add(values[i]);rep.add(values[i]);
        if((i+1)%d.block==0){means.add(rep.mean);rep={};}
        if((i+1)%std::max(1,d.count/100)==0 || i+1==d.count)
            history.push_back({i+1,all.mean,all.sd()});
    }
    vector<double> a=values;
    std::sort(a.begin(),a.end());
    auto quantile=[&](double f){
        double z=f*(d.count-1);
        int j=int(z);
        return a[j]+(z-j)*(a[std::min(j+1,d.count-1)]-a[j]);
    };
    double lo=a.front(),hi=a.back();
    int bins=lo==hi?1:std::min(48,int(std::ceil(std::sqrt(double(d.count)))));
    vector<int> hist(bins);
    for(auto x:a)++hist[bins==1?0:std::min(bins-1,int((x-lo)/(hi-lo)*bins))];
    for(int i=0;i<=200;++i)cdf.push_back({quantile(i/200.),i/200.});
    Json ci=nullptr;
    const Moments& independent=d.lhs?means:all;
    if(independent.n>1) {
        double e=uqmath::critical95(independent.n-1)*independent.sd()/std::sqrt(double(independent.n));
        ci={all.mean-e,all.mean+e};
    }
    Json result={{"count",d.count},{"sampling",d.lhs?"lhs":"mc"},{"seed",d.seed},{"replicates",d.reps},
        {"mean",all.mean},{"variance",all.var()},{"sd",all.sd()},{"cv",all.mean>0?Json(all.sd()/all.mean):Json(nullptr)},
        {"mean_ci95",ci},{"min",lo},{"max",hi},{"p2_5",quantile(.025)},{"p5",quantile(.05)},
        {"p50",quantile(.5)},{"p95",quantile(.95)},{"p97_5",quantile(.975)},
        {"history",std::move(history)},{"cdf",std::move(cdf)},{"histogram",hist}};
    if(d.save)result["samples"]=values;
    return result;
}

// Integrate two conditionally independent copies of the logic under the
// same probability draw. Pair tensors couple the copies at uncertain leaves.
template<class Evaluate>
inline Json moments(const Graph& source,const Plan& plan,const Binding& base,
                    const vector<Variable>& vars,Evaluate run,Json& diagnostics) {
    Graph g=source;
    Binding mean=base,twin=base;
    int n=int(g.nodes.size()),edges=int(base.neg.size());
    for(auto node:source.nodes) {
        if(node.k)node.edge+=edges;
        for(auto& c:node.children)c+=n;
        g.nodes.push_back(std::move(node));
    }
    for(auto v:source.chainNodes)g.chainNodes.push_back(v+n);
    g.root=2*n;
    g.nodes.push_back(Node{2,2*edges,{source.root,source.root+n}});
    twin.neg+=base.neg+"00";
    twin.value.insert(twin.value.end(),base.value.begin(),base.value.end());
    twin.value.push_back(-1);
    // Fixed CCF laws are replicated independently, conditional on the
    // uncertain probabilities. Never identify a bit across replicas.
    require(base.joint.size()==source.joint.size(),"inconsistent joint priors");
    for(size_t i=0;i<source.joint.size();++i){
        auto scope=source.joint[i];
        for(auto& v:scope)v+=n;
        g.joint.push_back(std::move(scope));
        twin.joint.push_back(base.joint[i]);
    }
    for(auto& v:vars) {
        const auto& t=v.targets.front();
        require(v.targets.size()==1 && t.model=="probability" && !t.product,
                "shared parameters, reliability transforms or CCF products");
        auto m=v.law.moments();
        double a=m.first*t.scale,b=m.second*t.scale*t.scale;
        require(a>=0 && a<=1 && b>=a*a-1e-13 && b<=a+1e-13,"unstable input moments");
        b=std::clamp(b,a*a,a);
        mean.value[t.node]=a;
        g.joint.push_back({t.node,t.node+n});
        twin.value[t.node]=twin.value[t.node+n]=-1;
        twin.joint.push_back(std::make_shared<const vector<double>>(
            vector<double>{(1-a)*(1-a)+(b-a*a),a-b,a-b,b}));
    }
    double mu=run(plan,mean,"mean_backend");
    diagnostics["first_moment"]=mu;
    // The replica adds joint priors. Its topology must be rediscovered.
    auto p=compile(g,true);
    require(p.workspace>0,"replica width or states limit");
    double second=run(p,twin,"second_backend"),var=second-mu*mu;
    require(var>=-1e-11*second,"unstable second moment");
    var=std::max(0.,var);
    return {{"mean",mu},{"second",second},{"variance",var},{"sd",std::sqrt(var)},
            {"width",p.width},{"states",p.states},{"workspace_bytes",8*p.workspace}};
}

inline Outcome propagate(Batch& b,const Options& opt) {
    const auto& s=opt.settings;
    auto cfg=readJson(opt.uncertainty,opt.profile);
    Design d(cfg);
    auto all=variables(cfg,d,b);
    Outcome out;
    if(s.threads>1 && s.prepareParallel)s.prepareParallel();
    std::unique_ptr<tbb::task_arena> arena;
    if(s.threads>1)arena=std::make_unique<tbb::task_arena>(s.threads);
    auto inArena=[&](auto fn){if(arena)arena->execute(fn);else fn();};
    auto start=TimerClock::now();
    vector<FrozenPlan> plans;
    for(auto& graph:b.data.graphs) {
        const auto& dag=b.data.structures.at(plans.size());
        int workers=s.planningThreads(graph,dag);
        if(opt.profile&&workers>1)opt.profile->parallelPlanning=true;
        bool hit=false;
        inArena([&]{plans.push_back(obtainPlan(graph,true,dag,workers,b.data.cache,hit));});
        const Plan& p=*plans.back();
        require(p.workspace>0,"numerical workload exceeds TN prototype limits");
        out.stats.push_back({p.parts.size(),p.width,p.maxNetwork,p.states});
        out.stats.back().cacheHit=hit;
    }
    out.compileMs=elapsedMs(start)+b.data.discoveryMs;
    std::unique_ptr<Gpu> gpu;
    auto ensureGpu=[&]{
        if(!gpu){
            gpu=std::make_unique<Gpu>();
            gpu->init();
            out.deviceName=gpu->device;
        }
    };
    start=TimerClock::now();
    vector<double> frequencies;
    size_t target=0;
    for(size_t j=0;j<b.data.jobs.size();++j) {
        const auto& job=b.data.jobs[j];
        require(job.run,"missing nominal inputs for uncertainty");
        const Plan& p=*plans.at(job.group);
        const auto& base=job.binding;
        std::unordered_map<string,int> nodes;
        for(auto& x:b.inputNames[j])nodes[x.second]=x.first;
        vector<Variable> vars;
        for(const Variable& var:all) {
            Variable v=var;
            v.targets.clear();
            for(auto t:var.targets)if(nodes.count(t.name)){t.node=nodes.at(t.name);v.targets.push_back(t);}
            if(!v.targets.empty())vars.push_back(std::move(v));
        }
        double nominal;
        GradientResult gradient;
        const int moduleThreads=s.splitModules(p)?s.threads:1;
        const size_t moduleBudget=std::min(s.moduleBytes(),size_t(d.hostMB)<<20);
        auto& stat=out.stats.at(job.group);
        auto previous=b.data.cache?b.data.cache->get<ModuleState>(p.structure):nullptr;
        auto delta=changes(p,base,previous,d.linear);
        stat.reused+=delta.reused;
        auto snapshot=b.reuse?std::make_shared<ModuleState>():nullptr;
        inArena([&]{
            if(d.linear){
                auto options=s.gradient;
                options.memoryMB=std::min(options.memoryMB,d.hostMB);
                auto recipes=obtainRecipes(p,options,b.data.cache,stat.recipeHit);
                gradient=grad::run(p,base,*recipes,moduleThreads,nominal,moduleBudget,
                                   size_t(options.memoryMB)<<17,&delta,snapshot.get());
                stat.moduleLanes=gradient.lanes;stat.moduleBytes=gradient.workspace;
            }else{
                auto sched=numericWaves(p,moduleThreads,moduleBudget);
                nominal=execute(p,base,false,&sched,&delta,snapshot.get());
                stat.moduleLanes=sched.lanes;stat.moduleBytes=sched.peak*8;
            }
        });
        publish(b.data.cache,p,snapshot);
        // A target can occur in several laws. Mark all potential changes
        // once per design, before sampling, including product targets.
        Delta samples;
        if(snapshot){
            Binding varying=base;
            for(const auto& v:vars)for(const auto& t:v.targets)varying.value[t.node]=-2;
            samples=changes(p,varying,snapshot,false);
        }
        out.result.push_back(nominal);
        map<int,double> products;
        for(auto& v:vars)for(auto& t:v.targets)if(t.product) {
            products[t.node]=t.scale;
            if(d.linear)v.sensitivity+=t.weight*gradient.input[t.node].slope;
        }
        size_t budget=size_t(s.workspaceMB)<<20,host=size_t(d.hostMB)<<20;
        size_t row=sizeof(Binding)+8*base.value.size()+base.neg.size()+sizeof(std::shared_ptr<void>)*base.joint.size()+64;
        int batch=int(std::min<size_t>({size_t(d.count),size_t(d.batch),std::max<size_t>(1,host/(3*row))}));
        std::unique_ptr<Program> code;
        auto fallback=[&](const std::exception& e) {
            if(s.mode=="gpu")throw;
            out.reason=e.what();
            code.reset();gpu.reset();
        };
        const bool allConstant=samples.reused==p.parts.size();
        const bool useDevice=s.mode=="gpu" || (s.mode=="hybrid" && (p.width>=s.minWidth ||
                        d.count>=(s.minBatch?s.minBatch:1024)));
        if(useDevice && !allConstant) {
            auto init=TimerClock::now();
            try {
                code=std::make_unique<Program>(p,&samples);
                auto limit=code->tileLimit(budget,base.neg.size());
                require(limit>0,"GPU sample exceeds configured workspace");
                batch=int(std::min<size_t>({size_t(batch),4096,size_t(limit)}));
                ensureGpu();
            } catch(const std::exception& e){fallback(e);}
            out.initMs+=elapsedMs(init);
        }
        int lanes=int(std::min<size_t>({size_t(batch),size_t(s.threads),
            std::max<size_t>(1,host/(2*8*(p.workspace+p.nodes)))}));
        auto sampleWaves=numericWaves(p,std::max(1,moduleThreads/lanes),
                                      std::min(moduleBudget/lanes,host/(2*lanes)));
        if(opt.profile&&(stat.moduleLanes>1||lanes>1))opt.profile->parallelExecution=true;
        auto parallel=[&](int n,auto fn) {
            int active=std::min(lanes,n);
            if(active==1&&sampleWaves.lanes==1){for(int i=0;i<n;++i)fn(i);return;}
            inArena([&]{tbb::parallel_for(0,active,[&](int lane){
                for(int i=lane;i<n;i+=active)fn(i);
            });});
        };
        const auto gpuBefore=out.gpuJobs;
        const auto activeModules=p.parts.size()-samples.reused;
        const auto deviceWords=code?code->words:0;
        bool resident=false;
        size_t hits=0;
        // column = -1 for A, -2 for B, otherwise A with one B column.
        auto evaluate=[&](int column) {
            if(allConstant)return vector<double>(d.count,nominal);
            vector<double> values(d.count);
            auto fill=[&](vector<Binding>& rows,int offset) {
                int n=std::min(batch,d.count-offset);
                rows.resize(n,base);
                parallel(n,[&](int i) {
                    for(auto& [node,scale]:products)rows[i].value[node]=scale;
                    for(int k=0;k<int(vars.size());++k) {
                        auto& v=vars[k];
                        double x=v.law.quantile(d.unit(v.key,offset+i,column==-2 || k==column));
                        if(!std::isfinite(x))throw runtime_error("nonfinite draw for "+v.id);
                        for(auto& t:v.targets) {
                            if(t.product)rows[i].value[t.node]*=t.complement?1-x:x;
                            else rows[i].value[t.node]=t.convert(x);
                        }
                    }
                });
            };
            vector<Binding> rows,next;
            fill(rows,0);
            for(int offset=0;offset<d.count;offset+=batch) {
                int n=int(rows.size());
                std::future<void> pending;
                if(code && lanes>1 && offset+n<d.count)
                    pending=std::async(std::launch::async,fill,std::ref(next),offset+n);
                if(code) {
                    vector<const Binding*> jobs;
                    for(auto& binding:rows)jobs.push_back(&binding);
                    vector<double> results(n);
                    try {
                        size_t launches=gpu->launches;
                        gpu->run(*code,p.nodes,jobs,results,false,false,budget,resident);
                        std::copy(results.begin(),results.end(),values.begin()+offset);
                        out.gpuJobs+=n;out.launches+=gpu->launches-launches;++out.tiles;
                        if(resident)++hits;
                        resident=true;
                    } catch(const std::exception& e) { fallback(e); }
                }
                // Finish the producer before entering CPU fallback in the same arena.
                if(pending.valid())pending.get();
                if(!code)parallel(n,[&](int i){values[offset+i]=execute(p,rows[i],false,&sampleWaves,&samples);});
                if(d.linear && column==-1)for(auto& binding:rows)for(auto& v:vars) {
                    if(v.targets.front().product)continue;
                    double effect=0;
                    for(auto& t:v.targets)effect+=gradient.input[t.node].slope*
                        (binding.value[t.node]-base.value[t.node]);
                    v.effect.add(effect);
                }
                if(offset+n<d.count) {
                    if(next.empty())fill(rows,offset+n);
                    else {rows.swap(next);if(!code)next.clear();}
                }
            }
            return values;
        };
        auto a=evaluate(-1);
        // Shared streams across sources retain correlations. Aggregate by
        // sample before computing any frequency quantiles or intervals.
        auto& meta=b.meta[j];
        if(meta.contains("target_summary")){
            frequencies.assign(d.count,0.);
            target=j;
        }
        if(meta.contains("initiating_frequency")){
            double rate=meta.at("initiating_frequency").get<double>();
            if(frequencies.empty())frequencies.assign(d.count,0.);
            for(int i=0;i<d.count;++i) {
                frequencies[i]+=rate*a[i];
                if(!std::isfinite(frequencies[i]))throw runtime_error("invalid sample frequency");
            }
            bool consequence=b.meta[target].contains("target_summary");
            if(!consequence || j+1==b.meta.size() || b.meta[j+1].contains("target_summary")){
                auto& dest=consequence?b.meta[target]["target_summary"]:meta;
                dest["frequency_uncertainty"]=summary(frequencies,d);
                frequencies.clear();
            }
        }
        auto result=summary(a,d);
        auto& detail=result["variables"]=Json::array();
        double variance=0,mean=nominal;
        for(auto& v:vars) {
            Json row={{"name",v.name},{"id",v.id},{"family",v.family},{"targets",v.targets.size()},
                      {"retained",v.law.retained}};
            if(d.linear) {
                if(v.targets.front().product)for(int i=0;i<d.count;++i)
                    v.effect.add(v.sensitivity*(v.law.quantile(d.unit(v.key,i))-v.targets.front().center));
                mean+=v.effect.mean;variance+=v.effect.var();
                row["linear_variance"]=v.effect.var();
            }
            detail.push_back(std::move(row));
        }
        if(d.linear) {
            result["linear"]={{"mean",mean},{"variance",variance},{"sd",std::sqrt(variance)}};
            for(auto& row:detail)row["share"]=variance>0?Json(row["linear_variance"].get<double>()/variance):Json(nullptr);
        }
        if(d.sobol) {
            auto other=evaluate(-2);
            Moments pooled;
            for(int i=0;i<d.count;++i){pooled.add(a[i]);pooled.add(other[i]);}
            for(int k=0;k<int(vars.size());++k) {
                auto ab=evaluate(k);
                double first=0,total=0;
                for(int i=0;i<d.count;++i) {
                    first+=(other[i]-ab[i])*(other[i]-ab[i]);
                    total+=(a[i]-ab[i])*(a[i]-ab[i]);
                }
                double den=2.*d.count*pooled.var();
                detail[k]["S1"]=den?Json(1-first/den):Json(nullptr);
                detail[k]["ST"]=den?Json(total/den):Json(nullptr);
            }
        }
        result["batch_size"]=batch;result["cpu_lanes"]=lanes;
        result["module_lanes"]=stat.moduleLanes;
        result["sample_module_lanes"]=code?0:sampleWaves.lanes;
        result["constant_modules"]=samples.reused;
        size_t onDevice=out.gpuJobs-gpuBefore;
        result["gpu_samples"]=onDevice;
        result["gpu_active_modules"]=onDevice?activeModules:0;
        result["gpu_skipped_module_evaluations"]=onDevice*samples.reused;
        result["gpu_arena_bytes_per_sample"]=onDevice?8ull*deviceWords:0;
        result["program_reuses"]=hits;
        result["evaluations"]=size_t(d.count)*(d.sobol?2+vars.size():1);
        // Moment programs overwrite the resident bytecode, signs and tables.
        // Submit only after the last Sobol column has finished.
        if(cfg.value("moments",false)){
            Json detail=Json::object();
            const size_t before=out.gpuMomentJobs;
            bool deviceFailed=false;
            auto runMoment=[&](const Plan& x,const Binding& row,const char* field) {
                if(useDevice || (s.mode=="hybrid" && x.width>=s.minWidth)){
                    try {
                        Program prog(x);
                        require(prog.tileLimit(budget,row.neg.size())>0,"GPU moment exceeds configured workspace");
                        if(!gpu){
                            auto init=TimerClock::now();
                            ensureGpu();
                            out.initMs+=elapsedMs(init);
                        }
                        vector<double> value(1);
                        size_t launches=gpu->launches;
                        gpu->run(prog,x.nodes,{&row},value,false,false,budget);
                        out.launches+=gpu->launches-launches;
                        ++out.tiles;
                        ++out.gpuMomentJobs;
                        detail[field]="gpu";
                        return value.front();
                    } catch(const std::exception& e) {
                        deviceFailed=true;
                        fallback(e);
                        detail["gpu_fallback"]=e.what();
                    }
                }
                require(x.workspace<=host/8,"moment host workspace limit");
                auto waves=numericWaves(x,s.splitModules(x)?s.threads:1,moduleBudget);
                detail[field]="cpu";
                return execute(x,row,false,&waves);
            };
            try {
                inArena([&]{result["moments"]=moments(b.data.graphs.at(job.group),p,base,vars,runMoment,detail);});
            } catch(const std::exception& e){
                if(deviceFailed && s.mode=="gpu")throw;
                result["moments_unavailable"]=e.what();
            }
            detail["gpu_jobs"]=out.gpuMomentJobs-before;
            result["moment_execution"]=std::move(detail);
        }
        b.meta[j]["uncertainty"]=std::move(result);
    }
    out.times.push_back(elapsedMs(start)-out.initMs);
    if(opt.profile) {
        opt.profile->work.sgs+=b.data.discoveryMs;
        opt.profile->planning=out.compileMs;opt.profile->gpuInit=out.initMs;
        opt.profile->numeric=out.times.back();
    }
    return out;
}
} // namespace app::uq
