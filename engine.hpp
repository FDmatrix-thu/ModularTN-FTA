#pragma once
#include "plan.hpp"
#include "reuse.hpp"
#include <memory>
#include <cstdio>
#include <cstring>
#include <tbb/task_group.h>
#include "gpu.hpp"
#include <tbb/task_arena.h>
#include <tbb/parallel_for.h>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace tn {
using std::string;
struct Settings {
    string mode="cpu";
    int threads=1, rounds=1, minWidth=20, minBatch=0, workspaceMB=256;
    int parallelMinStates=1<<20;
    int moduleMB=256;
    size_t moduleBytes()const{
        size_t cap=size_t(moduleMB)<<20;
        MEMORYSTATUSEX mem{};
        mem.dwLength=sizeof(mem);
        if(GlobalMemoryStatusEx(&mem))
            cap=std::min(cap,size_t(std::min(mem.ullAvailPhys,mem.ullAvailPageFile)/2));
        return cap;
    }
    int planningThreads(const Graph& g,const Modules& dag,int active=1)const{
        if(threads<=active||!dag||dag->parts.size()<2||
           (g.nodes.size()<512&&parallelMinStates!=0))return 1;
        size_t biggest=1;
        for(auto& part:dag->parts)biggest=std::max(biggest,part.ids.size());
        size_t bytes=(size_t(1)<<20)+biggest*1024;
        return int(std::max<size_t>(1,std::min<size_t>(threads/active,moduleBytes()/active/bytes)));
    }
    bool splitModules(const Plan& p)const{
        return threads>1 && p.structure->breadth>1 &&
            p.states>=std::uint64_t(std::min(8192,parallelMinStates));
    }
    GradientOptions gradient;
    void (*prepareParallel)()=nullptr;
    void check() const {
        if (mode!="cpu" && mode!="gpu" && mode!="hybrid") throw runtime_error("invalid backend");
        if (workspaceMB<1 || workspaceMB>256) throw runtime_error("invalid GPU workspace limit");
        if (minWidth<0 || minWidth>23 || minBatch<0) throw runtime_error("invalid GPU thresholds");
        if (parallelMinStates<0) throw runtime_error("invalid parallel threshold");
        if (moduleMB<1 || moduleMB>1048576) throw runtime_error("invalid module workspace budget");
        if (threads<1 || threads>1024 || rounds<1 || rounds>10000) throw runtime_error("invalid run settings");
    }
};
struct Stats {
    size_t modules;
    int width,maxNetwork;
    std::uint64_t states;
    int moduleLanes=1;
    size_t moduleBytes=0,reused=0;
    bool cacheHit=false,recipeHit=false;
};
struct Outcome {
    double compileMs=0, initMs=0;
    vector<Stats> stats;
    vector<GradientResult> gradients;
    vector<double> times, result;
    size_t gpuJobs=0, gpuMomentJobs=0, launches=0, tiles=0, resident=0;
    string deviceName,reason;
};
struct Job { int group; bool run; Binding binding; };
inline void validate(const Graph& g) {
    vector<int> seen(g.nodes.size());
    std::function<void(int)> dfs=[&](int v) {
        if (seen[v]==1) throw runtime_error("cycle in input graph");
        if (seen[v]) return;
        seen[v]=1;
        for (int x:g.nodes[v].children) dfs(x);
        seen[v]=2;
    };
    dfs(g.root);
    if (std::find(seen.begin(),seen.end(),0)!=seen.end()) throw runtime_error("unreachable node");
}
template<class F> double timed(int count,int threads,F fn) {
    auto start=std::chrono::steady_clock::now();
    if (threads==1 || count<=1) for(int i=0;i<count;++i)fn(i);
    else tbb::parallel_for(0,count,fn);
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}

struct Workload {
    vector<Graph> graphs;
    vector<Job> jobs;
    vector<int> edges;
    vector<Modules> structures;
    double discoveryMs=0;
    size_t moduleHits=0;
    ReuseCache* cache=nullptr;
};

inline Outcome solve(const Workload& batch,const Settings& settings,Profile* profile=nullptr) {
    settings.check();
    const auto& mode=settings.mode;
    const int threads=settings.threads,rounds=settings.rounds,minWidth=settings.minWidth,
              minBatch=settings.minBatch,workspaceMB=settings.workspaceMB;
    const auto& graphs=batch.graphs;
    const auto& jobs=batch.jobs;
    const auto& edges=batch.edges;
    int groups=int(graphs.size()),count=int(jobs.size());
    if (!groups || !count || groups>100000 || count>1000000) throw runtime_error("invalid batch size");
    Outcome out;
    // A private arena limits this request without changing another user's
    // concurrency in the host process. Tiny jobs never enter oneTBB.
    std::unique_ptr<tbb::task_arena> arena;
    auto prepare=[&] {
        if (arena) return;
        Watch timer(profile!=nullptr);
        if (settings.prepareParallel) settings.prepareParallel();
        if (profile) profile->loader+=timer.split();
        arena=std::make_unique<tbb::task_arena>(threads);
        arena->initialize();
        if (profile) profile->arena+=timer.ms();
    };
    vector<FrozenPlan> plans(groups);
    out.stats.resize(groups);
    const bool incremental=batch.cache&&rounds==1;
    vector<PlanTimes> work(profile?groups:0);
    vector<char> numeric(groups);
    for (const auto& job:jobs) if (job.run) numeric[job.group]=1;
    vector<int> planners(groups,1);
    const int active=std::min(threads,groups);
    if(!batch.structures.empty())for(int i=0;i<groups;++i)
        planners[i]=settings.planningThreads(graphs[i],batch.structures.at(i),active);
    auto compileOne=[&](int i) {
        auto& stat=out.stats[i];
        plans[i]=obtainPlan(graphs[i],numeric[i]!=0,batch.structures.empty()?Modules{}:batch.structures.at(i),
                            planners[i],batch.cache,stat.cacheHit,profile?&work[i]:nullptr);
        const auto& p=*plans[i];
        stat.modules=p.parts.size();stat.width=p.width;stat.maxNetwork=p.maxNetwork;stat.states=p.states;
    };
    // Only node counts are known until planning has produced state counts.
    size_t nodes=0;
    for(const auto& g:graphs) nodes+=g.nodes.size();
    const bool parallelPlan=(threads>1 && groups>1 &&
        (nodes>=1024 || settings.parallelMinStates==0))||*std::max_element(planners.begin(),planners.end())>1;
    if(parallelPlan) prepare();
    auto startPlan=TimerClock::now();
    if(parallelPlan) arena->execute([&]{tbb::parallel_for(0,groups,compileOne);});
    else for(int i=0;i<groups;++i) compileOne(i);
    out.compileMs=elapsedMs(startPlan)+batch.discoveryMs;
    if(profile) {
        profile->parallelPlanning=parallelPlan;
        profile->planning=out.compileMs;
        profile->work.sgs+=batch.discoveryMs;
        for(const auto& w:work) {
            profile->work.sgs+=w.sgs;
            profile->work.network+=w.network;
            profile->work.order+=w.order;
            profile->work.schedule+=w.schedule;
            profile->work.layout+=w.layout;
        }
    }
    out.times.reserve(rounds);
    vector<double> result(count,-1);
    if(settings.gradient.enabled) {
        // Serialize jobs so concurrent solves within this batch cannot
        // each spend the whole budget. Parallelism lives inside a job.
        out.gradients.resize(count);
        vector<std::shared_ptr<const Recipes>> recipes(groups);
        for(int round=0;round<rounds;++round) {
            const auto begin=TimerClock::now();
            for(int i=0;i<count;++i)if(jobs[i].run) {
                const auto& job=jobs[i];
                const auto& plan=*plans[job.group];
                auto& recipe=recipes[job.group];
                auto& metric=out.stats[job.group];
                if(!recipe)recipe=obtainRecipes(plan,settings.gradient,batch.cache,metric.recipeHit);
                auto previous=incremental?batch.cache->get<ModuleState>(plan.structure):nullptr;
                auto delta=changes(plan,job.binding,previous,true);
                metric.reused+=delta.reused;
                auto snapshot=incremental&&delta.reused!=plan.parts.size()?std::make_shared<ModuleState>():nullptr;
                bool parallel=settings.splitModules(plan)||(threads>1 && plan.states*rounds>=std::uint64_t(settings.parallelMinStates));
                auto run=[&] {
                    out.gradients[i]=grad::run(plan,job.binding,*recipe,
                                               parallel?threads:1,result[i],parallel?settings.moduleBytes():0,
                                               size_t(settings.gradient.memoryMB)<<17,previous?&delta:nullptr,snapshot.get());
                    publish(batch.cache,plan,snapshot);
                };
                if(parallel) {
                    prepare();
                    if(profile)profile->parallelExecution=true;
                    arena->execute(run);
                } else run();
                auto& stat=out.stats[job.group];
                stat.moduleLanes=out.gradients[i].lanes;
                stat.moduleBytes=out.gradients[i].workspace;
            }
            out.times.push_back(elapsedMs(begin));
            if(profile) profile->numeric+=out.times.back();
        }
        out.result=std::move(result);
        return out;
    }
    vector<vector<int>> byPlan(groups);
    for(int i=0;i<count;++i) if(jobs[i].run) byPlan[jobs[i].group].push_back(i);
    vector<std::shared_ptr<const ModuleState>> previous(groups);
    vector<size_t> reused(incremental?count:0);
    if(incremental)for(int i=0;i<groups;++i)
        previous[i]=batch.cache->get<ModuleState>(plans[i]->structure);
    vector<int> cpu,device;
    vector<std::unique_ptr<Program>> programs(groups);
    for (int i=0;i<groups;++i) {
        auto& ids=byPlan[i];
        if (ids.empty()) continue;
        if (mode=="gpu" || (mode=="hybrid" && (plans[i]->width>=minWidth || (minBatch && int(ids.size())>=minBatch))))
            device.push_back(i);
        else cpu.insert(cpu.end(),ids.begin(),ids.end());
    }
    std::unique_ptr<Gpu> gpu;
    double initMs=0;
    std::string reason,deviceName;
    auto fallback=[&](const std::exception& e) {
        if (mode=="gpu") throw;
        reason=e.what();
        std::replace(reason.begin(),reason.end(),'\n',' ');
        std::replace(reason.begin(),reason.end(),'\r',' ');
        for (int g:device) cpu.insert(cpu.end(),byPlan[g].begin(),byPlan[g].end());
        device.clear();
        gpu.reset();
    };
    if (!device.empty()) {
        initMs=timed(1,1,[&](int) {
            try {
                for (int g:device) {
                    programs[g]=std::make_unique<Program>(*plans[g]);
                    if (!programs[g]->tileLimit(size_t(workspaceMB)<<20,edges[g]))
                        throw runtime_error("GPU sample exceeds configured workspace");
                }
                gpu=std::make_unique<Gpu>();
                gpu->init();
                deviceName=gpu->device;
            } catch(const std::exception& e) { fallback(e); }
        });
    }
    if(profile) profile->gpuInit=initMs;
    vector<ModuleWaves> schedules(groups);
    const int outer=std::max(1,std::min(threads,int(cpu.size())));
    if(threads>outer)for(int i:cpu){
        int g=jobs[i].group;
        if(!settings.splitModules(*plans[g])||!schedules[g].waves.empty())continue;
        auto& sched=schedules[g];
        sched=numericWaves(*plans[g],threads/outer,settings.moduleBytes()/outer);
        out.stats[g].moduleLanes=sched.lanes;
        out.stats[g].moduleBytes=sched.peak*8;
    }
    const auto needsParallel=[&] {
        if (threads<=1 || cpu.empty()) return false;
        if (gpu || parallelPlan) return true;
        for(int i:cpu)if(schedules[jobs[i].group].lanes>1)return true;
        if (cpu.size()==1 && plans[jobs[cpu.front()].group]->width<12) return false;
        // Compare work across all passes, avoiding multiplication overflow.
        std::uint64_t needed=(std::uint64_t(settings.parallelMinStates)+rounds-1)/rounds;
        for(int i:cpu) {
            auto states=plans[jobs[i].group]->states;
            if(states>=needed) return true;
            needed-=states;
        }
        return false;
    };
    auto runCpu=[&](int pos) {
        int i=cpu[pos];
        const Job& j=jobs[i];
        const Plan& plan=*plans[j.group];
        auto cached=previous[j.group];
        auto delta=changes(plan,j.binding,cached,false);
        if(delta.reused)reused[i]=delta.reused;
        auto snapshot=incremental&&byPlan[j.group].front()==i&&delta.reused!=plan.parts.size()
            ?std::make_shared<ModuleState>():nullptr;
        result[i]=execute(plan,j.binding,arena!=nullptr,&schedules[j.group],cached?&delta:nullptr,snapshot.get());
        publish(batch.cache,plan,snapshot);
    };
    auto cpuRange=[&](int first) {
        int end=int(cpu.size());
        if (arena && end-first>1) tbb::parallel_for(first,end,runCpu);
        else for(int i=first;i<end;++i) runCpu(i);
    };
    auto runGroup=[&](int r) {
        std::exception_ptr failure;
        auto deviceWork=[&] {
            try {
                for (int g:device) {
                    const auto& ids=byPlan[g];
                    vector<const Binding*> bindings;
                    bindings.reserve(ids.size());
                    for (int i:ids) bindings.push_back(&jobs[i].binding);
                    vector<double> values(ids.size());
                    gpu->run(*programs[g],plans[g]->nodes,bindings,values,device.size()==1 && rounds>1,r>0,size_t(workspaceMB)<<20);
                    for (size_t i=0;i<ids.size();++i) result[ids[i]]=values[i];
                }
            } catch(...) { failure=std::current_exception(); }
        };
        if (gpu && !cpu.empty() && threads>1) {
            tbb::task_group tasks;
            tasks.run(deviceWork);
            tasks.run_and_wait([&]{cpuRange(0);});
        } else {
            if(gpu) deviceWork();
            cpuRange(0);
        }
        if (failure) {
            int begin=int(cpu.size());
            try {std::rethrow_exception(failure);}
            catch (const std::exception& e) {fallback(e);}
            if(threads>1 && begin==0 && needsParallel()) {
                prepare();
                if(profile) profile->parallelExecution=true;
                arena->execute([&]{cpuRange(begin);});
            } else cpuRange(begin);
        }
    };
    for (int r=0;r<rounds;++r) {
        bool parallel=needsParallel();
        if(parallel) {
            prepare();
            if(profile) profile->parallelExecution=true;
        }
        auto start=TimerClock::now();
        if(parallel) arena->execute([&]{runGroup(r);});
        else runGroup(r);
        out.times.push_back(elapsedMs(start));
        if(profile) profile->numeric+=out.times.back();
    }
    if(incremental)for(int i:cpu)out.stats[jobs[i].group].reused+=reused[i];
    out.result=std::move(result);
    for (int i:device) out.gpuJobs+=byPlan[i].size();
    if (gpu) {
        out.launches=gpu->launches;
        out.tiles=gpu->tiles;
        out.resident=gpu->residentPasses;
    }
    out.initMs=initMs;
    out.deviceName=deviceName;
    out.reason=reason;
    Watch cleanup(profile!=nullptr);
    gpu.reset();
    programs.clear();
    plans.clear();
    arena.reset();
    if(profile) profile->release+=cleanup.ms();
    return out;
}
} // namespace tn
