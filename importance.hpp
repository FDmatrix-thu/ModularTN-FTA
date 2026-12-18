#pragma once
#include "plan.hpp"
#include <limits>

namespace tn {
struct GradientOptions {
    bool enabled=false;
    std::string mode="auto";
    int memoryMB=512;
};
struct GradientResult {
    vector<Influence> input;
    size_t workspace=0, fullPeak=0, blocks=0, checkpointed=0, replayed=0;
    int lanes=1,shards=1;
    double forward=0, backward=0, recompute=0, propagate=0;
};
namespace grad {
struct Segment { size_t begin,end; };
struct Recipe {
    vector<Segment> blocks;
    vector<size_t> offset;
    vector<char> active;
    size_t core=0,full=0;
};
inline size_t length(const Step& step) {return size_t(1)<<step.width;}
inline size_t span(const Operand& in) {return size_t(1)<<in.positions.size();}

// One tape per live module. Reverse liveness is the mirror of forward
// liveness, so the normal allocation offsets are safe for adjoints.
// In checkpoint mode the immutable module inputs are the restart point.
// The rolling primal slots hold the factors live on entry to a segment.
inline Recipe recipe(const Module& m,size_t budget,const std::string& mode) {
    Recipe r;
    const size_t n=m.seeds.size(),k=m.steps.size();
    r.active.reserve(n+k);
    for(auto& s:m.seeds) r.active.push_back(s.op==Op::Prior);
    size_t total=0;
    for(auto& step:m.steps) {
        total+=length(step);
        bool depends=false;
        for(auto& op:step.operands) depends |= r.active[op.factor]!=0;
        r.active.push_back(depends);
    }
    r.full=m.words+m.seedWords+total;
    const bool split=mode=="checkpoint" || (mode=="auto" && r.full>budget);
    size_t base=split?m.words:m.seedWords;
    auto exceeds=[&](size_t need) {
        if(need>budget)throw runtime_error("gradient workspace limit at module "+std::to_string(m.root)+
            ": need "+std::to_string(need*8)+" bytes, budget "+std::to_string(budget*8)+
            " bytes; use --gradient-mode auto or increase --gradient-memory-mb");
    };
    exceeds(m.words+base);
    if(!split) exceeds(r.full);
    // Even when the user forces segmentation, never reserve more than
    // the unsegmented tape. Auto uses the entire remaining budget.
    const size_t spare=r.full-m.words-base;
    const size_t cap=split?std::min(budget-m.words-base,mode=="auto"?spare:spare/2):total;
    // At the end of an earlier segment only its input factors are needed:
    // the output adjoint is already available from its consumer.
    r.offset.resize(k);
    size_t peak=0;
    for(size_t end=k;end;) {
        size_t start=end,used=0;
        while(start) {
            size_t len=(start==end && end!=k)?0:length(m.steps[start-1]);
            if(len>cap-used && !(start==end && m.steps[start-1].width==0)) break;
            if(len>cap-used)len=0; // scalar result can stay in a register
            r.offset[--start]=base+used;
            used+=len;
        }
        if(start==end)throw runtime_error("invalid gradient segment");
        peak=std::max(peak,used);
        r.blocks.push_back({start,end});
        end=start;
    }
    r.core=m.words+base+peak;
    return r;
}
struct LocalStats {
    double forward=0, backward=0, recompute=0;
    size_t replayed=0;
    int shards=1;
};
struct Arg {
    const unsigned* lut;
    const double* x;
    double* dx;
    size_t width;
    const vector<int>* positions;
    unsigned index(unsigned a,unsigned len) const {
        unsigned j=lut[a&255];
        if(len>=256)j|=lut[256+((a>>8)&255)];
        if(len>=65536)j|=lut[512+(a>>16)];
        return j;
    }
};
struct Scratch {
    vector<double> prefix;
    vector<unsigned> ix;
};
inline void parallelRows(unsigned len,bool parallel,const std::function<void(unsigned,unsigned)>& loop) {
    if(parallel && len>=4096)
        tbb::parallel_for(tbb::blocked_range<unsigned>(0,len,1024),[&](auto& r){loop(r.begin(),r.end());});
    else loop(0,len);
}
inline double forwardStep(const vector<Arg>& args,unsigned len,double* dst,bool parallel) {
    double scalar=0;
    parallelRows(len,parallel,[&](unsigned begin,unsigned end) {
        for(unsigned i=begin;i<end;++i) {
            double sum=0;
            for(unsigned a=i*2;a<i*2+2;++a) {
                double prod=1;
                for(const auto& op:args) {
                    prod*=op.x[op.index(a,len)];
                    if(!prod)break;
                }
                sum+=prod;
            }
            if(dst)dst[i]=sum;
            else scalar=sum;
        }
    });
    return dst?dst[0]:scalar;
}

// Each factor has one consumer. For large rows, partition on bits that
// occur in the target index. Each shard owns disjoint gradient entries,
// in the same summation order as serial execution. No private tensor copies.
inline int backwardStep(const vector<Arg>& buf,unsigned len,const double* dy,
                        size_t words,int workers,Scratch& tmp) {
    if(!words)return 1;
    for(const auto& op:buf)if(op.dx)std::fill_n(op.dx,op.width,0.);
    if(workers>1 && len>=4096 && buf.size()<=6) {
        struct Shard { const Arg* target; unsigned base,mask; };
        vector<Shard> jobs;
        for(const auto& op:buf)if(op.dx) {
            unsigned mask=0,parts=1;
            for(int bit=22;bit>=0 && parts<unsigned(2*workers) && parts<len/512;--bit) {
                if(std::find(op.positions->begin(),op.positions->end(),bit)!=op.positions->end()) {
                    mask|=1u<<bit;
                    parts*=2;
                }
            }
            for(unsigned base=mask;;base=(base-1)&mask) {
                jobs.push_back({&op,base,mask});
                if(!base)break;
            }
        }
        tbb::parallel_for(0,int(jobs.size()),[&](int j) {
            const auto& job=jobs[j];
            const auto* target=job.target;
            for(unsigned a=job.base;a<2*len;a=(((a|job.mask)+1)&~job.mask)|job.base) {
                double d=dy[a>>1];
                if(!d)continue;
                for(const auto& op:buf)if(&op!=target) {
                    d*=op.x[op.index(a,len)];
                    if(!d)break;
                }
                if(d)target->dx[target->index(a,len)]+=d;
            }
        });
        return int(jobs.size());
    }
    auto& pref=tmp.prefix;
    auto& ix=tmp.ix;
    pref.resize(buf.size());
    ix.resize(buf.size());
    for(unsigned i=0;i<len;++i) {
        if(!dy[i])continue;
        for(unsigned a=i*2;a<i*2+2;++a) {
            double left=dy[i];
            bool skip=false;
            for(size_t j=0;j<buf.size();++j) {
                const auto& op=buf[j];
                pref[j]=left;
                ix[j]=op.index(a,len);
                double v=op.x[ix[j]];
                // A zero constant kills all derivatives. A single
                // differentiable zero may itself have a nonzero derivative.
                if(!v && (!op.dx || !left)){skip=true;break;}
                left*=v;
            }
            if(skip)continue;
            double right=1;
            for(size_t j=buf.size();j--;) {
                const auto& op=buf[j];
                if(op.dx)op.dx[ix[j]]+=pref[j]*right;
                right*=op.x[ix[j]];
                if(!right)break;
            }
        }
    }
    return 1;
}

// The local output adjoint is one. Only the two derivatives with respect
// to [1-p,p] and their difference survive after this call.
inline void module(const Module& m,const Recipe& r,const Binding& b,vector<double>& values,
                   vector<Influence>& edges,double* arena,int workers,LocalStats& times) {
    const size_t n=m.seeds.size();
    double* adj=arena;
    double* data=arena+m.words;
    Scratch scratch;
    vector<Arg> args;
    struct Root { double value,prefix; };
    vector<Root> scalars;
    size_t rootCount=0;
    bool first=true;
    for(auto block:r.blocks) {
        auto start=TimerClock::now();
        seed(m,b,values,data);
        auto prepare=[&](size_t i,bool reverse) {
            size_t words=0;
            args.clear();
            for(const auto& op:m.steps[i].operands) {
                size_t f=op.factor;
                const bool track=reverse && r.active[f];
                size_t off=f<n+block.begin?op.src:r.offset[f-n];
                args.push_back({m.index.data()+op.lut,data+off,track?adj+op.src:nullptr,span(op),&op.positions});
                if(track)words+=span(op);
            }
            return words;
        };
        double scale=1;
        for(size_t i=0;i<block.end-(first?0:1);++i) {
            auto& s=m.steps[i];
            prepare(i,false);
            double* dst=i<block.begin?data+m.offsets[n+i]:
                (s.width?data+r.offset[i]:nullptr);
            double val=forwardStep(args,unsigned(length(s)),dst,workers>1);
            if(first && !s.width) {
                scalars.push_back({val,scale});
                scale*=val;
            }
        }
        if(first) {
            values[m.root]=checked(scale);
            rootCount=scalars.size();
            double suffix=1;
            for(size_t i=rootCount;i--;) {
                scalars[i].prefix*=suffix;
                suffix*=scalars[i].value;
            }
            times.forward=elapsedMs(start);
            first=false;
        } else {
            times.recompute+=elapsedMs(start);
            times.replayed+=block.end-1;
        }
        start=TimerClock::now();
        for(size_t i=block.end;i-->block.begin;) {
            auto& s=m.steps[i];
            double* dy=adj+m.offsets[n+i];
            if(!s.width)*dy=scalars.at(--rootCount).prefix;
            if(!r.active[n+i])continue;
            auto words=prepare(i,true);
            int parts=backwardStep(args,unsigned(length(s)),dy,words,workers,scratch);
            times.shards=std::max(times.shards,parts);
        }
        times.backward+=elapsedMs(start);
    }
    for(size_t j=0;j<n;++j)if(m.seeds[j].op==Op::Prior) {
        const auto d=adj+m.offsets[j];
        edges[m.seeds[j].source]={checked(d[0]),checked(d[1]),d[1]-d[0]};
    }
}

inline vector<Recipe> prepareRecipes(const Plan& p,const GradientOptions& opt){
    if(!p.workspace)throw runtime_error("numerical workload exceeds TN prototype limits");
    const size_t budget=size_t(opt.memoryMB)<<17; // doubles
    vector<Recipe> recipes;
    for(const auto& m:p.parts)recipes.push_back(recipe(m,budget,opt.mode));
    return recipes;
}
inline GradientResult run(const Plan& p,const Binding& b,const vector<Recipe>& recipes,int threads,double& probability,
                          size_t concurrentBytes,size_t budget,const Delta* delta=nullptr,ModuleState* next=nullptr){
    GradientResult out;
    for(const auto& r:recipes) {
        out.fullPeak=std::max(out.fullPeak,r.full*8);
        out.checkpointed+=r.blocks.size()>1;
        out.blocks+=r.blocks.size();
    }
    // Reuse the shared SGS dependency levels for local tapes and for
    // global propagation in the reverse direction.
    auto schedule=packModules(p.structure->levels,threads,std::min(budget,concurrentBytes/8),
        [&](int i){return delta&&delta->skip(i)?size_t(0):recipes[i].core;},[&](int i){return recipes[i].full;});
    out.workspace=schedule.peak*8;
    out.lanes=schedule.lanes;
    std::unique_ptr<double[]> pool(new double[schedule.peak]);
    vector<double> values=b.value;
    out.input.resize(p.nodes);
    if(delta&&delta->reused){
        delta->restore(p,values);
        out.input=delta->previous->local;
    }
    vector<LocalStats> stats(p.parts.size());
    for(const auto& wave:schedule.waves){
        int workers=std::max(1,threads/int(wave.jobs.size()));
        runWave(wave,[&](int k,size_t offset){
            if(delta&&delta->skip(k))return;
            module(p.parts[k],recipes[k],b,values,out.input,pool.get()+offset,workers,stats[k]);
        });
    }
    for(auto& s:stats) {
        out.forward+=s.forward;out.backward+=s.backward;out.recompute+=s.recompute;
        out.replayed+=s.replayed;
        out.shards=std::max(out.shards,s.shards);
    }
    const auto t=TimerClock::now();
    const int root=p.parts.back().root;
    probability=values[root];
    if(next)remember(p,b,values,delta,*next,&out.input);
    out.input[root]={0,1,1};
    for(auto w=schedule.waves.rbegin();w!=schedule.waves.rend();++w)runWave(*w,[&](int i,size_t){
        const auto& m=p.parts[i];
        const auto upstream=out.input[m.root];
        auto lift=[&](double v){return checked((1-v)*upstream.low+v*upstream.high);};
        for(const auto& s:m.seeds)if(s.op==Op::Prior) {
            auto& local=out.input[s.source];
            local={lift(local.low),lift(local.high),upstream.slope*local.slope};
        }
    });
    out.propagate=elapsedMs(t);
    return out;
}
} // namespace grad
} // namespace tn
