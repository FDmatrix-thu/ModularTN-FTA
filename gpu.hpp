#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <chrono>
#include <array>
#include "plan.hpp"

namespace tn {
using ptr=void*;
using ui=unsigned;
using ul=unsigned long long;

// Each instruction has a fixed header, followed by optional gather lists.
// A dispatch may cover many consecutive short instructions or one wide
// reduction. An in-order queue supplies the inter-dispatch memory barriers.
struct Program {
    struct Dispatch { int first,end,outputs; };
    struct Table { int slot,offset,size; };
    vector<int> code;
    vector<Dispatch> launches;
    vector<Table> tables;
    vector<std::pair<int,double>> constants;
    size_t tableWords=0;
    // A UQ program belongs to one binding. Ordinary jobs with the same
    // circuit can carry different tables and need a plane per sample.
    bool fixedTables;
    int words,root;
    size_t tileLimit(size_t budget,size_t edges)const{
        size_t fixed=fixedTables?8*tableWords:0;
        size_t row=8ull*words+edges+(fixedTables?0:8*tableWords);
        return budget>fixed?std::min<size_t>(4096,(budget-fixed)/row):0;
    }
    explicit Program(const Plan& p,const Delta* samples=nullptr):fixedTables(samples!=nullptr) {
        size_t active=0;
        for(size_t i=0;i<p.parts.size();++i) {
            const auto& m=p.parts[i];
            if(samples && samples->skip(i))
                constants.emplace_back(m.root,samples->previous->outputs.at(i));
            else active=std::max(active,m.words);
        }
        if (!p.workspace || active>(size_t(1)<<25))
            throw runtime_error("GPU workspace exceeds capacity");
        words=p.nodes+1+int(active);
        root=p.parts.back().root;
        int begin=0;
        auto flush=[&](int n) {
            int end=int(code.size());
            if (end>begin) launches.push_back({begin,end,n});
            begin=end;
        };
        for (size_t i=0;i<p.parts.size();++i) {
            if(samples && samples->skip(i))continue;
            const auto& m=p.parts[i];
            size_t next=0;
            auto offset=[&]() { return p.nodes+1+int(m.offsets[next++]); };
            for (const auto& s:m.seeds) {
                if(s.op==Op::JointPrior) {
                    // Opcodes 5 and 6 already denote elimination and a module return.
                    const int size=1<<s.signA;
                    if(tableWords+size>(size_t(1)<<25))throw runtime_error("GPU joint workspace exceeds capacity");
                    tables.push_back({s.source,int(tableWords),size});
                    if(size>=128)flush(1);
                    code.insert(code.end(),{7,offset(),int(tableWords),size,0});
                    if(size>=128)flush(size);
                    tableWords+=size;
                    continue;
                }
                code.insert(code.end(),{int(s.op),offset(),s.source,s.signA,s.signB});
            }
            for (const auto& step:m.steps) {
                int size=1<<step.width;
                if (size>=128) flush(1);
                int start=int(code.size());
                code.insert(code.end(),{5,offset(),size,int(step.operands.size()),0});
                for (const auto& op:step.operands) {
                    code.push_back(p.nodes+1+int(op.src));
                    int entries=step.width<8 ? 1<<(step.width+1) :
                                step.width<16 ? 256+(1<<(step.width-7)) : 512+(1<<(step.width-15));
                    code.push_back(int(code.size())+1+entries);
                    auto first=m.index.begin()+op.lut;
                    code.insert(code.end(),first,first+entries);
                }
                code[start+4]=int(code.size());
                if (size>=128) flush(size);
            }
            code.insert(code.end(),{6,m.root,0,0,0});
        }
        flush(1);
    }
};

class Gpu {
    HMODULE h=LoadLibraryExW(L"OpenCL.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    template<class T>T sym(const char* name) {
        if (!h) throw runtime_error("OpenCL loader unavailable");
        auto f=GetProcAddress(h,name);
        if (!f) throw runtime_error(std::string("missing ")+name);
        return reinterpret_cast<T>(f);
    }
    static void check(int e) {
        if (e) throw runtime_error("OpenCL error "+std::to_string(e));
    }
    #define API(ret,n,...) using n##fn=ret (__stdcall *)(__VA_ARGS__); n##fn n=sym<n##fn>("cl" #n);
    API(int,GetPlatformIDs,ui,ptr*,ui*)
    API(int,GetDeviceIDs,ptr,ul,ui,ptr*,ui*)
    API(ptr,CreateContext,ptr,ui,ptr*,ptr,ptr,int*)
    API(ptr,CreateCommandQueue,ptr,ptr,ul,int*)
    API(ptr,CreateProgramWithSource,ptr,ui,const char**,size_t*,int*)
    API(int,BuildProgram,ptr,ui,ptr*,const char*,ptr,ptr)
    API(int,GetProgramBuildInfo,ptr,ptr,ui,size_t,ptr,size_t*)
    API(ptr,CreateKernel,ptr,const char*,int*)
    API(int,SetKernelArg,ptr,ui,size_t,const void*)
    API(ptr,CreateBuffer,ptr,ul,size_t,ptr,int*)
    API(int,EnqueueWriteBuffer,ptr,ptr,ui,size_t,size_t,const void*,ui,ptr,ptr)
    API(int,EnqueueCopyBuffer,ptr,ptr,ptr,size_t,size_t,size_t,ui,ptr,ptr)
    API(int,EnqueueReadBuffer,ptr,ptr,ui,size_t,size_t,ptr,ui,ptr,ptr)
    API(int,EnqueueNDRangeKernel,ptr,ptr,ui,const size_t*,const size_t*,const size_t*,ui,ptr,ptr)
    API(int,ReleaseMemObject,ptr)
    API(int,ReleaseCommandQueue,ptr)
    API(int,ReleaseKernel,ptr)
    API(int,ReleaseProgram,ptr)
    API(int,ReleaseContext,ptr)
    API(int,GetDeviceInfo,ptr,ui,size_t,ptr,size_t*)
    #undef API
    ptr dev=nullptr,ctx=nullptr,queue=nullptr,prog=nullptr,kernel=nullptr;
    ptr buf[5]={};
    size_t capacity[5]={};
    void ensure(int i,size_t bytes) {
        if (capacity[i]>=bytes) return;
        if (buf[i]) ReleaseMemObject(buf[i]);
        buf[i]=nullptr;
        capacity[i]=0;
        int e;
        buf[i]=CreateBuffer(ctx,1,bytes,nullptr,&e);
        check(e);
        if (i<3) check(SetKernelArg(kernel,i,sizeof(ptr),&buf[i]));
        capacity[i]=bytes;
    }
    void write(int i,size_t bytes,const void* src) {
        ensure(i,bytes);
        check(EnqueueWriteBuffer(queue,buf[i],1,0,bytes,src,0,nullptr,nullptr));
    }
    void arg(int i,int x) { check(SetKernelArg(kernel,i,sizeof(int),&x)); }
public:
    std::string device;
    int signCount=0;
    size_t launches=0,tiles=0,residentPasses=0;
    void init() {
        ptr platforms[16]; ui n=0;
        check(GetPlatformIDs(16,platforms,&n));
        for (ui i=0;i<std::min(n,16u)&&!dev;++i) {
            ptr devices[16]; ui count=0;
            if (GetDeviceIDs(platforms[i],4,16,devices,&count)) continue;
            for (ui j=0;j<std::min(count,16u);++j) {
                ul fp64=0;
                if (!GetDeviceInfo(devices[j],0x1032,sizeof(fp64),&fp64,nullptr) && fp64) {
                    dev=devices[j]; break;
                }
            }
        }
        if (!dev) throw runtime_error("no FP64 OpenCL GPU");
        char name[512]={};
        check(GetDeviceInfo(dev,0x102B,sizeof(name),name,nullptr));
        device=name;
        int e;
        ctx=CreateContext(nullptr,1,&dev,nullptr,nullptr,&e);check(e);
        queue=CreateCommandQueue(ctx,dev,0,&e);check(e);
        const char* source=R"CL(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
// The fastest varying dimension is the sample. A module's scalar
// products accumulate in the dedicated slot immediately after the nodes.
__kernel void evaluate(__global double* arena,__global const uchar* signs,
                       __global const int* code,int nodes,int batch,int first,int end,int parallel,
                       __global const double* tables,int stride) {
    uint gid=get_global_id(0), s=gid%batch, row=gid/batch;
    __global double* d=arena+s;
    for (int pc=first;pc<end;) {
        int op=code[pc], dst=code[pc+1], x=code[pc+2], y=code[pc+3], z=code[pc+4];
        pc+=5;
        if (op<2) {
            double p=op ? 1.0 : d[x*batch];
            d[dst*batch]=1.0-p; d[(dst+1)*batch]=p;
        } else if (op<5) {
            int n=op==2?2:4;
            int na=y>=0 && signs[y*batch+s]=='1', nb=z>=0 && signs[z*batch+s]=='1';
            double fixed=x<0 ? -1.0 : d[x*batch];
            for (int i=0;i<n;++i) {
                int a=(i&1)^na, b=(i>>1)^nb;
                int o=op==3?(a&b):op==4?(a|b):a;
                if (fixed>=0) o=fixed==1.0;
                d[(dst+i)*batch]=1-o;
                d[(dst+i+n)*batch]=o;
            }
        } else if (op==7) {
            uint stop=parallel ? row+1 : (uint)y;
            for(uint i=row;i<stop;++i)
                d[(dst+i)*batch]=tables[(x+i)*stride+(stride==1?0:s)];
        } else if (op==5) {
            uint stop=parallel ? row+1 : (uint)x;
            for (uint i=row;i<stop;++i) {
                double sum=0;
                for (uint b=0;b<2;++b) {
                    uint a=2*i+b;
                    int pos=pc;
                    double prod=1;
                    for (int j=0;j<y;++j) {
                        int base=code[pos++], next=code[pos++];
                        uint k=code[pos+(a&255)];
                        if (x>=256) k|=code[pos+256+((a>>8)&255)];
                        if (x>=65536) k|=code[pos+512+(a>>16)];
                        pos=next;
                        prod*=d[(base+k)*batch];
                        if (prod==0) break;
                    }
                    sum+=prod;
                }
                d[(dst+i)*batch]=sum;
                if (x==1) d[nodes*batch]*=sum;
            }
            pc=z;
        } else {
            double p=d[nodes*batch];
            d[dst*batch]=(p<0 || p>1.0000000001 || !isfinite(p)) ? NAN : min(p,1.0);
            d[nodes*batch]=1.0;
        }
    }
}
)CL";
        prog=CreateProgramWithSource(ctx,1,&source,nullptr,&e);check(e);
        e=BuildProgram(prog,1,&dev,"",nullptr,nullptr);
        if (e) {
            char log[8192]={};
            GetProgramBuildInfo(prog,dev,0x1183,sizeof(log)-1,log,nullptr);
            throw runtime_error(std::string("OpenCL build failed ")+log);
        }
        kernel=CreateKernel(prog,"evaluate",&e);check(e);
    }
    ~Gpu() {
        for (auto b:buf) if(b) ReleaseMemObject(b);
        if (kernel) ReleaseKernel(kernel);
        if (prog) ReleaseProgram(prog);
        if (queue) ReleaseCommandQueue(queue);
        if (ctx) ReleaseContext(ctx);
        if (h) FreeLibrary(h);
    }

    // Keep all modules and intermediate factors on the device until readback.
    void run(const Program& p,int nodes,const vector<const Binding*>& jobs,vector<double>& out,bool keep,bool reuse,size_t budget,bool sameTopology=false) {
        size_t edges=jobs.front()->neg.size();
        size_t limit=p.tileLimit(budget,edges);
        if (!limit) throw runtime_error("GPU sample exceeds configured workspace");
        keep=keep && jobs.size()<=limit &&
            (8ull*(p.words+nodes+1)+edges)*jobs.size()+8*p.tableWords*(p.fixedTables?1:jobs.size())<=budget;
        reuse=keep && reuse;
        if (!reuse && !sameTopology) write(2,p.code.size()*sizeof(int),p.code.data());
        arg(3,nodes);
        for (size_t base=0;base<jobs.size();base+=limit) {
            int n=int(std::min(limit,jobs.size()-base));
            if (!reuse) {
                vector<double> input(size_t(nodes+1)*n,1.);
                // UQ reuses bytecode and sign planes only for identical one-tile layouts.
                const bool signHit=sameTopology && jobs.size()<=limit && n==signCount;
                vector<char> signs(signHit?0:std::max<size_t>(edges*n,1));
                // Transpose in short strips to avoid strided writes across thousands of pages.
                for (int a=0;a<n;a+=32) {
                    int stop=std::min(a+32,n);
                    for (int i=0;i<nodes;++i)
                        for (int j=a;j<stop;++j) input[i*n+j]=jobs[base+j]->value[i];
                    if(!signHit)for (size_t i=0;i<edges;++i)
                        for (int j=a;j<stop;++j) signs[i*n+j]=jobs[base+j]->neg[i];
                }
                for(auto [node,value]:p.constants)std::fill_n(input.data()+size_t(node)*n,n,value);
                if(p.tableWords && !(p.fixedTables && (sameTopology || base>0))) {
                    const int stride=p.fixedTables?1:n;
                    vector<double> packed(p.tableWords*stride);
                    for(const auto& t:p.tables)for(int j=0;j<stride;++j){
                        const auto& table=jobs[base+j]->joint.at(t.slot);
                        if(!table || table->size()!=size_t(t.size))throw runtime_error("invalid GPU joint prior");
                        for(int i=0;i<t.size;++i)packed[size_t(t.offset+i)*stride+j]=(*table)[i];
                    }
                    write(4,packed.size()*sizeof(double),packed.data());
                }
                ensure(0,size_t(p.words)*n*8);
                write(keep?3:0,input.size()*8,input.data());
                if(!signHit)write(1,signs.size(),signs.data());
                signCount=n;
            } else ++residentPasses;
            // Reinitialize gate overrides and priors from an immutable device copy.
            if (keep) check(EnqueueCopyBuffer(queue,buf[3],buf[0],0,0,size_t(nodes+1)*n*8,0,nullptr,nullptr));
            arg(4,n);
            // Bind an existing buffer for the unused argument on ordinary trees.
            check(SetKernelArg(kernel,8,sizeof(ptr),&buf[p.tableWords?4:0]));
            arg(9,p.fixedTables?1:n);
            for (auto& d:p.launches) {
                arg(5,d.first);arg(6,d.end);arg(7,d.outputs>1);
                size_t count=size_t(n)*d.outputs;
                check(EnqueueNDRangeKernel(queue,kernel,1,nullptr,&count,nullptr,0,nullptr,nullptr));
                ++launches;
            }
            check(EnqueueReadBuffer(queue,buf[0],1,size_t(p.root)*n*8,n*8,out.data()+base,0,nullptr,nullptr));
            ++tiles;
            for (int j=0;j<n;++j) checked(out[base+j]);
        }
    }
};
} // namespace tn
