#include "xml_input.hpp"
#include "rs_input.hpp"
#include "snapshot.hpp"
#include "uncertainty.hpp"
#include "ccf_solver.hpp"
#include "topk.hpp"
#include <cwctype>
#include <mutex>
#include <io.h>
#include <fcntl.h>

namespace app {
using Clock=std::chrono::steady_clock;
const char* help=R"(tn_solver.exe INPUT... [options]
  INPUT                      RS model.json, one or more static fault tree XMLs, or a .tnb snapshot
  --seq seq:ID               select an RS sequence (repeatable)
  --consequence KEY_OR_ID    one RS consequence, by consequence:ID or unique name
  --rs-case NUMBER           use linked consequence MCS time and CCF selection
  --rs-success exact|ignore  success branches in consequence queries (default exact)
  --rs-demand combined|additive  combination for mission/mean tested (default combined)
  --hours H                  RS time point in hours (default quantity)
  --rs-quantity point|mean|frequency   frequency uses mean enablers and H for non-repairable
  --rs-details               include cause probabilities for RS CCF jobs
  --values FILE              basic event probability overrides (JSON object)
  --samples FILE             parameter samples (JSON array of override objects)
  --rs-uncertainty FILE      sample raw RS parameters for one selected target
  --uncertainty FILE         MC or randomized LHS propagation (JSON settings and distributions)
  --top-k K                  K highest-weight minimal cuts / signed prime implicants (1..1000)
  --top-k-method auto|maxsat|tn  SGS and lazy merge, direct weighted MaxSAT or Max-Product
  --no-group-pruning         solve all initiating groups to verify a Top-K ranking
  --importance               CPU local reverse pass and global MIF/CIF/RAW/RRW/DIF
  --gradient-mode MODE       auto (default), full or checkpoint
  --gradient-memory-mb N     tensor workspace budget in MiB (default 512)
  --plan-only                compute topology statistics without evaluation
  --ccf-audit                audit CCF metadata in one XML or RS JSON without solving
  --ccf off|expand|joint     independent, shared causes, or joint probability factors
  --ccf-max-order N          maximum projected joint order (1..22, default 16)
  --alpha-staggered          use staggered Alpha allocation in XML
  --independent-ccf-groups   explicitly ignore XML group correlation
  --no-reuse                 compile a separate plan for each task
  --threads N                CPU concurrency limit (default logical CPUs, up to 4 for RS Top-K)
                             Top-K on multiple XMLs ranks each file separately, in input order
  --parallel-min-states N    minimum CPU batch work before loading oneTBB (1048576, 0 eager)
  --module-memory-mb N       concurrent CPU module workspace target in MiB (default 256)
  --repeat N                 numerical passes per plan
  --backend cpu|hybrid|gpu   default cpu
  --gpu-width N              hybrid width threshold, default 20 (23 disables)
  --gpu-batch N              hybrid group threshold, default 0 (disabled)
  --gpu-mb N                 device sample workspace 1..256 MiB
  --save-batch FILE.tnb      save a TNB2 snapshot for replay
  -o, --output FILE.json     full report on disk, summary on stdout
  --profile                  stage timings on stderr or in the request envelope
  --serve                    read one UTF-8 JSON argument array per line until EOF
  -h, --help                 show this message
Exit 0 on success, 2 for missing numeric inputs or invalid arguments, 1 on errors.
)";

string ext(const Path& p) {
    auto s=p.extension().u8string();
    for (char& c:s) if (c>='A' && c<='Z') c+=32;
    return s;
}
bool samePath(const Path& a,const Path& b) {
    if(a.empty() || b.empty()) return false;
    // For existing files also detect hard links and symlink aliases.
    if(fs::exists(a) && fs::exists(b)) return fs::equivalent(a,b);
    return _wcsicmp(fs::absolute(a).lexically_normal().c_str(),fs::absolute(b).lexically_normal().c_str())==0;
}
Options parse(int argc,wchar_t** argv,Profile& timings) {
    Options o;
    bool gradientOption=false,threadsSet=false;
    bool numericalOptions=false,quantitySet=false,successSet=false,demandSet=false;
    auto& s=o.settings;
    s.threads=int(std::max(1u,std::thread::hardware_concurrency()));
    for (int i=1;i<argc;++i) {
        string a=Path(argv[i]).u8string();
        if(starts(a,"--gpu-") || a=="--backend" || a=="--repeat" || a=="--threads" ||
           a=="--parallel-min-states") numericalOptions=true;
        auto path=[&](){
            if(++i>=argc || !argv[i][0]) throw runtime_error("missing value for "+a);
            return Path(argv[i]);
        };
        auto value=[&](){return path().u8string();};
        auto integer=[&](){
            auto v=value();
            int n=0;
            auto end=v.data()+v.size();
            auto r=std::from_chars(v.data(),end,n);
            require(r.ec==std::errc{} && r.ptr==end,"expected integer for "+a);
            return n;
        };
        if(a=="--profile") o.profile=&timings;
        else if(a=="--ccf-audit") o.ccfAudit=true;
        else if(a=="--ccf") {
            require(!o.explicitCcfOff && o.ccfMode=="off","duplicate --ccf");
            o.ccfMode=value();
            require(o.ccfMode=="off" || o.ccfMode=="expand" || o.ccfMode=="joint","unknown CCF mode");
            o.explicitCcfOff=o.ccfMode=="off";
        }
        else if(a=="--ccf-max-order") {o.maxOrder=integer();numericalOptions=true;}
        else if(a=="--alpha-staggered") o.staggered=true;
        else if(a=="--independent-ccf-groups") o.independentGroups=true;
        else if(a=="--threads") {s.threads=integer();threadsSet=true;}
        else if(a=="--parallel-min-states") s.parallelMinStates=integer();
        else if(a=="--module-memory-mb") {s.moduleMB=integer();numericalOptions=true;}
        else if(a=="--repeat") s.rounds=integer();
        else if(a=="--backend") s.mode=value();
        else if(a=="--gpu-width") s.minWidth=integer();
        else if(a=="--gpu-batch") s.minBatch=integer();
        else if(a=="--gpu-mb") s.workspaceMB=integer();
        else if(a=="--rs-uncertainty") {require(o.rsUncertainty.empty(),"duplicate --rs-uncertainty");o.rsUncertainty=path();}
        else if(a=="--uncertainty") {require(o.uncertainty.empty(),"duplicate --uncertainty"); o.uncertainty=path();}
        else if(a=="--top-k"){
            o.topK=integer();require(o.topK>0&&o.topK<=1000,"Top-K must be in 1..1000");
        }
        else if(a=="--top-k-method")o.topMethod=value();
        else if(a=="--no-group-pruning")o.pruneGroups=false;
        else if(a=="--importance") s.gradient.enabled=true;
        else if(a=="--gradient-mode") {s.gradient.mode=value();gradientOption=true;}
        else if(a=="--gradient-memory-mb") {s.gradient.memoryMB=integer();gradientOption=true;}
        else if(a=="--plan-only") o.planOnly=true;
        else if(a=="--no-reuse") o.reuse=false;
        else if(a=="--seq") o.sequences.push_back(value());
        else if(a=="--consequence") {
            require(o.consequence.empty(),"select one --consequence");
            o.consequence=value();
        }
        else if(a=="--rs-case") {
            require(o.rsCase.empty(),"select one --rs-case");
            o.rsCase=value();
        }
        else if(a=="--rs-success") {
            auto v=value();
            require(!successSet && (v=="exact" || v=="ignore"),"expected one --rs-success exact|ignore");
            successSet=true;
            o.ignoreSuccess=v=="ignore";
        }
        else if(a=="--rs-demand") {
            auto v=value();
            require(!demandSet && (v=="combined" || v=="additive"),"expected one --rs-demand combined|additive");
            demandSet=true;
            o.additiveDemand=v=="additive";
        }
        else if(a=="--rs-quantity") {
            auto v=value();
            require(!quantitySet && (v=="point" || v=="mean" || v=="frequency"),"expected one --rs-quantity point|mean|frequency");
            quantitySet=true;
            o.rsFrequency=v=="frequency";
            o.rsMean=v=="mean" || o.rsFrequency;
        }
        else if(a=="--rs-details") o.rsDetails=true;
        else if(a=="--hours") o.hours=parseDouble(value());
        else if(a=="--values") o.values=path();
        else if(a=="--samples") o.samples=path();
        else if(a=="--save-batch") o.save=path();
        else if(a=="--output" || a=="-o") o.output=path();
        else if(a=="--") {while(++i<argc)o.inputs.emplace_back(argv[i]);}
        else if(starts(a,"-")) throw runtime_error("unknown option "+a);
        else o.inputs.emplace_back(argv[i]);
    }
    s.check();
    require(o.topMethod=="auto"||o.topMethod=="maxsat"||o.topMethod=="tn","invalid Top-K method");
    require(o.topK||o.topMethod=="auto","--top-k-method requires --top-k");
    require(o.topK||o.pruneGroups,"--no-group-pruning requires --top-k");
    if(o.topK){
        bool xml=!o.inputs.empty()&&std::all_of(o.inputs.begin(),o.inputs.end(),[](const auto& p){return ext(p)==".xml";});
        require((xml||(o.inputs.size()==1&&ext(o.inputs.front())==".json"))&&
          o.samples.empty()&&o.rsUncertainty.empty()&&o.uncertainty.empty()&&o.save.empty()&&
          !s.gradient.enabled&&!o.planOnly&&!o.ccfAudit&&o.sequences.size()<=1&&
          !o.ignoreSuccess&&s.mode=="cpu"&&s.rounds==1,"Top-K requires XML files or one RS JSON, numeric CPU mode and exact success branches");
        if(!threadsSet&&!xml)s.threads=std::min(4,s.threads);
        if(o.rsCase.empty()&&!o.explicitCcfOff)o.ccfMode="expand";
        if(o.ccfMode=="joint")o.ccfMode="expand";
    }
    require(!o.inputs.empty(),"supply at least one input (see --help)");
    require(!gradientOption || s.gradient.enabled,"gradient settings require --importance");
    if(s.gradient.enabled) {
        require(!o.planOnly && !o.ccfAudit && ext(o.inputs.front())!=".tnb",
                "importance requires numeric XML or RS input with event names");
        require(s.mode=="cpu","importance uses --backend cpu");
        auto& g=s.gradient;
        require(g.mode=="auto" || g.mode=="full" || g.mode=="checkpoint","invalid gradient mode");
        require(g.memoryMB>0 && g.memoryMB<=1048576,"invalid gradient memory budget");
    }
    require(o.maxOrder>=1 && o.maxOrder<=22 && (o.maxOrder==16 || o.ccfMode=="joint"),"invalid joint order limit");
    if(!o.rsCase.empty()) {
        require(o.sequences.empty() && o.save.empty() && !o.hours,"--rs-case supplies time and consequence; no --hours, --seq or snapshot");
        require(!quantitySet || !o.rsMean || o.rsFrequency,"--rs-case supports point or frequency");
        if(!quantitySet) o.rsMean=o.rsFrequency=true;
    }
    if(quantitySet || o.rsDetails || !o.consequence.empty() || !o.rsCase.empty() || successSet || demandSet) {
        require(!o.ccfAudit && o.inputs.size()==1 && ext(o.inputs.front())==".json","RS quantity and details require one RS JSON calculation");
        require(!o.rsMean || o.rsFrequency || !o.hours,"mean unavailability does not use --hours");
        require(!o.rsFrequency || o.planOnly || o.hours || !o.rsCase.empty(),"frequency requires --hours for non-repairable events");
        require(o.consequence.empty() || o.sequences.empty(),"choose --seq or --consequence");
        require(!successSet || !o.consequence.empty() || !o.rsCase.empty(),"--rs-success requires --consequence or --rs-case");
        require(o.save.empty() || (o.consequence.empty() && !o.rsFrequency && !demandSet),"cannot save consequence or extended RS modes in TNB2");
        require(!o.rsDetails || ((o.ccfMode!="off" || !o.rsCase.empty()) && !o.planOnly),"--rs-details requires numeric RS CCF mode");
    }
    if(o.ccfMode!="off") {
        require(!o.ccfAudit && o.save.empty(),"CCF solving does not support --ccf-audit or TNB2 export");
        for(auto& f:o.inputs) require(ext(f)==".xml" || (o.inputs.size()==1 && ext(f)==".json"),"expected XML files or one RS JSON");
    }
    if(o.staggered || o.independentGroups)
        require(o.ccfMode!="off" && ext(o.inputs.front())==".xml","CCF XML options require --ccf expand or joint");
    if(o.ccfAudit) {
        auto type=ext(o.inputs.front());
        require(o.inputs.size()==1 && (type==".xml" || type==".json"),"CCF audit expects one XML or RS JSON");
        require(!numericalOptions && !o.explicitCcfOff && !o.planOnly && o.save.empty() && o.reuse && o.sequences.empty()
                && !o.hours && o.values.empty() && o.samples.empty(),"CCF audit is a separate whole-input operation");
    }
    if(o.explicitCcfOff) require(ext(o.inputs.front())!=".tnb","cannot change CCF mode of a snapshot");
    require(!o.hours || *o.hours>=0,"invalid mission time");
    require(o.output.empty() || ext(o.output)==".json","output must have a .json extension");
    require(o.save.empty() || ext(o.save)==".tnb","snapshot must have a .tnb extension");
    auto sources=o.inputs;
    if(!o.rsUncertainty.empty()){
        require(o.inputs.size()==1 && ext(o.inputs[0])==".json" && !o.ccfAudit && !o.planOnly &&
                o.samples.empty() && o.uncertainty.empty() && o.save.empty() && !s.gradient.enabled && s.rounds==1,
                "--rs-uncertainty requires a numeric RS target without other analysis modes");
        sources.push_back(o.rsUncertainty);
    }
    if(!o.uncertainty.empty()) {
        require(!o.planOnly && !o.ccfAudit && ext(o.inputs.front())!=".tnb" && o.samples.empty() &&
                o.save.empty() && s.rounds==1 && !s.gradient.enabled,
                "--uncertainty needs numeric XML or RS input without snapshots, repeats, --samples or --importance");
        sources.push_back(o.uncertainty);
    }
    sources.push_back(o.values); sources.push_back(o.samples);
    for(auto& f:sources)
        require(!samePath(f,o.output) && !samePath(f,o.save),"choose an output separate from inputs");
    require(!samePath(o.output,o.save),"outputs must be distinct");
    if(o.inputs.size()!=1 || ext(o.inputs.front())!=".json")
        require(o.sequences.empty() && !o.hours && o.samples.empty() && o.values.empty(),"RS options require one JSON model");
    if(o.inputs.size()==1 && ext(o.inputs.front())==".tnb")
        require(!o.planOnly && o.reuse && o.save.empty(),"snapshot already specifies selection and planning");
    return o;
}

double median(vector<double> v) {
    std::sort(v.begin(),v.end());
    return (v[v.size()/2]+v[(v.size()-1)/2])/2;
}
struct Reply {
    int code=0;
    string payload,error;
};
Reply auditCcf(const Options& o,bool compact) {
    auto& file=o.inputs.front();
    auto p=o.profile;
    Watch stage(p!=nullptr);
    ccf::Model model;
    if(ext(file)==".json") ccf::loadRs(model,file,p);
    else ccf::loadXml(model,file,p);
    if(p) p->input=stage.split();
    auto report=ccf::audit(model);
    report["source"]=file.filename().u8string();
    if(p) p->report=stage.split();
    if(!o.output.empty()) {
        auto data=report.dump(2);
        data+='\n';
        if(p) p->serialize+=stage.split();
        writeFile(o.output,data);
        if(p) p->output+=stage.split();
        for(auto key:{"groups","causes","members","issues","unlinked_causes","unlinked_gates","overlap_members"})
            report.erase(key);
    }
    Reply r;
    r.payload=report.dump(compact || !o.output.empty()?-1:2,' ',true);
    if(p) p->serialize+=stage.split();
    if(model.errors) {r.code=1;r.error="CCF validation errors: inspect issues in the full audit.";}
    return r;
}
void appendImportance(Json& r,const GradientResult& g,const Binding& b,
                      const vector<std::pair<int,string>>& names,double q) {
    auto& rows=r["importance"]=Json::array();
    for(const auto& [id,name]:names) {
        const auto d=g.input.at(id);
        double p=b.value.at(id);
        Json row={{"event",name},{"probability",p},{"q0",d.low},{"q1",d.high},{"MIF",d.slope}};
        auto ratio=[&](const string& field,double num,double den) {
            if(den>0 && std::isfinite(num/den)) {row[field]=num/den;return;}
            row[field]=nullptr;
            string key=field;
            for(char& c:key)c=char(c-'A'+'a');
            row[key+"_status"]=den>0?"overflow":num>0?"infinite":num<0?"negative_infinite":"undefined";
        };
        ratio("CIF",p*d.slope,q);
        ratio("RAW",d.high,q);
        ratio("RRW",q,d.low);
        ratio("DIF",p*d.high,q);
        rows.push_back(std::move(row));
    }
    r["gradient"]={{"workspace_bytes",g.workspace},{"full_peak_bytes",g.fullPeak},
        {"checkpoint_modules",g.checkpointed},{"segments",g.blocks},{"replayed_steps",g.replayed},
        {"module_lanes",g.lanes},{"reverse_shards",g.shards},{"forward_work_ms",g.forward},
        {"reverse_work_ms",g.backward},{"recompute_work_ms",g.recompute},{"propagate_ms",g.propagate}};
    if(!b.joint.empty())r["importance_scope"]="independent inputs only; joint CCF groups held fixed";
}
// RS raw-parameter uncertainty uses the same reliability and CCF binding
// machinery as --samples, including linked sequences and source frequencies.
// Only immutable indices are shared. Probability, sign, house-event and
// sample bindings live exclusively in their own requests. shapeKey includes
// gate thresholds, ordered arcs, root, joint priors and CCF chain layout.
struct ModuleCache {
    ReuseCache objects;
    static constexpr size_t limit=16u<<20;
    struct Entry {Modules value;size_t bytes;std::uint64_t access;};
    std::mutex mutex;
    std::unordered_map<string,Entry> entries;
    size_t bytes=0;
    std::uint64_t tick=0;
    Modules get(const Graph& g,size_t& hits){
        auto key=shapeKey(g);
        {
            std::lock_guard<std::mutex> guard(mutex);
            auto it=entries.find(key);
            if(it!=entries.end()){++hits;it->second.access=++tick;return it->second.value;}
        }
        auto dag=discover(g);
        size_t size=sizeof(Entry)+sizeof(ModuleGraph)+key.capacity()+128+
            sizeof(int)*(dag->rootPart.capacity()+dag->jointOf.capacity())+
            sizeof(ModuleGraph::Part)*dag->parts.capacity()+sizeof(vector<int>)*dag->levels.capacity();
        for(auto& p:dag->parts)size+=(p.ids.capacity()+p.children.capacity())*sizeof(int)+64;
        for(auto& v:dag->levels)size+=v.capacity()*sizeof(int)+32;
        if(size>limit)return dag;
        std::lock_guard<std::mutex> guard(mutex);
        auto it=entries.find(key);
        if(it!=entries.end())return it->second.value;
        while(bytes+size>limit||entries.size()>=128){
            auto oldest=std::min_element(entries.begin(),entries.end(),[](const auto& a,const auto& b){
                return a.second.access<b.second.access;
            });
            bytes-=oldest->second.bytes;
            objects.remove(oldest->second.value);
            entries.erase(oldest);
        }
        entries.emplace(std::move(key),Entry{dag,size,++tick});
        objects.admit(dag);
        bytes+=size;
        return dag;
    }
};
Reply run(const Options&,bool);
Reply rsSampling(const Options& request,bool compact){
    auto start=Clock::now();
    auto cfg=readJson(request.rsUncertainty,request.profile);
    uq::Design d(cfg);
    require(!d.sobol && !d.linear,"raw RS sampling supports mc or lhs only");
    Options opts=request;
    opts.rsUncertainty.clear();
    ModuleCache moduleCache;
    if(opts.reuse&&!opts.moduleCache)opts.moduleCache=&moduleCache;
    opts.output.clear();
    auto nominal=run(opts,true);
    if(nominal.code)return nominal;
    auto report=Json::parse(nominal.payload);
    size_t hits=report.at("module_cache_hits").get<size_t>();
    size_t planHits=report.at("plan_cache_hits").get<size_t>(), reused=report.at("reused_modules").get<size_t>();
    bool linked=report.contains("consequences");
    const auto& base=linked?report.at("consequences"):report.at("results");
    require(base.size()==1,"select one RS target for parameter uncertainty");
    string quantity=linked?"frequency":base[0].contains("sequence_frequency")?"sequence_frequency":"probability";
    vector<uq::Variable> vars;
    set<string> ids;
    {
        RsReader reader;
        readRs(reader,opts.inputs.front(),nullptr);
        const auto& objects=reader.root.at("objects");
        for(auto& item:cfg.at("variables")){
            uq::Variable v;
            v.id=field(item,"id"); v.family=field(item,"family");
            require(starts(v.id,"param:") && objects.contains(v.id) && ids.insert(v.id).second,
                    "unknown or duplicate RS parameter "+v.id);
            const auto& record=objects.at(v.id);
            v.name=record.value("id",v.id);
            v.key=uq::stream(v.id,d.seed);
            auto kind=field(record,"parameter");
            bool bounded=kind=="q"||kind=="beta"||kind=="gamma"||kind=="delta";
            uq::setLaw(v,item,bounded?1.:1.e32);
            vars.push_back(std::move(v));
        }
    }
    int batch=std::min({d.batch,256,d.count,std::max(1,4096/int(report.at("results").size()))});
    vector<double> values;
    size_t gpuJobs=0;
    for(int offset=0;offset<d.count;offset+=batch){
        int n=std::min(batch,d.count-offset);
        Json draws=Json::array();
        for(int i=0;i<n;++i){
            Json row=Json::object();
            for(auto& v:vars)row[v.id]=v.law.quantile(d.unit(v.key,offset+i));
            draws.push_back(std::move(row));
        }
        opts.draws=&draws;
        auto pass=run(opts,true);
        require(!pass.code,"incomplete RS sample batch");
        auto results=Json::parse(pass.payload);
        hits+=results.at("module_cache_hits").get<size_t>();
        planHits+=results.at("plan_cache_hits").get<size_t>();
        reused+=results.at("reused_modules").get<size_t>();
        gpuJobs+=results.at("gpu_jobs").get<size_t>();
        const auto& rows=results.at(linked?"consequences":"results");
        require(int(rows.size())==n,"RS sample count mismatch");
        for(int i=0;i<n;++i){
            require(rows[i].at("sample")==i,"RS sample order mismatch");
            values.push_back(rows[i].at(quantity).get<double>());
        }
    }
    auto stat=uq::summary(values,d);
    stat["quantity"]=quantity;stat["batch_size"]=batch;stat["sample_gpu_jobs"]=gpuJobs;
    stat["module_cache_hits"]=hits;
    stat["plan_cache_hits"]=planHits;
    stat["reused_modules"]=reused;
    for(auto& v:vars)stat["variables"].push_back({{"id",v.id},{"name",v.name},{"family",v.family},{"retained",v.law.retained}});
    report["rs_uncertainty"]=std::move(stat);
    report["total_ms"]=elapsedMs(start);
    if(!request.output.empty()){
        writeFile(request.output,report.dump(2)+"\n");
        report.erase("results");report["rs_uncertainty"].erase("samples");
    }
    return {0,report.dump(compact?-1:2,' ',true),{}};
}
Json loadInputs(Batch& b,const Options& options,RsReader* loaded){
    auto& files=options.inputs;
    Json ccfInputs=Json::array();
    if(options.ccfMode!="off") {
        for(auto& f:files) {
            ccf::Context context{b,options};
            ccfInputs.push_back(context.process(f,ext(f)==".json",loaded));
        }
    }
    else if(loaded) addRsObjects(b,options,*loaded);
    else if(files.size()==1 && ext(files.front())==".tnb") restoreSnapshot(b,files.front());
    else if(files.size()==1 && ext(files.front())==".json") addRs(b,options);
    else {
        b.mode="static fault trees";
        b.singleInput=files.size()==1;
        for (const auto& f:files) addXml(b,f,options.explicitCcfOff);
    }
    // All four analysis paths start with the same topology, after CCF
    // expansion and before any binding-specific reduction or contraction.
    auto begin=Clock::now();
    if(options.moduleCache)b.data.cache=&options.moduleCache->objects;
    for(const auto& graph:b.data.graphs){
        auto structure=options.moduleCache?options.moduleCache->get(graph,b.data.moduleHits):discover(graph);
        b.data.structures.push_back(std::move(structure));
    }
    b.data.discoveryMs=elapsedMs(begin);
    return ccfInputs;
}

Json topKResult(const Batch& b,const Options& options,Clock::time_point start){
    require(!b.meta.empty(),"no jobs selected");
    double inputMs=elapsedMs(start);
    auto result=topk::calculate(b,options);
    result["module_cache_hits"]=b.data.moduleHits;
    auto& stages=result.at("timings_ms");
    stages["input"]=std::max(0.,inputMs-b.data.discoveryMs);
    stages["module_search"]=b.data.discoveryMs;
    double accounted=0;
    for(const auto& value:stages)accounted+=value.get<double>();
    double totalMs=elapsedMs(start);
    stages["other"]=std::max(0.,totalMs-accounted);
    result["total_ms"]=totalMs;
    return result;
}

Reply topKReply(Json result,const Options& options,bool compact){
    if(!options.output.empty()){
        writeFile(options.output,result.dump(2)+"\n");
        result.erase("results");
        if(result.contains("rows")){
            result["count"]=result.at("rows").size();
            result.erase("rows");
        }
    }
    return {0,result.dump(compact?-1:2,' ',true),{}};
}

Reply topKBatch(const Options& request,bool compact,Clock::time_point start){
    const size_t n=request.inputs.size();
    Options base=request;
    base.inputs.clear();
    base.output.clear();
    base.xmlConcurrency=std::min(int(n),request.settings.threads);
    // Many small files already saturate the arena. Keep their inner work
    // serial; a short batch can use spare lanes for modules.
    if(base.xmlConcurrency==request.settings.threads)base.settings.threads=1;
    base.profile=nullptr;
    vector<Json> results(n);
    int threads=topk::parallelFor(n,request.settings,[&](size_t i){
        auto begin=Clock::now();
        const auto& path=request.inputs[i];
        try{
            Options one=base;
            one.inputs.push_back(path);
            Batch b(one);
            loadInputs(b,one,nullptr);
            auto result=topKResult(b,one,begin);
            result["index"]=i;
            result["input"]=path.u8string();
            results[i]=std::move(result);
        }catch(const std::exception& e){
            throw runtime_error("Top-K input "+std::to_string(i+1)+" ("+path.u8string()+"): "+e.what());
        }
    });
    if(request.profile)request.profile->parallelExecution=threads>1;
    size_t count=0;
    Json pages=Json::array();
    pages.get_ref<Json::array_t&>().reserve(n);
    for(auto& page:results){
        count+=page.at("rows").size();
        pages.push_back(std::move(page));
    }
    Json report={{"k",request.topK},{"method",request.topMethod},{"ccf",request.ccfMode},
                 {"jobs",n},{"threads",threads},{"count",count},{"results",std::move(pages)}};
    report["total_ms"]=elapsedMs(start);
    return topKReply(std::move(report),request,compact);
}

Reply run(const Options& request,bool compact) {
    if(!request.rsUncertainty.empty())return rsSampling(request,compact);
    if(request.ccfAudit) return auditCcf(request,compact);
    auto start=Clock::now();
    if(request.topK&&request.inputs.size()>1)return topKBatch(request,compact,start);
    std::optional<Options> resolved;
    std::unique_ptr<RsReader> loaded;
    Json caseInfo;
    if(!request.rsCase.empty()) {
        resolved=request;
        loaded=std::make_unique<RsReader>();
        loaded->keepCcf=loaded->withSolver=true;
        readRs(*loaded,request.inputs.front(),request.profile);
        caseInfo=resolveConsequenceCase(loaded->root.at("objects"),*resolved);
        if(request.topK&&resolved->ccfMode=="joint")resolved->ccfMode="expand";
    }
    const auto& options=resolved?*resolved:request;
    const auto& s=options.settings;
    auto* p=options.profile;
    Watch stage(p!=nullptr);
    Batch b(options);
    auto ccfInputs=loadInputs(b,options,loaded.get());
    loaded.reset();
    require(!b.meta.empty(),"no jobs selected");
    if(p) p->input=std::max(0.,stage.split()-b.data.discoveryMs);
    if(!options.save.empty()) {
        saveSnapshot(b,options.save);
        if(p) p->save=stage.split();
    }
    if(options.topK){
        auto result=topKResult(b,options,start);
        if(!caseInfo.is_null())result["rs_case"]=std::move(caseInfo);
        return topKReply(std::move(result),options,compact);
    }
    auto out=options.uncertainty.empty()?solve(b.data,s,p):uq::propagate(b,options);
    if(p) stage.split();
    size_t evaluated=0;
    for(size_t i=0;i<b.meta.size();++i) {
        auto& r=b.meta[i];
        auto& job=b.data.jobs[i];
        const auto& stats=out.stats.at(job.group);
        r["modules"]=stats.modules;
        r["width"]=stats.width;
        r["max_network"]=stats.maxNetwork;
        r["states"]=stats.states;
        r["status"]=b.planOnly?"planned":job.run?"ok":"missing";
        if(job.run) {
            double p=out.result.at(i);
            require(p>=0 && p<=1,"invalid solver result");
            r["probability"]=p;
            if(s.gradient.enabled)appendImportance(r,out.gradients.at(i),job.binding,b.inputNames.at(i),p);
            if(r.contains("initiating_frequency")) {
                double f=p*r.at("initiating_frequency").get<double>();
                require(std::isfinite(f),"invalid sequence frequency");
                r["sequence_frequency"]=f;
            }
            ++evaluated;
        }
    }
    size_t count=b.meta.size(), plans=b.data.graphs.size();
    Json report={{"threads",s.threads},{"jobs",count},{"plans",plans},{"reused",count-plans},
        {"evaluated",evaluated},{"compile_ms",out.compileMs},{"execution_ms",out.times},
        {"median_execution_ms",median(out.times)},{"backend",s.mode},{"gpu_init_ms",out.initMs},
        {"gpu_device",out.deviceName.empty()?Json(nullptr):Json(out.deviceName)},
        {"gpu_fallback",out.reason.empty()?Json(nullptr):Json(out.reason)},
        {"gpu_jobs",out.gpuJobs},{"gpu_moment_jobs",out.gpuMomentJobs},{"gpu_launches",out.launches},{"gpu_tiles",out.tiles},
        {"gpu_resident_passes",out.resident},{"gpu_width",s.minWidth},{"gpu_batch",s.minBatch},
        {"gpu_mb",s.workspaceMB},{"hours",b.hours},{"mode",b.mode}};
    report["module_search_ms"]=b.data.discoveryMs;
    report["module_cache_hits"]=b.data.moduleHits;
    size_t planHits=0,recipeHits=0,reusedModules=0;
    report["module_plans"]=Json::array();
    for(size_t i=0;i<plans;++i){
        const auto& graph=*b.data.structures[i];
        const auto& use=out.stats[i];
        planHits+=use.cacheHit;recipeHits+=use.recipeHit;reusedModules+=use.reused;
        report["module_plans"].push_back({{"plan",i},{"modules",graph.parts.size()},
            {"levels",graph.levels.size()},{"breadth",graph.breadth},
            {"plan_cached",use.cacheHit},{"gradient_cached",use.recipeHit},{"reused_modules",use.reused},
            {"lanes",out.stats[i].moduleLanes},{"parallel_workspace_bytes",out.stats[i].moduleBytes}});
    }
    report["plan_cache_hits"]=planHits;
    report["gradient_cache_hits"]=recipeHits;
    report["reused_modules"]=reusedModules;
    if(options.ccfMode!="off") {
        report["ccf"]={{"method",options.ccfMode},{"inputs",std::move(ccfInputs)},
          {"alpha_staggered",options.staggered},{"independent_groups",true},
          {"rs_parameter_basis","first member and referenced parameter means, then raw if no reference"}};
    }
    if(starts(b.mode,"RS ") && !b.planOnly)
        report["rs_quantity"]=b.meta.front().value("rs_quantity","point");
    if(!caseInfo.is_null()) report["rs_case"]=std::move(caseInfo);
    if(starts(b.mode,"RS ")) {
        summarizeConsequences(report,b.meta,b.planOnly);
        if(options.additiveDemand) report["rs_demand"]="additive";
        if(report.contains("consequences"))
            report["mode"]="RS conditional path unions, additive initiating frequencies";
    }
    if(s.gradient.enabled) {
        report["gradient_mode"]=s.gradient.mode;
        report["gradient_memory_mb"]=s.gradient.memoryMB;
    }
    report["results"]=std::move(b.meta);
    report["total_ms"]=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    if(p) p->report=stage.split();
    Reply reply;
    if(!options.output.empty()) {
        auto file=report.dump(2);
        file+='\n';
        if(p) p->serialize+=stage.split();
        writeFile(options.output,file);
        if(p) p->output+=stage.split();
        report.erase("results");
    }
    reply.payload=report.dump(compact || !options.output.empty()?-1:2,' ',true);
    if(p) p->serialize+=stage.split();
    if(!b.planOnly && evaluated!=count) {
        reply.code=2;
        reply.error="Incomplete numeric batch: inspect results[].issue for missing inputs.";
    }
    if(p) {
        // Measure destruction of the primary request containers before returning.
        report.clear();
        b.data=Workload{};
        b.slots.clear();
        out=Outcome{};
        p->release+=stage.ms();
    }
    return reply;
}

Json metrics(const Profile& p,double request,double args) {
    return {{"request_ms",request},{"options_ms",args},{"input_ms",p.input},
        {"read_ms",p.read},{"parse_ms",p.parse},
        {"graph_and_binding_ms",std::max(0.,p.input-p.read-p.parse)},{"save_snapshot_ms",p.save},
        {"parallel_planning",p.parallelPlanning},{"parallel_execution",p.parallelExecution},
        {"tbb_load_ms",p.loader},{"arena_init_ms",p.arena},{"compile_ms",p.planning},
        {"plan_work_ms",{{"sgs",p.work.sgs},{"network",p.work.network},{"order",p.work.order},
                         {"schedule",p.work.schedule},{"layout",p.work.layout}}},
        {"gpu_init_ms",p.gpuInit},{"numeric_ms",p.numeric},{"report_ms",p.report},
        {"serialize_ms",p.serialize},{"output_ms",p.output},{"release_ms",p.release}};
}

using Prepare=void(*)();
// String input and output are UTF-8. Model bindings and solver state are request-local.
int dispatch(const string& text,string& response,Prepare prepare=nullptr) {
    auto start=Clock::now();
    Profile profile;
    bool trace=false;
    double argsMs=0;
    Reply reply;
    int failCode=2;
    try {
        Json args=Json::parse(text);
        require(args.is_array() && !args.empty() && args.size()<INT_MAX,"expected a nonempty JSON array of strings");
        vector<std::wstring> values;
        values.reserve(args.size());
        vector<wchar_t*> argv{nullptr};
        for(auto& arg:args) {
            const auto& s=arg.get_ref<const string&>();
            require(!s.empty() && s.find('\0')==string::npos,"empty argument or embedded NUL");
            values.push_back(fs::u8path(s).wstring());
            argv.push_back(values.back().data());
        }
        auto opt=parse(int(argv.size()),argv.data(),profile);
        static ModuleCache cache;
        if(opt.reuse)opt.moduleCache=&cache;
        opt.settings.prepareParallel=prepare;
        trace=opt.profile!=nullptr;
        argsMs=elapsedMs(start);
        failCode=1;
        reply=run(opt,true);
    } catch(const std::exception& e) {
        reply.code=failCode;
        reply.error=e.what();
    }
    Json envelope={{"code",reply.code}};
    if(!reply.error.empty()) envelope["error"]=reply.error;
    if(trace) envelope["profile"]=metrics(profile,elapsedMs(start),argsMs);
    response=envelope.dump(-1,' ',true,Json::error_handler_t::replace);
    response.pop_back();
    response+=",\"report\":";
    if(reply.payload.empty()) response+="null"; else response+=reply.payload;
    response+='}';
    return reply.code;
}

int cli(int argc,wchar_t** argv,Prepare prepare,double startupMs) {
    auto start=Clock::now();
    if(argc==2 && !wcscmp(argv[1],L"--serve")) {
        _setmode(_fileno(stdin),_O_BINARY);
        _setmode(_fileno(stdout),_O_BINARY);
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        string line,reply;
        while(std::getline(std::cin,line)) {
            dispatch(line,reply,prepare);
            std::cout<<reply<<'\n'<<std::flush;
            if(!std::cout) return 1;
        }
        return std::cin.eof()?0:1;
    }
    for (int i=1;i<argc;++i) {
        if(!wcscmp(argv[i],L"--")) break;
        if(!wcscmp(argv[i],L"--help") || !wcscmp(argv[i],L"-h")) {
            std::cout<<help;return 0;
        }
    }
    Options opt;
    Profile p;
    try {opt=parse(argc,argv,p);}
    catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}
    opt.settings.prepareParallel=prepare;
    double argsMs=elapsedMs(start);
    auto reply=run(opt,false);
    Watch output(opt.profile!=nullptr);
    std::cout<<reply.payload<<'\n'<<std::flush;
    if (!std::cout) throw runtime_error("cannot write report");
    if(opt.profile) {
        p.output+=output.ms();
        auto info=metrics(p,elapsedMs(start),argsMs);
        if(startupMs>=0) info["process_to_main_ms"]=startupMs;
        if(!reply.error.empty()) info["warning"]=reply.error;
        std::cerr<<info.dump()<<'\n';
    } else if(!reply.error.empty()) std::cerr<<reply.error<<'\n';
    return reply.code;
}
} // namespace app
