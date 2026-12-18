#pragma once
#include "rs_reliability.hpp"

namespace app {
inline int booleanValue(const Json& node) {
    if (node.is_boolean()) return node.get<bool>()?1:0;
    if(node==0 || node==1) return node.get<int>();
    throw runtime_error("expected a boolean value");
}
inline Patch overrides(const Json& g,const Json& obj,bool ccf=false,bool allowFrequency=false) {
    require(obj.is_object(),"expected a probability override object");
    Patch p;
    for(auto& entry:obj.items()) {
        const auto& k=entry.key();
        if(starts(k,"param:") || (ccf && (starts(k,"group:") || starts(k,"ccf_event:")))) {
            require(g.contains(k),"unknown CCF override "+k);
            auto& v=entry.value();
            require(v.is_number() || v.is_string(),"invalid CCF override "+k);
            double x=v.is_string()?parseDouble(v.get<string>()):v.get<double>();
            const string kind=starts(k,"param:")?field(g.at(k),"parameter"):"";
            bool unbounded=(allowFrequency && kind=="frequency") || kind=="rate" || kind=="mission_time" || kind=="mttr" ||
                           kind=="test_interval" || kind=="time_to_first_test";
            require(kind.empty() || unbounded || kind=="q" ||
                    (ccf && (kind=="beta" || kind=="gamma" || kind=="delta")),"unsupported parameter override "+k);
            if(kind=="test_interval" || kind=="mttr") require(x>0,kind+" must be positive at "+k);
            require(std::isfinite(x) && x>=0 && x<=(unbounded?1e32:1.),"invalid RS override "+k);
            p[k]=x;
            continue;
        }
        if(!starts(k,"basic:") || !g.contains(k) || g.at(k).at("model")=="frequency")
            throw runtime_error("unknown or non-probability override "+k);
        auto& v=entry.value();
        p[k]=probability(v.is_string()?parseDouble(v.get<string>()):v.get<double>());
    }
    return p;
}

// Old readable-graph/v1 exports leave both branches of an unassigned binary
// split unresolved. Never replace an explicit choice or invent a missing gate.
inline const Json& branchInput(const Json& step,const string& key) {
    if(!emptyRef(step.at("input_ref"))) return step;
    const auto& raw=step.at("raw_alt");
    require(step.value("resolution","")=="ambiguous" && (raw=="0" || raw==0 || raw.is_null()) &&
            (step.at("outcome")=="failure" || step.at("outcome")=="success") &&
            (!step.contains("alt") || step.at("alt").is_null() || step.at("alt")==0),
            "unresolved branch at "+key);
    const Json* first=nullptr;
    for(auto& c:step.at("candidates")) if(c.at("alt")==1) {
        require(!first,"duplicate Alt 1 at "+key);
        first=&c;
    }
    require(first && !emptyRef(first->at("input_ref")),"missing Alt 1 at "+key);
    return *first;
}

class RsModel {
    const Json& g;
    const Options& opt;
    Batch& batch;
    const string top="ZZ_SEQUENCE_TOP";
    Defs defs;
    Patch defaults;
    vector<Patch> samples;
    map<string,std::optional<double>> frequencies;
    map<vector<string>,Layout> layouts;

    map<string,string> absent;
    map<string,set<string>> affected;
    double basic(const string& ref,const Json& node,const Patch& changes) {
        const string kind=field(node,"model");
        if(changes.count(ref)) return changes.at(ref);
        require(kind=="frequency" || kind=="probability" || kind=="non_repairable" || kind=="mission_time" ||
                kind=="repairable" || kind=="tested","unsupported RS model "+kind+" at "+ref);
        ccf::Model audit;
        auto ps=ccf::parameters(audit,g,ref,node,true);
        if(audit.errors) throw runtime_error("invalid RS parameters at "+ref+": "+audit.issues.dump());
        for(auto& p:ps) if(!p.ref.empty()) {
            if(kind!="frequency") affected[p.ref].insert(ref);
            if(p.mean.is_null() && !changes.count(p.ref)) {
                absent[ref]=kind+" missing "+p.kind+" mean "+p.ref;
                if(kind=="frequency") frequencies[ref]={};
                return -1;
            }
        }
        if(kind=="frequency") {
            auto p=ccf::findParam(ps,"frequency");
            if(!p) {frequencies[ref]={};return -1;}
            frequencies[ref]=ccf::number(*p,changes);
            return 1;
        }
        auto missing=ccf::missingBasis(kind,ps);
        if(!missing.empty()) {
            absent[ref]=kind+" missing "+missing;
            return -1;
        }
        return ccf::unavailability(ccf::resolveBasis(kind,ps,changes,ref),kind,opt,ref);
    }
    void define(const string& key) {
        if (defs.count(key)) return;
        auto& node=g.at(key);
        Def d{field(node,"id")};
        auto state=node.find("state");
        if(state!=node.end() && (*state=="true" || *state=="false")) {
            d.value=(*state=="true")?1:0;
            d.fixed=true;
        }
        if(starts(key,"basic:")) {
            // The transform replaces grouped leaves with their shared causes.
            // Evaluating them as independent priors first can demand unused inputs.
            bool grouped=batch.transform && node.contains("ccf_group_ref") && !emptyRef(node.at("ccf_group_ref"));
            if(!d.fixed && !batch.planOnly && !grouped) d.value=basic(key,node,defaults);
        } else if(starts(key,"gate:")) {
            string op=field(node,"operator");
            for(const auto& c:node.at("inputs"))
                d.edge(field(c,"event_ref"),booleanValue(c.at("negated"))!=0);
            int n=int(d.children.size());
            if(op=="K_OF_N" && node.at("k").is_number_integer()) d.k=node.at("k").get<int>();
            else if(op=="OR" || (op=="RS_400" && n==1 && d.fixed)) d.k=1;
            else if(op=="AND") d.k=n;
            else throw runtime_error("unsupported RS gate "+op);
            require(d.k>0 && d.k<=n,"invalid RS threshold "+key);
        } else throw runtime_error("unsupported RS reference "+key);
        // Insert before descending. Layout validates acyclicity.
        const auto& children=defs.emplace(key,std::move(d)).first->second.children;
        for(const string& c:children) define(c);
    }
    Layout& layout(const vector<string>& inputs) {
        auto old=layouts.find(inputs);
        if(old!=layouts.end()) return old->second;
        Def root{top};
        for(const auto& k:inputs) {
            define(k);
            root.edge(k,false);
        }
        root.k=int(inputs.size());
        defs[top]=std::move(root);
        return layouts.try_emplace(inputs,defs,top).first->second;
    }
public:
    RsModel(const Json& objects,const Options& options,Batch& b):g(objects),opt(options),batch(b) {
        require(batch.planOnly || opt.rsMean || opt.hours.has_value(),"RS evaluation requires --hours, --rs-quantity mean or --plan-only");
        if(!opt.values.empty()) defaults=overrides(g,readJson(opt.values,b.profile),bool(b.transform));
        if(opt.draws)for(const auto& row:*opt.draws)samples.push_back(overrides(g,row,bool(b.transform),true));
        if(!opt.samples.empty()) {
            auto list=readJson(opt.samples,b.profile);
            require(!batch.planOnly && list.is_array() && !list.empty(),"samples require a nonempty numeric batch");
            for(auto& p:list) samples.push_back(overrides(g,p,bool(b.transform)));
        }
    }
    void sequence(const string& key) {
        require(starts(key,"seq:") && g.contains(key),"invalid sequence "+key);
        const auto& s=g.at(key);
        auto& path=s.at("path");
        require(path.is_array() && !path.empty() && path.at(0).at("outcome")=="initiating",
                "missing initiator "+key);
        vector<string> inputs;
        string signs;
        bool contradictory=false;
        for(const auto& step:path) {
            auto outcome=field(step,"outcome");
            auto& chosen=branchInput(step,key);
            if(!inputs.empty()) require((outcome=="success" || outcome=="failure") && emptyRef(chosen.at("bc_ref")),
                                        "unsupported branch or local boundary at "+key);
            auto ref=field(chosen,"input_ref");
            if(opt.topK){
                auto i=std::find(inputs.begin(),inputs.end(),ref);
                if(i!=inputs.end()){
                    contradictory|=(signs[i-inputs.begin()]=='1')!=(outcome=="success");
                    continue;
                }
            }
            inputs.push_back(ref);
            signs+=(outcome=="success"?'1':'0');
        }
        auto& l=layout(inputs);
        Binding base=l.base;
        base.neg.replace(l.rootEdge,signs.size(),signs);
        if(contradictory)base.value[l.index.at(top)]=0;
        set<string> fixed;
        auto& bc=path.at(0).at("bc_ref");
        if(!emptyRef(bc)) {
            for(auto& entry:g.at(bc.get<string>()).at("assignments")) {
                auto event=field(entry,"event_ref");
                auto it=l.index.find(event);
                if (it==l.index.end()) continue;
                fixed.insert(event);
                base.value[it->second]=booleanValue(entry.at("value"));
            }
        }
        Json info={{"key",key},{"id",s.at("id")},{"tree",s.at("tree_id")},{"position",s.at("sequence_no")}};
        for(auto& f:frequencies) if(l.index.count(f.first)) {
            require(f.first==inputs.front() && !fixed.count(f.first),"invalid frequency binding at "+key);
            info["initiating_frequency"]=f.second?Json(*f.second):Json(nullptr);
            if(opt.topK)info["initiator"]=f.first;
        }
        auto submit=[&](const Patch& patch) {
            vector<string> missing;
            Patch changes=defaults, updates=patch;
            for(auto& [k,x]:patch) changes[k]=x;
            for(auto& [k,x]:patch) if(affected.count(k)) for(auto& ref:affected.at(k))
                if(l.index.count(ref) && !fixed.count(ref) && !updates.count(ref))
                    updates[ref]=basic(ref,g.at(ref),changes);
            if(opt.draws && frequencies.count(inputs.front())){
                auto ps=g.at(inputs.front()).at("parameters");
                for(auto& p:ps)if(p.value("type_code",0)==16) {
                    const auto key=ccf::optionalRef(p,"parameter_ref");
                    if(changes.count(key))info["initiating_frequency"]=changes.at(key);
                }
            }
            info.erase("missing_parameters");
            if(!batch.planOnly) {
                if(opt.rsMean) info["rs_quantity"]=opt.rsFrequency?"frequency":"mean";
                for(auto& k:l.missing) if(!fixed.count(k) && (!updates.count(k) || updates.at(k)<0)) {
                    missing.push_back(k);
                    if(absent.count(k) && (g.at(k).at("model")=="tested" || g.at(k).at("model")=="repairable"))
                        info["missing_parameters"][k]=absent.at(k);
                }
            }
            Binding b;
            if (!batch.planOnly && (missing.empty() || batch.transform)) {
                b=base;
                for(auto& [k,x]:updates) {
                    auto it=l.index.find(k);
                    if (it!=l.index.end() && !fixed.count(k) && !defs.at(k).fixed)
                        b.value[it->second]=x;
                }
            }
            if(batch.transform || batch.gradient) {
                auto clamps=fixed;
                if(batch.gradient)for(auto& f:frequencies)clamps.insert(f.first);
                for(auto& [k,i]:l.index) if(defs.at(k).fixed) clamps.insert(k);
                batch.submit(l,std::move(b),info,missing,clamps,changes);
            } else batch.submit(l,std::move(b),info,missing);
        };
        if(samples.empty()) submit({});
        for(size_t i=0;i<samples.size();++i) {
            info["sample"]=i;
            submit(samples[i]);
        }
    }
};

// The audit and independent solver use separate projections of the same input.
struct RsReader : nlohmann::json_sax<Json> {
    bool keepCcf=false;
    bool withSolver=false;
    Json root;
    vector<std::string> keys;
    vector<Json*> stack;
    std::string pending;
    bool discard=false,readingParam=false;

    Json* next() {
        if(stack.empty()) return &root;
        auto* parent=stack.back();
        if (!parent || discard) { discard=false;return nullptr; }
        if (parent->is_array()) {
            parent->push_back(nullptr);
            return &parent->back();
        }
        return &(*parent)[pending];
    }
    template<class T> bool scalar(T&& v) {
        if(auto* dest=next()) *dest=std::forward<T>(v);
        return true;
    }
    bool null() override {return scalar(nullptr);}
    bool boolean(bool v) override {return scalar(v);}
    bool number_integer(number_integer_t v) override {return scalar(v);}
    bool number_unsigned(number_unsigned_t v) override {return scalar(v);}
    bool number_float(number_float_t v,const string_t&) override {return scalar(v);}
    bool string(string_t& v) override {return scalar(std::move(v));}
    bool binary(binary_t&) override {return false;}
    bool key(string_t& v) override {
        if(!stack.back()) return true;
        discard=false;
        if(stack.size()==1) {
            discard=v!="objects" && v!="top_event";
        } else if(stack.size()==2 && stack.back()==objects) {
            readingParam=starts(v,"param:");
            if(keepCcf && !withSolver) {
                discard=!(starts(v,"ccf_") || starts(v,"group:") || starts(v,"basic:") || starts(v,"param:"));
            } else {
                if(starts(v,"seq:")) keys.push_back(v);
                discard=(!keepCcf && (starts(v,"ccf_") || starts(v,"group:"))) || starts(v,"ft:") ||
                        starts(v,"et:") || starts(v,"function:");
            }
        } else {
            discard=v=="links" || (v=="rs" && !(stack.size()==3 && readingParam)) || v=="text" || v=="input_id";
        }
        if(!discard) {
            if(keepCcf && stack.back()->contains(v)) throw runtime_error("duplicate RS key "+v);
            pending=std::move(v);
        }
        return true;
    }
    Json* objects=nullptr;
    bool start_object(size_t) override {
        auto* node=next();
        if(node) {
            *node=Json::object();
            if(stack.size()==1 && pending=="objects") objects=node;
        }
        stack.push_back(node);return true;
    }
    bool start_array(size_t) override {
        auto* node=next();
        if(node) *node=Json::array();
        stack.push_back(node);return true;
    }
    bool end_object() override { stack.pop_back();return true; }
    bool end_array() override { stack.pop_back();return true; }
    bool parse_error(size_t pos,const string_t&,const nlohmann::detail::exception& e) override {
        throw runtime_error("invalid RS JSON at byte "+std::to_string(pos)+": "+e.what());
    }
};

inline void readRs(RsReader& reader,const Path& file,Profile* profile) {
    auto buf=readFile(file,profile);
    Watch timer(profile!=nullptr);
    require(Json::sax_parse(buf,&reader),"invalid RS JSON");
    require(reader.root.contains("objects") && reader.root.at("objects").is_object(),"expected RS objects");
    if(profile) profile->parse+=timer.ms();
}
} // namespace app
#include "rs_consequence.hpp"
namespace app {
inline void addRsObjects(Batch& batch,const Options& o,RsReader& reader) {
    auto& model=reader.root;
    auto& keys=reader.keys;
    auto& objects=model.at("objects");
    require(objects.is_object(),"expected RS objects");
    if(!o.consequence.empty()) keys={consequenceKey(objects,o.consequence)};
    else if(!o.sequences.empty()) keys=o.sequences;
    else if(model.contains("top_event") && !model.at("top_event").empty())
        keys={field(model.at("top_event"),"key")};
    require(!keys.empty(),"no RS sequences selected");
    RsModel rs(objects,o,batch);
    std::optional<ConsequenceBuilder> builder;
    for(auto& key:keys) {
        bool linked=starts(key,"consequence:");
        if(starts(key,"seq:") && objects.contains(key)) {
            auto& path=objects.at(key).at("path");
            if(path.is_array() && !path.empty())
                linked=starts(ccf::optionalRef(path.at(0),"input_ref"),"consequence:");
        }
        if(!linked) {rs.sequence(key);continue;}
        require(o.save.empty(),"cannot save linked RS targets in TNB2");
        if(!builder) builder.emplace(objects,o,batch,rs);
        builder->submit(key);
    }
    batch.mode="RS independent events, conditional on initiator, logical success";
}
inline void addRs(Batch& batch,const Options& o) {
    RsReader reader;
    readRs(reader,o.inputs.front(),batch.profile);
    addRsObjects(batch,o,reader);
}
} // namespace app
