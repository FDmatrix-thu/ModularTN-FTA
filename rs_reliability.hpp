#pragma once
#include "rs_parameters.hpp"

namespace app::ccf {
// RiskSpectrum Analysis Tools Theory Manual 3.4.2, pp. 5-9.
// A missing optional slot differs from an explicitly supplied zero.
struct Reliability {
    double q=0,rate=0,repair=0,interval=0,mission=0;
    vector<double> first;
};

inline string missingBasis(const string& model,const vector<Parameter>& ps) {
    if(model=="probability") return findParam(ps,"q")?"":"q";
    if(!findParam(ps,"rate")) return "rate";
    if(model=="repairable" && !findParam(ps,"mttr")) return "mttr";
    if(model=="tested" && !findParam(ps,"test_interval")) return "test_interval";
    if(model=="mission_time" && !findParam(ps,"mission_time")) return "mission_time";
    return "";
}
inline Reliability resolveBasis(const string& model,const vector<Parameter>& ps,
                                const Patch& patch,const string& key) {
    auto missing=missingBasis(model,ps);
    require(missing.empty(),"missing "+model+" "+missing+" at "+key);
    Reliability r;
    for(auto& p:ps) if(p.present() && p.code<43) {
        double v=number(p,patch);
        require(std::isfinite(v) && v>=0,"invalid "+p.kind+" at "+key);
        if(p.kind=="q") r.q=probability(v);
        else if(p.kind=="rate" && model!="probability") r.rate=v;
        else if(p.kind=="mttr" && (model=="tested" || model=="repairable")) r.repair=v;
        else if(p.kind=="test_interval" && model=="tested") r.interval=v;
        else if(p.kind=="time_to_first_test" && model=="tested") r.first.push_back(v);
        else if(p.kind=="mission_time" && model=="mission_time") r.mission=v;
        else throw runtime_error("unexpected "+p.kind+" for "+model+" at "+key);
    }
    if(model=="repairable") require(r.repair>0,"repairable requires positive mttr at "+key);
    if(model=="tested") {
        require(r.interval>0,"tested requires positive test_interval at "+key);
        require(r.repair<=r.interval,"tested mttr exceeds test_interval at "+key);
    }
    return r;
}

// Mean of 1-exp(-lambda*t) over one cycle. Avoid subtracting near-equal values.
inline double cycleMean(double x) {
    if(x<1e-3) return x*(0.5+x*(-1./6+x*(1./24+x*(-1./120+x/720))));
    return 1+std::expm1(-x)/x;
}
inline double unavailability(const Reliability& r,const string& model,const Options& opt,const string& key) {
    const double t=opt.hours.value_or(0);
    auto demand=[&](double age){return r.q+(1-r.q)*(-std::expm1(-r.rate*age));};
    if(model=="probability") return r.q;
    if(model=="mission_time") return probability(opt.additiveDemand ?
        r.q-std::expm1(-r.rate*r.mission) : demand(r.mission));
    if(model=="non_repairable") {
        require(!opt.rsMean || opt.rsFrequency,"non_repairable has no long-term mean at "+key+" (use --hours)");
        return probability(demand(t));
    }
    if(model=="repairable") {
        const double x=r.rate*r.repair;
        const double steady=x<=1?x/(1+x):1/(1+1/x);
        if(opt.rsMean) return steady;
        if(t==0) return r.q;
        const double z=r.rate*t+t/r.repair;
        return probability(r.q*std::exp(-z)+steady*(-std::expm1(-z)));
    }
    require(model=="tested","unsupported RS reliability model "+model+" at "+key);
    const double ti=r.interval, end=demand(ti);
    if(opt.rsMean) {
        // Eq. 15 includes the RS repair contribution, not a trapezoidal average.
        require(!opt.additiveDemand || !r.repair || !r.q,"additive diagnostic undefined with tested q and repair at "+key);
        double mean=r.q+(opt.additiveDemand?1:1-r.q)*cycleMean(r.rate*ti)+end*(r.repair/ti);
        require(mean<=1,"tested mean exceeds one at "+key+" (check q, rate, mttr and interval)");
        return mean;
    }
    if(t==0) return r.q;
    double age=t;
    bool tested=false;
    auto visit=[&](double tf) {
        // A zero offset starts the regular schedule at t=0.
        if(tf==0) tf=ti;
        if(t<tf) return;
        tested=true;
        double elapsed=t-tf;
        double lag=std::fmod(elapsed,ti);
        // Decimal inputs such as 0.3/0.1 can leave a remainder near TI.
        double tol=4*std::numeric_limits<double>::epsilon()*t;
        if(tol<ti/2 && (lag<=tol || ti-lag<=tol)) lag=0;
        age=std::min(age,lag);
    };
    if(r.first.empty()) visit(ti);
    for(double tf:r.first) visit(tf);
    if(!tested) return probability(demand(t));
    if(age==0) return end; // eq. 12, value at the test itself
    double current=demand(age);
    if(age<r.repair && r.repair-age>4*std::numeric_limits<double>::epsilon()*t)
        current=end+(1-end)*current;
    return probability(current);
}
} // namespace app::ccf
