#include "distribution.hpp"
#include <boost/math/distributions/beta.hpp>
#include <boost/math/distributions/gamma.hpp>
#include <boost/math/distributions/normal.hpp>
#include <boost/math/distributions/lognormal.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <cmath>
#include <stdexcept>
namespace uqmath {
using namespace boost::math;
// Use the survival function in the right tail to avoid subtracting two rounded ones.
template<class D> Distribution bounded(D d,double lo,double hi) {
    const bool right=cdf(d,lo)>0.5;
    auto F=[&](double x){return right?cdf(complement(d,x)):cdf(d,x);};
    double l=F(lo),r=std::isinf(hi)?(right?0.:1.):F(hi);
    double mass=std::abs(r-l);
    if(!(mass>0)) throw std::runtime_error("distribution has no representable mass in bounds");
    return {[=](double u) {
        double p=l+(r-l)*u;
        if(p<=0 || p>=1) throw std::runtime_error("distribution tail exceeds numerical precision");
        return right?quantile(complement(d,p)):quantile(d,p);
    },mass};
}
Distribution make(const std::string& f,double a,double b,double lo,double hi) {
    if(f=="fixed" || ((f=="normal" && b==0) || (f=="lognormal" && b==1 && a>0))) {
        if(a<lo || a>hi) throw std::runtime_error("fixed value outside bounds");
        return {[a](double){return a;},1,[a]{return std::make_pair(a,a*a);}};
    }
    if(f=="uniform" && b>a) {
        double l=std::max(a,lo),r=std::min(b,hi);
        if(r>l)return {[=](double u){return l+(r-l)*u;},(r-l)/(b-a),[=]{
            return std::make_pair((l+r)/2,(l*l+l*r+r*r)/3);
        }};
    }
    Distribution d;
    if(f=="normal" && b>0)d=bounded(normal_distribution<double>(a,b),lo,hi);
    else if(f=="lognormal" && a>0 && b>1)
        d=bounded(lognormal_distribution<double>(std::log(a),std::log(b)/1.6448536269514722),lo,hi);
    else if(f=="gamma" && a>0 && b>0)d=bounded(gamma_distribution<double>(a,b),lo,hi);
    else if(f=="beta" && a>0 && b>0 && lo<1)d=bounded(beta_distribution<double>(a,b),lo,std::min(hi,1.));
    else throw std::runtime_error("invalid parameters or bounds for "+f);
    double mass=d.retained;
    d.moments=[=] {
        if(f=="normal"){
            normal_distribution<double> standard;
            double l=(lo-a)/b,r=(hi-a)/b;
            double pl=pdf(standard,l),pr=pdf(standard,r);
            double m=a+b*(pl-pr)/mass;
            return std::make_pair(m,a*a+2*a*(m-a)+b*b*(1+(l*pl-r*pr)/mass));
        }
        auto raw=[&](int k){
            if(f=="beta"){
                double scale=a/(a+b);
                if(k==2)scale*=(a+1)/(a+b+1);
                return scale*bounded(beta_distribution<double>(a+k,b),lo,std::min(hi,1.)).retained/mass;
            }
            if(f=="gamma"){
                double scale=a*b;
                if(k==2)scale*=(a+1)*b;
                return scale*bounded(gamma_distribution<double>(a+k,b),lo,hi).retained/mass;
            }
            double s=std::log(b)/1.6448536269514722,mu=std::log(a);
            return std::exp(k*mu+.5*k*k*s*s)*
                bounded(lognormal_distribution<double>(mu+k*s*s,s),lo,hi).retained/mass;
        };
        return std::make_pair(raw(1),raw(2));
    };
    return d;
}
double critical95(int df) {return quantile(students_t_distribution<double>(df),0.975);}
}
