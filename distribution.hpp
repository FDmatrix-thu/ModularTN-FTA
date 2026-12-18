#pragma once
#include <functional>
#include <string>
namespace uqmath {
struct Distribution {
    std::function<double(double)> quantile;
    double retained=1;
    std::function<std::pair<double,double>()> moments;
};
Distribution make(const std::string& family, double a, double b, double lower, double upper);
double critical95(int df);
}
