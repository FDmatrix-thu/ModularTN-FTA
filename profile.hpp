#pragma once
#include <chrono>

namespace tn {
using TimerClock = std::chrono::steady_clock;
inline double elapsedMs(TimerClock::time_point start) {
    return std::chrono::duration<double,std::milli>(TimerClock::now()-start).count();
}

// Per-plan elapsed work is accumulated separately from parallel wall time.
struct PlanTimes {
    double sgs=0, network=0, order=0, schedule=0, layout=0;
};
struct Profile {
    PlanTimes work;
    double read=0, parse=0, input=0, save=0;
    double loader=0, arena=0, planning=0, gpuInit=0, numeric=0;
    double report=0, serialize=0, output=0, release=0;
    bool parallelPlanning=false,parallelExecution=false;
};
struct Watch {
    TimerClock::time_point start;
    bool active;
    explicit Watch(bool enabled):active(enabled) { if(active) start=TimerClock::now(); }
    double ms() const {return active?elapsedMs(start):0;}
    double split() {
        if(!active) return 0;
        auto now=TimerClock::now();
        double value=std::chrono::duration<double,std::milli>(now-start).count();
        start=now;
        return value;
    }
};
} // namespace tn
