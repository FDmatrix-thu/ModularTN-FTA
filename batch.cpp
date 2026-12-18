#include "decoder.hpp"
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

namespace {
using namespace tn;
void batch(int argc,char** argv) {
    Settings s;
    Workload data=Decoder{}.read(s);
    if(argc>1) s.mode=argv[1];
    if(argc>2) s.minWidth=std::stoi(argv[2]);
    if(argc>3) s.minBatch=std::stoi(argv[3]);
    if(argc>4) s.threads=std::stoi(argv[4]);
    if(argc>5) s.rounds=std::stoi(argv[5]);
    if(argc>6) s.workspaceMB=std::stoi(argv[6]);
    auto out=solve(data,s);
    std::cout<<std::setprecision(17)<<out.compileMs<<"\n";
    for (const auto& p:out.stats)
        std::cout<<p.modules<<" "<<p.width<<" "<<p.maxNetwork<<" "<<p.states<<"\n";
    for(double ms:out.times) std::cout<<ms<<"\n";
    for(double x:out.result) std::cout<<x<<"\n";
    if (argc>1) {
        std::cout<<out.initMs<<" "<<out.gpuJobs<<" "<<out.launches<<" "<<out.tiles<<" "<<out.resident<<"\n";
        std::cout<<out.deviceName<<"\n"<<out.reason<<"\n";
    }
}
}
int main(int argc,char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
#endif
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    static char inputBuffer[65536];
    std::setvbuf(stdin,inputBuffer,_IOFBF,sizeof(inputBuffer));
    try {batch(argc,argv);return 0;}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

