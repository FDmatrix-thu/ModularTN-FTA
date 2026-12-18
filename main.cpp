#define NOMINMAX
#include <windows.h>
#include <delayimp.h>
#include <iostream>
#include <stdexcept>
#include <string>
namespace app {int cli(int,wchar_t**,void(*)(),double);}

static double processToMain() {
    FILETIME now{},created{},exit{},kernel{},user{};
    GetSystemTimePreciseAsFileTime(&now);
    if (!GetProcessTimes(GetCurrentProcess(),&created,&exit,&kernel,&user)) return -1;
    auto ticks=[](FILETIME t){return (static_cast<long long>(t.dwHighDateTime)<<32)+t.dwLowDateTime;};
    return (ticks(now)-ticks(created))/10000.;
}
static void loadParallelRuntime() {
    // The CLI imports oneTBB on first parallel work, not at process creation.
    static const bool ready=[] {
        std::wstring path(32768,L'\0');
        auto n=GetModuleFileNameW(nullptr,path.data(),DWORD(path.size()));
        if(!n || n>=path.size()) throw std::runtime_error("cannot resolve executable path");
        path.resize(n);
        path.resize(path.find_last_of(L"\\/")+1);
        path+=L"tbb12.dll";
        HMODULE lib=LoadLibraryExW(path.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!lib) throw std::runtime_error("cannot load tbb12.dll beside tn_solver.exe");
        auto hr=__HrLoadAllImportsForDll("tbb12.dll");
        FreeLibrary(lib);
        if(FAILED(hr)) throw std::runtime_error("cannot resolve oneTBB imports");
        return true;
    }();
    (void)ready;
}
int wmain(int argc,wchar_t** argv) {
    auto startup=processToMain();
    try {return app::cli(argc,argv,loadParallelRuntime,startup);}
    catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
