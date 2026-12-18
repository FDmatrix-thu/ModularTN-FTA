#define TN_BUILD_DLL
#include "tn_api.h"
#include <string>
#include <cstring>
namespace app { int dispatch(const std::string&,std::string&,void(*)()); }

int __cdecl tn_run_json(const char* request,char** response) {
    if(!response) return -1;
    *response=nullptr;
    try {
        std::string bytes;
        int code=app::dispatch(request?request:"",bytes,nullptr);
        auto result=new char[bytes.size()+1];
        std::memcpy(result,bytes.c_str(),bytes.size()+1);
        *response=result;
        return code;
    } catch(...) {return -1;}
}
void __cdecl tn_free(char* response) { delete[] response; }
