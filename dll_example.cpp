// From an x64 VS developer shell in tensor_network:
// cl /EHsc /std:c++17 /utf-8 dll_example.cpp bin\tn_solver.lib /Fe:bin\dll_example.exe
#include "tn_api.h"
#include <cstdio>

int main() {
    const char* args=R"(["sample_tree.xml","--threads","1","--profile"])";
    char* response=nullptr;
    int code=tn_run_json(args,&response);
    if(response) {
        std::puts(response);
        tn_free(response);
    }
    return code;
}
