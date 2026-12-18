#ifndef TN_SOLVER_API_H
#define TN_SOLVER_API_H
#ifdef TN_BUILD_DLL
#define TN_PUBLIC __declspec(dllexport)
#else
#define TN_PUBLIC __declspec(dllimport)
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* UTF-8 JSON array of CLI arguments without the executable name.
   On return *response is either NULL or an owned NUL-terminated JSON object.
   Free every non-NULL response with tn_free, including error responses.
   0 success, 1 solver failure, 2 invalid request or partial results,
   -1 invalid output pointer or an internal failure without a response. */
TN_PUBLIC int __cdecl tn_run_json(const char* request,char** response);
TN_PUBLIC void __cdecl tn_free(char* response);
#ifdef __cplusplus
}
#endif
#endif
