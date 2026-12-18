# ModularTN-FTA

A Windows x64 C++17 research engine for static fault tree quantification, Birnbaum importance and uncertainty propagation. The solver preserves repeated event identities, checks module boundaries and plans tensor contractions within modules. Its CLI and DLL share the numerical engine.

## Build

1. Install Visual Studio 2022 with Desktop development with C++, the Windows SDK and MSVC x64 tools. The supplied build uses the Community installation path unless run inside an x64 Native Tools Command Prompt.
2. Set BOOST_ROOT to the directory containing boost/math/distributions/beta.hpp. Only Boost headers are needed.
3. Extract the Intel oneTBB NuGet packages inteltbb.devel.win and inteltbb.redist.win, both version 2022.3.0.380, into a common directory. Keep the versioned folder names used by build.bat. For example, with NuGet CLI in a Windows command prompt, run

```bat
nuget install inteltbb.devel.win -Version 2022.3.0.380 -OutputDirectory packages
nuget install inteltbb.redist.win -Version 2022.3.0.380 -OutputDirectory packages
build.bat "%CD%\packages"
```

Keep tbb12.dll alongside the executable. The CPU path works without a GPU. GPU use requires an OpenCL runtime with a compatible double-precision device.

## Try the examples

```bat
bin\tn_solver.exe sample_tree.xml --threads 1
bin\tn_solver.exe sample_tree.xml --threads 1 --importance
bin\tn_solver.exe sample_tree.xml --threads 1 --uncertainty sample_uncertainty.json
bin\tn_solver.exe --help
```

The first example models (X AND Y) OR (X AND Z). The two occurrences of X refer to one event. With independent probabilities 0.1, 0.2 and 0.3 the top probability is 0.044. The Birnbaum slopes for X, Y and Z are 0.44, 0.07 and 0.08. Run `python smoke_test.py` to check these values. Python 3 is only needed for this optional test.

## Source guide

| Files | Purpose |
| --- | --- |
| main.cpp, solver.cpp, frontend.hpp, xml_input.hpp | Command line, model input and job preparation |
| plan.hpp, engine.hpp, reuse.hpp | Module graph, contraction planning, execution and reuse |
| ccf_*.hpp | Common-cause representations and validation |
| importance.hpp | Module-level reverse differentiation and endpoint propagation |
| uncertainty.hpp, distribution.cpp, gpu.hpp | Sampling, probability distributions and optional device execution |
| tn_api.h, tn_api.cpp, dll_example.cpp | C interface and ownership example |

Use one thread when checking the example. The default thread count depends on the host. Exact summation uses floating-point arithmetic, and dense intermediate factors can exceed the planner limits. Inspect job statuses and resource diagnostics before interpreting results.

This repository distributes the application source and synthetic examples. It excludes plant models, proprietary input exports, external solvers and experimental instrumentation for alternative memory schedules. Use the exact Git commit when citing a build. This is research software without qualification for operational safety decisions.

## License

Original code is distributed under the MIT license. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY.md).
