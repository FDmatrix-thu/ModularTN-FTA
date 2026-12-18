# Third-party components

The top-level MIT license covers original project code. Third-party components retain their own license terms.

| Component | Location | License and attribution |
| --- | --- | --- |
| nlohmann/json 3.11.3 | vendor/json.hpp | MIT, Niels Lohmann. See vendor/LICENSE.MIT and all notices inside the single header, including the notices for embedded components. |
| TinyXML-2 11.0.0 | vendor/tinyxml2.cpp and vendor/tinyxml2.h | zlib, Lee Thomason and contributors. Full license in the source headers. |

The Windows build uses externally supplied oneTBB (Apache-2.0), Boost.Math headers (Boost Software License 1.0), the Windows SDK and the MSVC runtime. The optional GPU backend uses the local OpenCL runtime and device driver. No third-party runtime binaries are distributed here. Preserve the applicable notices if redistributing a binary build.
