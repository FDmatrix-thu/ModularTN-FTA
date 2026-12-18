@echo off
setlocal
pushd "%~dp0" || exit /b 1
if "%~1"=="" (
    echo Supply the path to the directory containing the extracted oneTBB NuGet packages.
    exit /b 2
) else (
    set "PKG=%~1"
)
set "DEV=%PKG%\inteltbb.devel.win.2022.3.0.380\build\native"
set "TBB=%PKG%\inteltbb.redist.win.2022.3.0.380\runtimes\win-x64\native\tbb12.dll"
if not exist "%DEV%\win-x64\tbb12.lib" exit /b 2
if not exist "%TBB%" exit /b 2
if not defined VSCMD_VER call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
if not defined BOOST_ROOT set "BOOST_ROOT=C:\msys64\mingw64\include"
if not exist "%BOOST_ROOT%\boost\math\distributions\beta.hpp" (
    echo Set BOOST_ROOT to a directory containing Boost headers.
    exit /b 2
)
set "INCLUDE=%INCLUDE%;%BOOST_ROOT%"
if not exist bin mkdir bin
cl /nologo /O2 /MD /std:c++17 /utf-8 /EHsc /I"%DEV%\include" batch.cpp "%DEV%\win-x64\tbb12.lib" /Fo:bin\batch.obj /Fe:bin\tn_batch.exe
if errorlevel 1 exit /b 1
cl /nologo /O2 /MD /std:c++17 /utf-8 /EHsc /bigobj /I"%DEV%\include" /c solver.cpp distribution.cpp main.cpp tn_api.cpp vendor\tinyxml2.cpp /Fo:bin\
if errorlevel 1 exit /b 1
link /nologo /out:bin\tn_solver.exe bin\main.obj bin\solver.obj bin\distribution.obj bin\tinyxml2.obj "%DEV%\win-x64\tbb12.lib" delayimp.lib /delayload:tbb12.dll
if errorlevel 1 exit /b 1
link /nologo /dll /out:bin\tn_solver.dll /implib:bin\tn_solver.lib bin\tn_api.obj bin\solver.obj bin\distribution.obj bin\tinyxml2.obj "%DEV%\win-x64\tbb12.lib"
if errorlevel 1 exit /b 1
cl /nologo /O2 /MD /std:c++17 /utf-8 /EHsc dll_example.cpp bin\tn_solver.lib /Fo:bin\dll_example.obj /Fe:bin\dll_example.exe
if errorlevel 1 exit /b 1
copy /y "%TBB%" "bin\tbb12.dll" >nul
if errorlevel 1 exit /b 1
popd

