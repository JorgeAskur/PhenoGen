@echo off
rem Build PhenoParse's ProcMaize C API DLL with MSVC (G69 render copy: arc engine + sheath at the node; not the frozen engine).
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
pushd "%~dp0"
if not exist build mkdir build
cl /nologo /LD /O2 /EHsc /std:c++17 /MT /D_USE_MATH_DEFINES /DMAIZE_C_API_BUILD /I. maize_c_api.cpp Maize.cpp Descriptor.cpp vect3d.cpp tinyxml2.cpp /Fobuild\ /Fe:build\%1 || (popd & exit /b 1)
popd
