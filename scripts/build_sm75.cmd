@echo off
setlocal
REM Optional overrides:
REM   set LLAMA_DIR=D:\path\to\llama.cpp
REM   set CUDA_ARCH=75-real
if "%LLAMA_DIR%"=="" set LLAMA_DIR=%cd%
if "%CUDA_ARCH%"=="" set CUDA_ARCH=75-real

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=
set NO_PROXY=*

cd /d "%LLAMA_DIR%"
if not exist build-sm75\build.ninja (
  cmake -B build-sm75 -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DGGML_CUDA=ON ^
    -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% ^
    -DGGML_CUDA_FA=ON ^
    -DGGML_CUDA_FA_ALL_QUANTS=OFF ^
    -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16" ^
    -DGGML_NATIVE=ON ^
    -DLLAMA_OPENSSL=OFF ^
    -DLLAMA_BUILD_TESTS=OFF ^
    -DLLAMA_BUILD_EXAMPLES=OFF ^
    -DLLAMA_BUILD_SERVER=ON ^
    -DGGML_BUILD_TESTS=OFF
  if errorlevel 1 exit /b 1
)
cmake --build build-sm75 --target llama-server -j 6
exit /b %errorlevel%
