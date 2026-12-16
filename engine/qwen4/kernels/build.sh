#!/bin/zsh
# Compile the engine's CUDA kernels to PTX with the clang that ships with Telluda.
# usage: kernels/build.sh [TELLUDA_DIR]   (default: $TELLUDA_DIR, else ~/ENV5/telluda)
set -e
T=${1:-${TELLUDA_DIR:-$HOME/ENV5/telluda}}
CL=(${TELLUDA_CLANG:-$T/toolchain/*/bin/clang++(N)})
[[ -x ${CL[1]} ]] || { print -u2 "clang++ with the NVPTX target not found under $T/toolchain (set TELLUDA_CLANG)"; exit 1 }
here=${0:A:h}
${CL[1]} -x cuda --cuda-device-only --cuda-gpu-arch=sm_61 -nocudainc -nocudalib -fms-extensions -O2 -w \
  -mllvm -inline-threshold=100000 -I$T/include -S $here/qwen4.cu -o $here/qwen4.ptx
print "wrote $here/qwen4.ptx"
