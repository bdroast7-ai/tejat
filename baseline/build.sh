#!/bin/bash
# Builds the Linux baseline and generates its model file. Needs clang, nasm, python3.
set -e
cd "$(dirname "$0")/.."
mkdir -p baseline/build baseline/out
python3 baseline/extract.py
nasm -f elf64 src/matmul_avx2.asm -o baseline/build/matmul_avx2.o
clang -O2 -fno-builtin -mno-sse -fno-stack-protector -mno-red-zone -Wall -Wno-unused-function -Wno-unused-variable \
  -c baseline/harness.c -o baseline/build/harness.o
clang baseline/build/harness.o baseline/build/matmul_avx2.o -o baseline/build/baseline -pthread -Wl,-z,noexecstack
( cd baseline/build && python3 ../../generate_gguf.py )
ls -l baseline/build/baseline baseline/build/model.gguf
