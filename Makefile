all: esp/EFI/BOOT/BOOTX64.EFI

model.gguf: generate_gguf.py
	python3 generate_gguf.py

boot.o: src/boot.c
	clang -O2 -fno-builtin -mno-sse -mno-stack-arg-probe -target x86_64-unknown-windows -ffreestanding -fno-stack-protector -mno-red-zone -c src/boot.c -o boot.o

kernel.o: src/kernel.asm
	nasm -f win64 src/kernel.asm -o kernel.o

matmul_avx2.o: src/matmul_avx2.asm
	nasm -f win64 src/matmul_avx2.asm -o matmul_avx2.o

esp/EFI/BOOT/BOOTX64.EFI: boot.o kernel.o matmul_avx2.o model.gguf
	mkdir -p esp/EFI/BOOT
	cp model.gguf esp/MODEL.GGUF
	ld.lld -flavor link /subsystem:efi_application /entry:efi_main boot.o kernel.o matmul_avx2.o /out:esp/EFI/BOOT/BOOTX64.EFI
	ls -lh esp/EFI/BOOT/BOOTX64.EFI esp/MODEL.GGUF

clean:
	rm -f *.o esp/EFI/BOOT/BOOTX64.EFI esp/MODEL.GGUF

bench:
	bash tools/bench_all.sh

.PHONY: bench

OVMF_CODE ?= $(firstword $(wildcard /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd /usr/share/edk2/x64/OVMF_CODE.fd))

run: esp/EFI/BOOT/BOOTX64.EFI
	qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 512M -drive if=pflash,format=raw,readonly=on,file=$(OVMF_CODE) -drive format=raw,file=fat:rw:esp -serial stdio -display none

.PHONY: run
