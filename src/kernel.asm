bits 64
default rel

section .text
global init_cpu_avx2
global enable_1gb_hugepages_cr3
global read_cpu_cycles
global boot_smp_cores
global ap_boot_count

extern ap_worker_entry

init_cpu_avx2:
    mov rax, cr0
    and ax, 0xFFFB
    or  ax, 0x0002
    mov cr0, rax
    mov rax, cr4
    or  rax, (1 << 9) | (1 << 10) | (1 << 18)
    mov cr4, rax
    xor rcx, rcx
    xgetbv
    or  rax, 0x07
    xsetbv
    ret

enable_1gb_hugepages_cr3:
    push rdi
    lea rdi, [pml4_table]
    xor rax, rax
    mov rcx, 1536
    rep stosq

    lea rax, [pdpt_table]
    or  rax, 0x03
    mov [pml4_table], rax

    lea rdi, [pdpt_table]
    mov rax, 0x83
    mov rcx, 64
.loop_gb:
    mov [rdi], rax
    add rax, 0x40000000
    add rdi, 8
    dec rcx
    jnz .loop_gb

    lea rax, [pml4_table]
    mov cr3, rax
    pop rdi
    ret

read_cpu_cycles:
    rdtsc
    shl rdx, 32
    or  rax, rdx
    ret

boot_smp_cores:
    push rbx
    push rsi
    push rdi
    push r12
    push r13

    mov dword [ap_boot_count], 0

    lea rax, [pml4_table]
    mov [abs 0x7FF0], rax
    lea rax, [ap_long_mode_entry]
    mov [abs 0x7FF8], rax

    lea rsi, [trampoline_start]
    mov rdi, 0x8000
    mov rcx, trampoline_end - trampoline_start
    rep movsb

    mov ecx, 0x1B
    rdmsr
    bt eax, 10
    jc .use_x2apic

    mov rdi, 0xFEE00000
    mov eax, [rdi + 0x20]
    shr eax, 24
    mov r12d, eax

    xor ebx, ebx
.xapic_loop:
    cmp ebx, 4
    jge .wait_for_aps
    cmp ebx, r12d
    je .xapic_next

    mov eax, ebx
    shl eax, 24
    mov [rdi + 0x310], eax
    mov dword [rdi + 0x300], 0x00004500
    mov rcx, 100000
.d1:
    pause
    dec rcx
    jnz .d1

    mov eax, ebx
    shl eax, 24
    mov [rdi + 0x310], eax
    mov dword [rdi + 0x300], 0x00004608
    mov rcx, 200000
.d2:
    pause
    dec rcx
    jnz .d2

    mov eax, ebx
    shl eax, 24
    mov [rdi + 0x310], eax
    mov dword [rdi + 0x300], 0x00004608

.xapic_next:
    inc ebx
    jmp .xapic_loop

.use_x2apic:
    mov ecx, 0x802
    rdmsr
    mov r12d, eax

    xor ebx, ebx
.x2apic_loop:
    cmp ebx, 4
    jge .wait_for_aps
    cmp ebx, r12d
    je .x2apic_next

    mov edx, ebx
    mov eax, 0x00004500
    mov ecx, 0x830
    wrmsr
    mov rcx, 100000
.d3:
    pause
    dec rcx
    jnz .d3

    mov edx, ebx
    mov eax, 0x00004608
    mov ecx, 0x830
    wrmsr
    mov rcx, 200000
.d4:
    pause
    dec rcx
    jnz .d4

    mov edx, ebx
    mov eax, 0x00004608
    mov ecx, 0x830
    wrmsr

.x2apic_next:
    inc ebx
    jmp .x2apic_loop

.wait_for_aps:
    mov rcx, 50000000
.wait_spin:
    mov eax, [ap_boot_count]
    cmp eax, 3
    jge .done_wait
    pause
    dec rcx
    jnz .wait_spin

.done_wait:
    cli
    mov eax, [ap_boot_count]
    inc eax

    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

ap_long_mode_entry:
    cli
    mov eax, 1
    lock xadd [ap_boot_count], eax
    inc eax
    mov rbx, rax

    shl rax, 14
    lea rsp, [ap_stacks + rax]

    call init_cpu_avx2

    mov rcx, rbx
    sub rsp, 32
    call ap_worker_entry
.halt:
    hlt
    jmp .halt

align 16
trampoline_start:
bits 16
    cli
    xor ax, ax
    mov ds, ax
    mov es, ax
    mov ss, ax

    lgdt [0x8000 + (gdt_desc - trampoline_start)]

    mov eax, cr0
    or eax, 1
    mov cr0, eax

    jmp dword 0x08:(0x8000 + (pmode_entry - trampoline_start))

bits 32
pmode_entry:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax

    mov eax, cr4
    or eax, (1 << 5) | (1 << 9) | (1 << 10)
    mov cr4, eax

    mov eax, [0x7FF0]
    mov cr3, eax

    mov ecx, 0xC0000080
    rdmsr
    or eax, (1 << 8)
    wrmsr

    mov eax, cr0
    or eax, (1 << 31) | (1 << 1)
    mov cr0, eax

    jmp 0x18:(0x8000 + (lmode_tramp - trampoline_start))

bits 64
lmode_tramp:
    mov rax, [abs 0x7FF8]
    jmp rax

align 8
gdt_table:
    dq 0x0000000000000000
    dq 0x00CF9A000000FFFF
    dq 0x00CF92000000FFFF
    dq 0x00AF9A000000FFFF
gdt_desc:
    dw gdt_desc - gdt_table - 1
    dd 0x8000 + (gdt_table - trampoline_start)
trampoline_end:

section .data
align 8
ap_boot_count:
    dd 0

section .bss
align 4096
pml4_table:
    resb 4096
pdpt_table:
    resb 4096
ap_stacks:
    resb 65536
