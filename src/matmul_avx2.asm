bits 64
default rel

section .text
global dot_product_quant_avx2
global matvec_rows_avx2
global vec_copy_256_avx2

; void vec_copy_256_avx2(int16_t* dst, const int16_t* src)
vec_copy_256_avx2:
    xor eax, eax
.loop:
    vmovdqa ymm0, [rdx + rax]
    vmovdqa ymm1, [rdx + rax + 32]
    vmovdqa [rcx + rax], ymm0
    vmovdqa [rcx + rax + 32], ymm1
    add rax, 64
    cmp rax, 512
    jb .loop
    vzeroupper
    ret

; int32_t dot_product_quant_avx2(const int16_t* a, const int16_t* b, uint64_t count)
dot_product_quant_avx2:
    vpxor ymm0, ymm0, ymm0
    shr r8, 4
    jz .done
.loop:
    vmovdqu ymm1, [rcx]
    vmovdqu ymm2, [rdx]
    vpmaddwd ymm1, ymm1, ymm2
    vpaddd ymm0, ymm0, ymm1
    add rcx, 32
    add rdx, 32
    dec r8
    jnz .loop

    vextracti128 xmm1, ymm0, 1
    vpaddd xmm0, xmm0, xmm1
    vphaddd xmm0, xmm0, xmm0
    vphaddd xmm0, xmm0, xmm0
    vmovd eax, xmm0
    vzeroupper
    ret
.done:
    xor eax, eax
    vzeroupper
    ret

; void matvec_rows_avx2(int16_t* out, const int16_t* w, const int16_t* x, uint64_t r_start, uint64_t r_end)
matvec_rows_avx2:
    push rdi
    push rsi
    push rbx
    sub rsp, 32
    vmovdqu [rsp], xmm6
    vmovdqu [rsp + 16], xmm7

    mov rax, [rsp + 96]
    sub rax, r9
    jle .exit

    lea rdi, [rcx + r9 * 2]
    mov rsi, r9
    shl rsi, 9
    add rsi, rdx
    mov rbx, r8

    mov r10, rax
    shr r10, 2
    jz .rem_setup

.loop4:
    vpxor ymm4, ymm4, ymm4
    vpxor ymm5, ymm5, ymm5
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7

    xor r11, r11
.inner4:
    vmovdqa ymm0, [rbx + r11]
    vmovdqa ymm1, [rbx + r11 + 32]

    vpmaddwd ymm2, ymm0, [rsi + r11]
    vpmaddwd ymm3, ymm1, [rsi + r11 + 32]
    vpaddd ymm2, ymm2, ymm3
    vpaddd ymm4, ymm4, ymm2

    vpmaddwd ymm2, ymm0, [rsi + r11 + 512]
    vpmaddwd ymm3, ymm1, [rsi + r11 + 544]
    vpaddd ymm2, ymm2, ymm3
    vpaddd ymm5, ymm5, ymm2

    vpmaddwd ymm2, ymm0, [rsi + r11 + 1024]
    vpmaddwd ymm3, ymm1, [rsi + r11 + 1056]
    vpaddd ymm2, ymm2, ymm3
    vpaddd ymm6, ymm6, ymm2

    vpmaddwd ymm2, ymm0, [rsi + r11 + 1536]
    vpmaddwd ymm3, ymm1, [rsi + r11 + 1568]
    vpaddd ymm2, ymm2, ymm3
    vpaddd ymm7, ymm7, ymm2

    add r11, 64
    cmp r11, 512
    jb .inner4

    vphaddd ymm4, ymm4, ymm5
    vphaddd ymm6, ymm6, ymm7
    vphaddd ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd xmm4, xmm4, xmm5
    vpsrad xmm4, xmm4, 8
    vpackssdw xmm4, xmm4, xmm4
    vmovq [rdi], xmm4

    add rsi, 2048
    add rdi, 8
    dec r10
    jnz .loop4

.rem_setup:
    and rax, 3
    jz .exit

.loop1:
    vpxor ymm4, ymm4, ymm4
    xor r11, r11
.inner1:
    vmovdqa ymm0, [rbx + r11]
    vmovdqa ymm1, [rbx + r11 + 32]
    vpmaddwd ymm2, ymm0, [rsi + r11]
    vpmaddwd ymm3, ymm1, [rsi + r11 + 32]
    vpaddd ymm2, ymm2, ymm3
    vpaddd ymm4, ymm4, ymm2
    add r11, 64
    cmp r11, 512
    jb .inner1

    vextracti128 xmm5, ymm4, 1
    vpaddd xmm4, xmm4, xmm5
    vphaddd xmm4, xmm4, xmm4
    vphaddd xmm4, xmm4, xmm4
    vmovd ecx, xmm4
    sar ecx, 8
    mov [rdi], cx

    add rsi, 512
    add rdi, 2
    dec rax
    jnz .loop1

.exit:
    vzeroupper
    vmovdqu xmm6, [rsp]
    vmovdqu xmm7, [rsp + 16]
    add rsp, 32
    pop rbx
    pop rsi
    pop rdi
    ret
