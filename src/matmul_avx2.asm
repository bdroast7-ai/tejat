bits 64
default rel

section .text
global dot_product_quant_avx2
global matvec_rows_avx2
global vec_copy_256_avx2
global matvec_q8_0_avx2
global dequant_q8_0_row_avx2
global vec_add_f32_avx2
global rmsnorm_f32_avx2
global rope_init_tables_avx2
global rope_f32_avx2
global attn_head_f32_avx2
global swiglu_mul_f32_avx2
global argmax_f32_avx2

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

; void matvec_q8_0_avx2(float *out, const void *w_q8_0, const float *x,
;                       uint64_t n_blocks, uint64_t r_start, uint64_t r_end)
; Microsoft x64 ABI:
;   rcx = out
;   rdx = w_q8_0
;   r8  = x
;   r9  = n_blocks
;   [rsp + 40] (on entry) = r_start
;   [rsp + 48] (on entry) = r_end
matvec_q8_0_avx2:
    push rbx
    push rsi
    push rdi
    push r12
    push r13

    mov rax, [rsp + 80]
    mov rbx, [rsp + 88]
    sub rbx, rax
    jle .done

    imul r10, r9, 34
    mov rsi, rax
    imul rsi, r10
    add rsi, rdx
    lea rdi, [rcx + rax * 4]

.row_loop:
    vxorps ymm0, ymm0, ymm0
    mov r12, r8
    mov r13, r9

.block_loop:
    movzx eax, word [rsi]
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
    vbroadcastss ymm1, xmm1

    vxorps ymm4, ymm4, ymm4

    vpmovsxbd ymm2, qword [rsi + 2]
    vcvtdq2ps ymm2, ymm2
    vfmadd231ps ymm4, ymm2, [r12]

    vpmovsxbd ymm3, qword [rsi + 10]
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm4, ymm3, [r12 + 32]

    vpmovsxbd ymm2, qword [rsi + 18]
    vcvtdq2ps ymm2, ymm2
    vfmadd231ps ymm4, ymm2, [r12 + 64]

    vpmovsxbd ymm3, qword [rsi + 26]
    vcvtdq2ps ymm3, ymm3
    vfmadd231ps ymm4, ymm3, [r12 + 96]

    vfmadd231ps ymm0, ymm4, ymm1

    add rsi, 34
    add r12, 128
    dec r13
    jnz .block_loop

    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss [rdi], xmm0

    add rdi, 4
    dec rbx
    jnz .row_loop

.done:
    vzeroupper
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

section .rodata
align 16
c_one:        dd 1.0
c_half:       dd 0.5
c_neg_one:    dd -1.0
c_inv_ln2:    dd 1.44269504
c_ln2_hi:     dd 0.693145752
c_ln2_lo:     dd 1.42860677e-6
c_exp_min:    dd -87.0
c_exp_max:    dd 88.0
c_exp_c2:     dd 0.5
c_exp_c3:     dd 0.16666667
c_exp_c4:     dd 0.041666668
c_exp_c5:     dd 0.0083333338
c_exp_c6:     dd 0.0013888889
c_two_pi:     dd 6.28318531
c_inv_two_pi: dd 0.159154943
c_pi:         dd 3.14159265
c_neg_pi:     dd -3.14159265
c_sin_c3:     dd -0.16666667
c_sin_c5:     dd 0.0083333338
c_sin_c7:     dd -0.0001984127
c_sin_c9:     dd 2.7557319e-6
c_cos_c2:     dd -0.5
c_cos_c4:     dd 0.041666668
c_cos_c6:     dd -0.0013888889
c_cos_c8:     dd 2.4801587e-5
c_ln_c1:      dd 0.99999642
c_ln_c2:      dd -0.49987412
c_ln_c3:      dd 0.33179903
c_ln_c4:      dd -0.24073381
c_ln_c5:      dd 0.16765407
c_ln_c6:      dd -0.09532939
c_ln_c7:      dd 0.03608849
c_ln_c8:      dd -0.00645354

section .text

; Internal helper: scalar expf(xmm0) -> xmm0 (clobbers xmm1, xmm2, eax)
exp_f32_scalar:
    vmaxss xmm0, xmm0, [c_exp_min]
    vminss xmm0, xmm0, [c_exp_max]
    vmulss xmm1, xmm0, [c_inv_ln2]
    vroundss xmm1, xmm1, xmm1, 0
    vcvtss2si eax, xmm1
    vfnmadd231ss xmm0, xmm1, [c_ln2_hi]
    vfnmadd231ss xmm0, xmm1, [c_ln2_lo]
    vmovss xmm2, [c_exp_c6]
    vfmadd213ss xmm2, xmm0, [c_exp_c5]
    vfmadd213ss xmm2, xmm0, [c_exp_c4]
    vfmadd213ss xmm2, xmm0, [c_exp_c3]
    vfmadd213ss xmm2, xmm0, [c_exp_c2]
    vfmadd213ss xmm2, xmm0, [c_one]
    vfmadd213ss xmm2, xmm0, [c_one]
    add eax, 127
    shl eax, 23
    vmovd xmm1, eax
    vmulss xmm0, xmm2, xmm1
    ret

; void dequant_q8_0_row_avx2(float *dst, const void *w_q8_0, uint64_t n_blocks, uint64_t row)
dequant_q8_0_row_avx2:
    push rsi
    push rdi
    imul rax, r8, 34
    imul rax, r9
    lea rsi, [rdx + rax]
    mov rdi, rcx
    test r8, r8
    jz .done
.blk:
    movzx eax, word [rsi]
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
    vbroadcastss ymm1, xmm1

    vpmovsxbd ymm0, qword [rsi + 2]
    vcvtdq2ps ymm0, ymm0
    vmulps ymm0, ymm0, ymm1
    vmovups [rdi], ymm0

    vpmovsxbd ymm0, qword [rsi + 10]
    vcvtdq2ps ymm0, ymm0
    vmulps ymm0, ymm0, ymm1
    vmovups [rdi + 32], ymm0

    vpmovsxbd ymm0, qword [rsi + 18]
    vcvtdq2ps ymm0, ymm0
    vmulps ymm0, ymm0, ymm1
    vmovups [rdi + 64], ymm0

    vpmovsxbd ymm0, qword [rsi + 26]
    vcvtdq2ps ymm0, ymm0
    vmulps ymm0, ymm0, ymm1
    vmovups [rdi + 96], ymm0

    add rsi, 34
    add rdi, 128
    dec r8
    jnz .blk
.done:
    vzeroupper
    pop rdi
    pop rsi
    ret

; void vec_add_f32_avx2(float *dst, const float *src, uint64_t count)
vec_add_f32_avx2:
    mov rax, r8
    shr rax, 3
    jz .tail
.vloop:
    vmovups ymm0, [rcx]
    vaddps ymm0, ymm0, [rdx]
    vmovups [rcx], ymm0
    add rcx, 32
    add rdx, 32
    dec rax
    jnz .vloop
.tail:
    and r8, 7
    jz .done
.sloop:
    vmovss xmm0, [rcx]
    vaddss xmm0, xmm0, [rdx]
    vmovss [rcx], xmm0
    add rcx, 4
    add rdx, 4
    dec r8
    jnz .sloop
.done:
    vzeroupper
    ret

; void rmsnorm_f32_avx2(float *out, const float *x, const float *w, uint64_t dim, uint32_t eps_bits)
rmsnorm_f32_avx2:
    mov eax, [rsp + 40]
    vmovd xmm3, eax             ; eps

    vxorps ymm0, ymm0, ymm0
    mov rax, r9
    mov r10, rdx
    shr rax, 3
    jz .sum_tail
.sum_v:
    vmovups ymm1, [r10]
    vfmadd231ps ymm0, ymm1, ymm1
    add r10, 32
    dec rax
    jnz .sum_v
.sum_tail:
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    mov rax, r9
    and rax, 7
    jz .norm_calc
.sum_s:
    vmovss xmm1, [r10]
    vfmadd231ss xmm0, xmm1, xmm1
    add r10, 4
    dec rax
    jnz .sum_s

.norm_calc:
    vcvtsi2ss xmm1, xmm1, r9
    vdivss xmm0, xmm0, xmm1     ; mean(x^2)
    vaddss xmm0, xmm0, xmm3     ; + eps
    vsqrtss xmm0, xmm0, xmm0    ; rms
    vmovss xmm1, [c_one]
    vdivss xmm1, xmm1, xmm0     ; 1.0f / rms
    vbroadcastss ymm1, xmm1

    mov rax, r9
    shr rax, 3
    jz .scale_tail
.scale_v:
    vmovups ymm0, [rdx]
    vmulps ymm0, ymm0, ymm1
    vmulps ymm0, ymm0, [r8]
    vmovups [rcx], ymm0
    add rcx, 32
    add rdx, 32
    add r8, 32
    dec rax
    jnz .scale_v
.scale_tail:
    and r9, 7
    jz .done
.scale_s:
    vmovss xmm0, [rdx]
    vmulss xmm0, xmm0, xmm1
    vmulss xmm0, xmm0, [r8]
    vmovss [rcx], xmm0
    add rcx, 4
    add rdx, 4
    add r8, 4
    dec r9
    jnz .scale_s
.done:
    vzeroupper
    ret

; void rope_init_tables_avx2(float *cos_table, float *sin_table, uint64_t max_pos, uint64_t rope_dim, uint32_t base_bits)
rope_init_tables_avx2:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14

    mov rdi, rcx                ; cos_table
    mov rsi, rdx                ; sin_table
    mov r12, r8                 ; max_pos
    mov r13, r9                 ; rope_dim
    shr r13, 1                  ; half_dim = rope_dim / 2

    ; Compute ln(base) in xmm5
    mov eax, [rsp + 88]         ; base_bits (40 + 6*8 = 88)
    mov edx, eax
    shr edx, 23
    and edx, 0xFF
    sub edx, 127                ; exp_unbiased
    vcvtsi2ss xmm4, xmm4, rdx
    vmulss xmm4, xmm4, [c_ln2_hi] ; exp * ln(2)

    and eax, 0x007FFFFF
    or  eax, 0x3F800000         ; mantissa m in [1.0, 2.0)
    vmovd xmm0, eax
    vsubss xmm0, xmm0, [c_one]  ; u = m - 1.0
    vmovss xmm2, [c_ln_c8]
    vfmadd213ss xmm2, xmm0, [c_ln_c7]
    vfmadd213ss xmm2, xmm0, [c_ln_c6]
    vfmadd213ss xmm2, xmm0, [c_ln_c5]
    vfmadd213ss xmm2, xmm0, [c_ln_c4]
    vfmadd213ss xmm2, xmm0, [c_ln_c3]
    vfmadd213ss xmm2, xmm0, [c_ln_c2]
    vfmadd213ss xmm2, xmm0, [c_ln_c1]
    vmulss xmm2, xmm2, xmm0
    vaddss xmm5, xmm4, xmm2     ; xmm5 = ln(base)

    xor rbx, rbx                ; pos = 0
.pos_loop:
    cmp rbx, r12
    jge .done
    xor r14, r14                ; p = 0
.pair_loop:
    cmp r14, r13
    jge .next_pos

    ; freq = exp(-(2*p / rope_dim) * ln(base))
    lea rax, [r14 * 2]
    vcvtsi2ss xmm0, xmm0, rax
    vcvtsi2ss xmm1, xmm1, r9
    vdivss xmm0, xmm0, xmm1
    vmulss xmm0, xmm0, xmm5
    vmulss xmm0, xmm0, [c_neg_one]
    call exp_f32_scalar         ; xmm0 = freq

    ; angle = pos * freq
    vcvtsi2ss xmm1, xmm1, rbx
    vmulss xmm0, xmm0, xmm1

    ; range reduce angle to [-pi, pi]
    vmulss xmm1, xmm0, [c_inv_two_pi]
    vroundss xmm1, xmm1, xmm1, 0
    vfnmadd231ss xmm0, xmm1, [c_two_pi]

    ; x2 = angle * angle
    vmulss xmm2, xmm0, xmm0

    ; sin(angle) = angle * (1 + x2*(c3 + x2*(c5 + x2*(c7 + x2*c9))))
    vmovss xmm3, [c_sin_c9]
    vfmadd213ss xmm3, xmm2, [c_sin_c7]
    vfmadd213ss xmm3, xmm2, [c_sin_c5]
    vfmadd213ss xmm3, xmm2, [c_sin_c3]
    vfmadd213ss xmm3, xmm2, [c_one]
    vmulss xmm3, xmm3, xmm0
    vmovss [rsi], xmm3

    ; cos(angle) = 1 + x2*(c2 + x2*(c4 + x2*(c6 + x2*c8)))
    vmovss xmm4, [c_cos_c8]
    vfmadd213ss xmm4, xmm2, [c_cos_c6]
    vfmadd213ss xmm4, xmm2, [c_cos_c4]
    vfmadd213ss xmm4, xmm2, [c_cos_c2]
    vfmadd213ss xmm4, xmm2, [c_one]
    vmovss [rdi], xmm4

    add rdi, 4
    add rsi, 4
    inc r14
    jmp .pair_loop
.next_pos:
    mov rax, 64
    sub rax, r13
    lea rdi, [rdi + rax * 4]
    lea rsi, [rsi + rax * 4]
    inc rbx
    jmp .pos_loop
.done:
    vzeroupper
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; void rope_f32_avx2(float *q, float *k, const float *cos_row, const float *sin_row,
;                    uint64_t n_heads, uint64_t n_kv_heads, uint64_t head_dim, uint64_t rope_dim)
rope_f32_avx2:
    push rbx
    push rsi
    push rdi
    push r12

    mov r10, [rsp + 72]         ; n_heads    (40 + 4*8 = 72)
    mov r11, [rsp + 80]         ; n_kv_heads (48 + 4*8 = 80)
    mov rbx, [rsp + 88]         ; head_dim   (56 + 4*8 = 88)
    shl rbx, 2                  ; head_stride_bytes
    mov r12, [rsp + 96]         ; rope_dim   (64 + 4*8 = 96)
    shr r12, 1                  ; half_rope

    mov rsi, rcx                ; q ptr
.q_head:
    test r10, r10
    jz .k_start
    xor eax, eax
.q_pair:
    cmp rax, r12
    jge .q_next
    vmovss xmm0, [rsi + rax * 8]
    vmovss xmm1, [rsi + rax * 8 + 4]
    vmovss xmm2, [r8 + rax * 4]
    vmovss xmm3, [r9 + rax * 4]

    vmulss xmm4, xmm0, xmm2
    vfnmadd231ss xmm4, xmm1, xmm3
    vmulss xmm5, xmm0, xmm3
    vfmadd231ss xmm5, xmm1, xmm2

    vmovss [rsi + rax * 8], xmm4
    vmovss [rsi + rax * 8 + 4], xmm5
    inc rax
    jmp .q_pair
.q_next:
    add rsi, rbx
    dec r10
    jmp .q_head

.k_start:
    mov rsi, rdx                ; k ptr
.k_head:
    test r11, r11
    jz .done
    xor eax, eax
.k_pair:
    cmp rax, r12
    jge .k_next
    vmovss xmm0, [rsi + rax * 8]
    vmovss xmm1, [rsi + rax * 8 + 4]
    vmovss xmm2, [r8 + rax * 4]
    vmovss xmm3, [r9 + rax * 4]

    vmulss xmm4, xmm0, xmm2
    vfnmadd231ss xmm4, xmm1, xmm3
    vmulss xmm5, xmm0, xmm3
    vfmadd231ss xmm5, xmm1, xmm2

    vmovss [rsi + rax * 8], xmm4
    vmovss [rsi + rax * 8 + 4], xmm5
    inc rax
    jmp .k_pair
.k_next:
    add rsi, rbx
    dec r11
    jmp .k_head

.done:
    vzeroupper
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; void attn_head_f32_avx2(float *att_out_head, const float *q_head,
;                         const float *k_cache_layer, const float *v_cache_layer,
;                         float *scores, uint64_t pos, uint64_t kv_stride_floats,
;                         uint64_t head_dim, uint32_t scale_bits)
attn_head_f32_avx2:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15

    mov rdi, rcx                ; att_out_head
    mov rsi, rdx                ; q_head
    mov r12, r8                 ; k_cache_layer
    mov r13, r9                 ; v_cache_layer
    mov r14, [rsp + 96]         ; scores      (40 + 7*8 = 96)
    mov r15, [rsp + 104]        ; pos         (48 + 7*8 = 104)
    mov rbx, [rsp + 112]        ; kv_stride_floats (56 + 7*8 = 112)
    shl rbx, 2                  ; kv_stride_bytes
    mov r10, [rsp + 120]        ; head_dim    (64 + 7*8 = 120)
    mov eax, [rsp + 128]        ; scale_bits  (72 + 7*8 = 128)
    vmovd xmm5, eax             ; scale

    ; 1. Compute Q*K scores for t = 0..pos and track max_s in xmm4
    vmovss xmm4, [c_exp_min]
    vmulss xmm4, xmm4, [c_exp_max] ; -7656.0f sentinel
    xor r11, r11                ; t = 0
    mov r8, r12                 ; k_t ptr
.score_loop:
    cmp r11, r15
    ja .softmax_start

    vxorps ymm0, ymm0, ymm0
    mov rcx, rsi
    mov rdx, r8
    mov rax, r10
    shr rax, 3
    jz .dot_tail
.dot_v:
    vmovups ymm1, [rcx]
    vfmadd231ps ymm0, ymm1, [rdx]
    add rcx, 32
    add rdx, 32
    dec rax
    jnz .dot_v
.dot_tail:
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    mov rax, r10
    and rax, 7
    jz .dot_done
.dot_s:
    vmovss xmm1, [rcx]
    vfmadd231ss xmm0, xmm1, [rdx]
    add rcx, 4
    add rdx, 4
    dec rax
    jnz .dot_s
.dot_done:
    vmulss xmm0, xmm0, xmm5
    vmovss [r14 + r11 * 4], xmm0
    vmaxss xmm4, xmm4, xmm0

    add r8, rbx
    inc r11
    jmp .score_loop

    ; 2. Softmax over scores[0..pos]
.softmax_start:
    vxorps xmm3, xmm3, xmm3     ; sum = 0.0f
    xor r11, r11
.exp_loop:
    cmp r11, r15
    ja .norm_loop_init
    vmovss xmm0, [r14 + r11 * 4]
    vsubss xmm0, xmm0, xmm4
    call exp_f32_scalar
    vmovss [r14 + r11 * 4], xmm0
    vaddss xmm3, xmm3, xmm0
    inc r11
    jmp .exp_loop

.norm_loop_init:
    vmovss xmm1, [c_one]
    vdivss xmm3, xmm1, xmm3     ; inv_sum = 1.0f / sum
    xor r11, r11
.norm_loop:
    cmp r11, r15
    ja .v_accum_init
    vmovss xmm0, [r14 + r11 * 4]
    vmulss xmm0, xmm0, xmm3
    vmovss [r14 + r11 * 4], xmm0
    inc r11
    jmp .norm_loop

    ; 3. Weighted sum of V cache into att_out_head
.v_accum_init:
    vxorps ymm0, ymm0, ymm0
    mov rcx, rdi
    mov rax, r10
    shr rax, 3
    jz .zero_tail
.zero_v:
    vmovups [rcx], ymm0
    add rcx, 32
    dec rax
    jnz .zero_v
.zero_tail:
    mov rax, r10
    and rax, 7
    jz .v_loop_start
.zero_s:
    vmovss [rcx], xmm0
    add rcx, 4
    dec rax
    jnz .zero_s

.v_loop_start:
    xor r11, r11
    mov r9, r13                 ; v_t ptr
.v_loop:
    cmp r11, r15
    ja .done
    vbroadcastss ymm1, dword [r14 + r11 * 4]
    mov rcx, rdi
    mov rdx, r9
    mov rax, r10
    shr rax, 3
    jz .vacc_tail
.vacc_v:
    vmovups ymm0, [rcx]
    vfmadd231ps ymm0, ymm1, [rdx]
    vmovups [rcx], ymm0
    add rcx, 32
    add rdx, 32
    dec rax
    jnz .vacc_v
.vacc_tail:
    mov rax, r10
    and rax, 7
    jz .v_next
.vacc_s:
    vmovss xmm0, [rcx]
    vfmadd231ss xmm0, xmm1, [rdx]
    vmovss [rcx], xmm0
    add rcx, 4
    add rdx, 4
    dec rax
    jnz .vacc_s
.v_next:
    add r9, rbx
    inc r11
    jmp .v_loop

.done:
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; void swiglu_mul_f32_avx2(float *gate, const float *up, uint64_t count)
swiglu_mul_f32_avx2:
    push rsi
    push rdi
    mov rdi, rcx
    mov rsi, rdx
    mov r9, r8
.loop:
    test r9, r9
    jz .done
    vmovss xmm3, [rdi]          ; z = gate[i]
    vmulss xmm0, xmm3, [c_neg_one]
    call exp_f32_scalar         ; xmm0 = exp(-z)
    vaddss xmm0, xmm0, [c_one]  ; 1 + exp(-z)
    vdivss xmm3, xmm3, xmm0     ; silu(z) = z / (1 + exp(-z))
    vmulss xmm3, xmm3, [rsi]    ; * up[i]
    vmovss [rdi], xmm3
    add rdi, 4
    add rsi, 4
    dec r9
    jmp .loop
.done:
    vzeroupper
    pop rdi
    pop rsi
    ret

; uint32_t argmax_f32_avx2(const float *logits, uint64_t count)
argmax_f32_avx2:
    xor eax, eax                ; best_idx = 0
    cmp rdx, 1
    jbe .done
    vmovss xmm0, [rcx]          ; best_val = logits[0]
    mov r8, 1
.loop:
    cmp r8, rdx
    jae .done
    vmovss xmm1, [rcx + r8 * 4]
    vucomiss xmm1, xmm0
    jbe .next
    vmovaps xmm0, xmm1
    mov eax, r8d
.next:
    inc r8
    jmp .loop
.done:
    vzeroupper
    ret
