# ztile.s: tiles of the float driver as GCC 13.3 makes them for Linux, tuned for Zen 4 (z) and Zen 3 (a), as the loop is (old) and with every value loaded once (new)
	.text
	.p2align 6
	.globl z_bf16_old
z_bf16_old:
	endbr64
	pushq	%rbp
	movq	%rsi, %r10
	movq	%rdx, %rsi
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	movq	16(%rbp), %rdx
	pushq	%r12
	pushq	%rbx
	movq	%rcx, %rbx
	testq	%r9, %r9
	je	.Lz_bf16_old_339
	vmovups	(%r9), %zmm27
	vmovups	64(%r9), %zmm26
	vmovups	128(%r9), %zmm25
	vmovups	192(%r9), %zmm24
	vmovups	256(%r9), %zmm23
	vmovups	320(%r9), %zmm22
	vmovups	384(%r9), %zmm21
	vmovups	448(%r9), %zmm20
	vmovups	512(%r9), %zmm19
	vmovups	576(%r9), %zmm18
	vmovups	640(%r9), %zmm17
	vmovups	704(%r9), %zmm16
	vmovups	768(%r9), %zmm15
	vmovups	832(%r9), %zmm14
	vmovups	896(%r9), %zmm13
	vmovups	960(%r9), %zmm12
	vmovups	1024(%r9), %zmm11
	vmovups	1088(%r9), %zmm10
	vmovups	1152(%r9), %zmm9
	vmovups	1216(%r9), %zmm8
	vmovups	1280(%r9), %zmm7
	vmovups	1344(%r9), %zmm6
	vmovups	1408(%r9), %zmm5
	vmovups	1472(%r9), %zmm4
.Lz_bf16_old_336:
	cmpq	$31, %r8
	jle	.Lz_bf16_old_337
	leaq	(%rsi,%rbx,2), %r12
	subq	$32, %r8
	leaq	(%rdi,%r10,2), %r13
	leaq	(%rdi,%r10), %r14
	leaq	(%r12,%rbx), %r11
	andq	$-32, %r8
	leaq	0(%r13,%r10), %r15
	xorl	%eax, %eax
	leaq	(%r11,%rbx), %r9
	leaq	32(%r8), %rcx
	leaq	(%r9,%rbx), %r8
	negq	%rbx
	leaq	(%r8,%rbx,4), %r10
	.p2align 4
	.p2align 3
.Lz_bf16_old_338:
	vmovdqu64	(%rdi,%rax,2), %zmm3
	vmovdqu64	(%r14,%rax,2), %zmm2
	vmovdqu64	0(%r13,%rax,2), %zmm1
	vmovdqu64	(%r15,%rax,2), %zmm0
	vdpbf16ps	(%rsi,%rax,2), %zmm3, %zmm27
	vdpbf16ps	(%rsi,%rax,2), %zmm2, %zmm26
	vdpbf16ps	(%rsi,%rax,2), %zmm1, %zmm25
	vdpbf16ps	(%rsi,%rax,2), %zmm0, %zmm24
	vdpbf16ps	(%r10,%rax,2), %zmm3, %zmm23
	vdpbf16ps	(%r10,%rax,2), %zmm2, %zmm22
	vdpbf16ps	(%r10,%rax,2), %zmm1, %zmm21
	vdpbf16ps	(%r10,%rax,2), %zmm0, %zmm20
	vdpbf16ps	(%r12,%rax,2), %zmm3, %zmm19
	vdpbf16ps	(%r12,%rax,2), %zmm2, %zmm18
	vdpbf16ps	(%r12,%rax,2), %zmm1, %zmm17
	vdpbf16ps	(%r12,%rax,2), %zmm0, %zmm16
	vdpbf16ps	(%r11,%rax,2), %zmm3, %zmm15
	vdpbf16ps	(%r11,%rax,2), %zmm2, %zmm14
	vdpbf16ps	(%r11,%rax,2), %zmm1, %zmm13
	vdpbf16ps	(%r11,%rax,2), %zmm0, %zmm12
	vdpbf16ps	(%r9,%rax,2), %zmm3, %zmm11
	vdpbf16ps	(%r9,%rax,2), %zmm2, %zmm10
	vdpbf16ps	(%r9,%rax,2), %zmm1, %zmm9
	vdpbf16ps	(%r9,%rax,2), %zmm0, %zmm8
	vdpbf16ps	(%r8,%rax,2), %zmm3, %zmm7
	vdpbf16ps	(%r8,%rax,2), %zmm2, %zmm6
	vdpbf16ps	(%r8,%rax,2), %zmm1, %zmm5
	vdpbf16ps	(%r8,%rax,2), %zmm0, %zmm4
	addq	$32, %rax
	cmpq	%rcx, %rax
	jne	.Lz_bf16_old_338
.Lz_bf16_old_337:
	vmovups	%zmm27, (%rdx)
	vmovups	%zmm26, 64(%rdx)
	vmovups	%zmm25, 128(%rdx)
	vmovups	%zmm24, 192(%rdx)
	vmovups	%zmm23, 256(%rdx)
	vmovups	%zmm22, 320(%rdx)
	vmovups	%zmm21, 384(%rdx)
	vmovups	%zmm20, 448(%rdx)
	vmovups	%zmm19, 512(%rdx)
	vmovups	%zmm18, 576(%rdx)
	vmovups	%zmm17, 640(%rdx)
	vmovups	%zmm16, 704(%rdx)
	vmovups	%zmm15, 768(%rdx)
	vmovups	%zmm14, 832(%rdx)
	vmovups	%zmm13, 896(%rdx)
	vmovups	%zmm12, 960(%rdx)
	vmovups	%zmm11, 1024(%rdx)
	vmovups	%zmm10, 1088(%rdx)
	vmovups	%zmm9, 1152(%rdx)
	vmovups	%zmm8, 1216(%rdx)
	vmovups	%zmm7, 1280(%rdx)
	vmovups	%zmm6, 1344(%rdx)
	vmovups	%zmm5, 1408(%rdx)
	vmovups	%zmm4, 1472(%rdx)
	vzeroupper
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	ret
	.p2align 4
	.p2align 3
.Lz_bf16_old_339:
	vxorps	%xmm4, %xmm4, %xmm4
	vmovaps	%zmm4, %zmm5
	vmovaps	%zmm4, %zmm6
	vmovaps	%zmm4, %zmm7
	vmovaps	%zmm4, %zmm8
	vmovaps	%zmm4, %zmm9
	vmovaps	%zmm4, %zmm10
	vmovaps	%zmm4, %zmm11
	vmovaps	%zmm4, %zmm12
	vmovaps	%zmm4, %zmm13
	vmovaps	%zmm4, %zmm14
	vmovaps	%zmm4, %zmm15
	vmovaps	%zmm4, %zmm16
	vmovaps	%zmm4, %zmm17
	vmovaps	%zmm4, %zmm18
	vmovaps	%zmm4, %zmm19
	vmovaps	%zmm4, %zmm20
	vmovaps	%zmm4, %zmm21
	vmovaps	%zmm4, %zmm22
	vmovaps	%zmm4, %zmm23
	vmovaps	%zmm4, %zmm24
	vmovaps	%zmm4, %zmm25
	vmovaps	%zmm4, %zmm26
	vmovaps	%zmm4, %zmm27
	jmp	.Lz_bf16_old_336
	.p2align 6
	.globl z_f32_old
z_f32_old:
	endbr64
	pushq	%rbp
	movq	%rsi, %r10
	movq	%rdx, %rsi
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	movq	16(%rbp), %rdx
	pushq	%r12
	pushq	%rbx
	movq	%rcx, %rbx
	testq	%r9, %r9
	je	.Lz_f32_old_169
	vmovups	(%r9), %zmm27
	vmovups	64(%r9), %zmm26
	vmovups	128(%r9), %zmm25
	vmovups	192(%r9), %zmm24
	vmovups	256(%r9), %zmm23
	vmovups	320(%r9), %zmm22
	vmovups	384(%r9), %zmm21
	vmovups	448(%r9), %zmm20
	vmovups	512(%r9), %zmm19
	vmovups	576(%r9), %zmm18
	vmovups	640(%r9), %zmm17
	vmovups	704(%r9), %zmm16
	vmovups	768(%r9), %zmm15
	vmovups	832(%r9), %zmm14
	vmovups	896(%r9), %zmm13
	vmovups	960(%r9), %zmm12
	vmovups	1024(%r9), %zmm11
	vmovups	1088(%r9), %zmm10
	vmovups	1152(%r9), %zmm9
	vmovups	1216(%r9), %zmm8
	vmovups	1280(%r9), %zmm7
	vmovups	1344(%r9), %zmm6
	vmovups	1408(%r9), %zmm5
	vmovups	1472(%r9), %zmm4
.Lz_f32_old_166:
	leaq	(%r10,%r10), %rax
	cmpq	$15, %r8
	jle	.Lz_f32_old_167
	leaq	(%rsi,%rbx,2), %r13
	leaq	-16(%r8), %rcx
	leaq	(%rdi,%rax), %r8
	leaq	(%rdi,%r10), %r14
	leaq	0(%r13,%rbx), %r12
	andq	$-16, %rcx
	leaq	(%r8,%r10), %r15
	xorl	%eax, %eax
	leaq	(%r12,%rbx), %r11
	addq	$16, %rcx
	leaq	(%r11,%rbx), %r9
	negq	%rbx
	leaq	(%r9,%rbx,4), %r10
	.p2align 4
	.p2align 3
.Lz_f32_old_168:
	vmovups	(%rdi,%rax,4), %zmm3
	vmovups	(%r14,%rax,4), %zmm2
	vmovups	(%r8,%rax,4), %zmm1
	vfmadd231ps	(%rsi,%rax,4), %zmm3, %zmm27
	vmovups	(%r15,%rax,4), %zmm0
	vfmadd231ps	(%rsi,%rax,4), %zmm2, %zmm26
	vfmadd231ps	(%rsi,%rax,4), %zmm1, %zmm25
	vfmadd231ps	(%rsi,%rax,4), %zmm0, %zmm24
	vfmadd231ps	(%r10,%rax,4), %zmm3, %zmm23
	vfmadd231ps	(%r10,%rax,4), %zmm2, %zmm22
	vfmadd231ps	(%r10,%rax,4), %zmm1, %zmm21
	vfmadd231ps	(%r10,%rax,4), %zmm0, %zmm20
	vfmadd231ps	0(%r13,%rax,4), %zmm3, %zmm19
	vfmadd231ps	0(%r13,%rax,4), %zmm2, %zmm18
	vfmadd231ps	0(%r13,%rax,4), %zmm1, %zmm17
	vfmadd231ps	0(%r13,%rax,4), %zmm0, %zmm16
	vfmadd231ps	(%r12,%rax,4), %zmm3, %zmm15
	vfmadd231ps	(%r12,%rax,4), %zmm2, %zmm14
	vfmadd231ps	(%r12,%rax,4), %zmm1, %zmm13
	vfmadd231ps	(%r12,%rax,4), %zmm0, %zmm12
	vfmadd231ps	(%r11,%rax,4), %zmm3, %zmm11
	vfmadd231ps	(%r11,%rax,4), %zmm2, %zmm10
	vfmadd231ps	(%r11,%rax,4), %zmm1, %zmm9
	vfmadd231ps	(%r11,%rax,4), %zmm0, %zmm8
	vfmadd231ps	(%r9,%rax,4), %zmm3, %zmm7
	vfmadd231ps	(%r9,%rax,4), %zmm2, %zmm6
	vfmadd231ps	(%r9,%rax,4), %zmm1, %zmm5
	vfmadd231ps	(%r9,%rax,4), %zmm0, %zmm4
	addq	$16, %rax
	cmpq	%rcx, %rax
	jne	.Lz_f32_old_168
.Lz_f32_old_167:
	vmovups	%zmm27, (%rdx)
	vmovups	%zmm26, 64(%rdx)
	vmovups	%zmm25, 128(%rdx)
	vmovups	%zmm24, 192(%rdx)
	vmovups	%zmm23, 256(%rdx)
	vmovups	%zmm22, 320(%rdx)
	vmovups	%zmm21, 384(%rdx)
	vmovups	%zmm20, 448(%rdx)
	vmovups	%zmm19, 512(%rdx)
	vmovups	%zmm18, 576(%rdx)
	vmovups	%zmm17, 640(%rdx)
	vmovups	%zmm16, 704(%rdx)
	vmovups	%zmm15, 768(%rdx)
	vmovups	%zmm14, 832(%rdx)
	vmovups	%zmm13, 896(%rdx)
	vmovups	%zmm12, 960(%rdx)
	vmovups	%zmm11, 1024(%rdx)
	vmovups	%zmm10, 1088(%rdx)
	vmovups	%zmm9, 1152(%rdx)
	vmovups	%zmm8, 1216(%rdx)
	vmovups	%zmm7, 1280(%rdx)
	vmovups	%zmm6, 1344(%rdx)
	vmovups	%zmm5, 1408(%rdx)
	vmovups	%zmm4, 1472(%rdx)
	vzeroupper
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	ret
	.p2align 4
	.p2align 3
.Lz_f32_old_169:
	vxorps	%xmm4, %xmm4, %xmm4
	vmovaps	%zmm4, %zmm5
	vmovaps	%zmm4, %zmm6
	vmovaps	%zmm4, %zmm7
	vmovaps	%zmm4, %zmm8
	vmovaps	%zmm4, %zmm9
	vmovaps	%zmm4, %zmm10
	vmovaps	%zmm4, %zmm11
	vmovaps	%zmm4, %zmm12
	vmovaps	%zmm4, %zmm13
	vmovaps	%zmm4, %zmm14
	vmovaps	%zmm4, %zmm15
	vmovaps	%zmm4, %zmm16
	vmovaps	%zmm4, %zmm17
	vmovaps	%zmm4, %zmm18
	vmovaps	%zmm4, %zmm19
	vmovaps	%zmm4, %zmm20
	vmovaps	%zmm4, %zmm21
	vmovaps	%zmm4, %zmm22
	vmovaps	%zmm4, %zmm23
	vmovaps	%zmm4, %zmm24
	vmovaps	%zmm4, %zmm25
	vmovaps	%zmm4, %zmm26
	vmovaps	%zmm4, %zmm27
	jmp	.Lz_f32_old_166
	.p2align 6
	.globl a_f32_old
a_f32_old:
	endbr64
	pushq	%rbp
	movq	%rsi, %r10
	movq	%rcx, %r11
	movq	%rdx, %rsi
	movq	%rsp, %rbp
	pushq	%r12
	pushq	%rbx
	movq	16(%rbp), %rcx
	testq	%r9, %r9
	je	.La_f32_old_85
	vmovups	(%r9), %ymm11
	vmovups	32(%r9), %ymm10
	vmovups	64(%r9), %ymm9
	vmovups	96(%r9), %ymm8
	vmovups	128(%r9), %ymm7
	vmovups	160(%r9), %ymm6
	vmovups	192(%r9), %ymm5
	vmovups	224(%r9), %ymm4
	vmovups	256(%r9), %ymm3
	vmovups	288(%r9), %ymm2
	vmovups	320(%r9), %ymm1
	vmovups	352(%r9), %ymm0
.La_f32_old_82:
	leaq	(%r10,%r10), %rax
	cmpq	$7, %r8
	jle	.La_f32_old_83
	subq	$8, %r8
	leaq	(%rsi,%r11,2), %rbx
	leaq	(%rsi,%r11), %r9
	andq	$-8, %r8
	leaq	8(%r8), %rdx
	leaq	(%rdi,%rax), %r8
	xorl	%eax, %eax
	leaq	(%r8,%r10), %r12
	addq	%rdi, %r10
	.p2align 4
	.p2align 3
.La_f32_old_84:
	vmovups	(%rdi,%rax,4), %ymm12
	vmovups	(%r10,%rax,4), %ymm13
	vmovups	(%r8,%rax,4), %ymm14
	vmovups	(%r12,%rax,4), %ymm15
	vfmadd231ps	(%rsi,%rax,4), %ymm12, %ymm11
	vfmadd231ps	(%rsi,%rax,4), %ymm13, %ymm10
	vfmadd231ps	(%rsi,%rax,4), %ymm14, %ymm9
	vfmadd231ps	(%rsi,%rax,4), %ymm15, %ymm8
	vfmadd231ps	(%r9,%rax,4), %ymm12, %ymm7
	vfmadd231ps	(%r9,%rax,4), %ymm13, %ymm6
	vfmadd231ps	(%r9,%rax,4), %ymm14, %ymm5
	vfmadd231ps	(%r9,%rax,4), %ymm15, %ymm4
	vfmadd231ps	(%rbx,%rax,4), %ymm12, %ymm3
	vfmadd231ps	(%rbx,%rax,4), %ymm13, %ymm2
	vfmadd231ps	(%rbx,%rax,4), %ymm14, %ymm1
	vfmadd231ps	(%rbx,%rax,4), %ymm15, %ymm0
	addq	$8, %rax
	cmpq	%rdx, %rax
	jne	.La_f32_old_84
.La_f32_old_83:
	vmovups	%ymm11, (%rcx)
	vmovups	%ymm10, 32(%rcx)
	vmovups	%ymm9, 64(%rcx)
	vmovups	%ymm8, 96(%rcx)
	vmovups	%ymm7, 128(%rcx)
	vmovups	%ymm6, 160(%rcx)
	vmovups	%ymm5, 192(%rcx)
	vmovups	%ymm4, 224(%rcx)
	vmovups	%ymm3, 256(%rcx)
	vmovups	%ymm2, 288(%rcx)
	vmovups	%ymm1, 320(%rcx)
	vmovups	%ymm0, 352(%rcx)
	vzeroupper
	popq	%rbx
	popq	%r12
	popq	%rbp
	ret
	.p2align 4
	.p2align 3
.La_f32_old_85:
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, %ymm1
	vmovaps	%ymm0, %ymm2
	vmovaps	%ymm0, %ymm3
	vmovaps	%ymm0, %ymm4
	vmovaps	%ymm0, %ymm5
	vmovaps	%ymm0, %ymm6
	vmovaps	%ymm0, %ymm7
	vmovaps	%ymm0, %ymm8
	vmovaps	%ymm0, %ymm9
	vmovaps	%ymm0, %ymm10
	vmovaps	%ymm0, %ymm11
	jmp	.La_f32_old_82
	.p2align 6
	.globl z_bf16_new
z_bf16_new:
	endbr64
	pushq	%rbp
	movq	%rsi, %r10
	movq	%rdx, %rsi
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	movq	16(%rbp), %rdx
	pushq	%r12
	pushq	%rbx
	movq	%rcx, %rbx
	testq	%r9, %r9
	je	.Lz_bf16_new_339
	vmovups	(%r9), %zmm28
	vmovups	64(%r9), %zmm27
	vmovups	128(%r9), %zmm26
	vmovups	192(%r9), %zmm25
	vmovups	256(%r9), %zmm24
	vmovups	320(%r9), %zmm23
	vmovups	384(%r9), %zmm22
	vmovups	448(%r9), %zmm21
	vmovups	512(%r9), %zmm20
	vmovups	576(%r9), %zmm19
	vmovups	640(%r9), %zmm18
	vmovups	704(%r9), %zmm17
	vmovups	768(%r9), %zmm16
	vmovups	832(%r9), %zmm15
	vmovups	896(%r9), %zmm14
	vmovups	960(%r9), %zmm13
	vmovups	1024(%r9), %zmm12
	vmovups	1088(%r9), %zmm11
	vmovups	1152(%r9), %zmm10
	vmovups	1216(%r9), %zmm9
	vmovups	1280(%r9), %zmm8
	vmovups	1344(%r9), %zmm7
	vmovups	1408(%r9), %zmm6
	vmovups	1472(%r9), %zmm5
.Lz_bf16_new_336:
	cmpq	$31, %r8
	jle	.Lz_bf16_new_337
	leaq	(%rsi,%rbx,2), %r12
	subq	$32, %r8
	leaq	(%rdi,%r10,2), %r13
	leaq	(%rdi,%r10), %r15
	leaq	(%r12,%rbx), %r11
	andq	$-32, %r8
	leaq	0(%r13,%r10), %r14
	xorl	%eax, %eax
	leaq	(%r11,%rbx), %r9
	leaq	32(%r8), %rcx
	leaq	(%r9,%rbx), %r8
	negq	%rbx
	leaq	(%r8,%rbx,4), %r10
	.p2align 4
	.p2align 3
.Lz_bf16_new_338:
	vmovdqu64	(%rdi,%rax,2), %zmm4
	vmovdqu64	(%r15,%rax,2), %zmm3
	vmovdqu64	0(%r13,%rax,2), %zmm2
	vmovdqu64	(%r14,%rax,2), %zmm1
	vmovdqu16	(%rsi,%rax,2), %zmm0
	vdpbf16ps	%zmm0, %zmm4, %zmm28
	vdpbf16ps	%zmm0, %zmm3, %zmm27
	vdpbf16ps	%zmm0, %zmm2, %zmm26
	vdpbf16ps	%zmm0, %zmm1, %zmm25
	vmovdqu16	(%r10,%rax,2), %zmm0
	vdpbf16ps	%zmm0, %zmm4, %zmm24
	vdpbf16ps	%zmm0, %zmm3, %zmm23
	vdpbf16ps	%zmm0, %zmm2, %zmm22
	vdpbf16ps	%zmm0, %zmm1, %zmm21
	vmovdqu16	(%r12,%rax,2), %zmm0
	vdpbf16ps	%zmm0, %zmm4, %zmm20
	vdpbf16ps	%zmm0, %zmm3, %zmm19
	vdpbf16ps	%zmm0, %zmm2, %zmm18
	vdpbf16ps	%zmm0, %zmm1, %zmm17
	vmovdqu16	(%r11,%rax,2), %zmm0
	vdpbf16ps	%zmm0, %zmm4, %zmm16
	vdpbf16ps	%zmm0, %zmm3, %zmm15
	vdpbf16ps	%zmm0, %zmm2, %zmm14
	vdpbf16ps	%zmm0, %zmm1, %zmm13
	vmovdqu16	(%r9,%rax,2), %zmm0
	vdpbf16ps	%zmm0, %zmm4, %zmm12
	vdpbf16ps	%zmm0, %zmm3, %zmm11
	vdpbf16ps	%zmm0, %zmm2, %zmm10
	vdpbf16ps	%zmm0, %zmm1, %zmm9
	vmovdqu16	(%r8,%rax,2), %zmm0
	addq	$32, %rax
	vdpbf16ps	%zmm0, %zmm4, %zmm8
	vdpbf16ps	%zmm0, %zmm3, %zmm7
	vdpbf16ps	%zmm0, %zmm2, %zmm6
	vdpbf16ps	%zmm0, %zmm1, %zmm5
	cmpq	%rax, %rcx
	jne	.Lz_bf16_new_338
.Lz_bf16_new_337:
	vmovups	%zmm28, (%rdx)
	vmovups	%zmm27, 64(%rdx)
	vmovups	%zmm26, 128(%rdx)
	vmovups	%zmm25, 192(%rdx)
	vmovups	%zmm24, 256(%rdx)
	vmovups	%zmm23, 320(%rdx)
	vmovups	%zmm22, 384(%rdx)
	vmovups	%zmm21, 448(%rdx)
	vmovups	%zmm20, 512(%rdx)
	vmovups	%zmm19, 576(%rdx)
	vmovups	%zmm18, 640(%rdx)
	vmovups	%zmm17, 704(%rdx)
	vmovups	%zmm16, 768(%rdx)
	vmovups	%zmm15, 832(%rdx)
	vmovups	%zmm14, 896(%rdx)
	vmovups	%zmm13, 960(%rdx)
	vmovups	%zmm12, 1024(%rdx)
	vmovups	%zmm11, 1088(%rdx)
	vmovups	%zmm10, 1152(%rdx)
	vmovups	%zmm9, 1216(%rdx)
	vmovups	%zmm8, 1280(%rdx)
	vmovups	%zmm7, 1344(%rdx)
	vmovups	%zmm6, 1408(%rdx)
	vmovups	%zmm5, 1472(%rdx)
	vzeroupper
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	ret
	.p2align 4
	.p2align 3
.Lz_bf16_new_339:
	vxorps	%xmm5, %xmm5, %xmm5
	vmovaps	%zmm5, %zmm6
	vmovaps	%zmm5, %zmm7
	vmovaps	%zmm5, %zmm8
	vmovaps	%zmm5, %zmm9
	vmovaps	%zmm5, %zmm10
	vmovaps	%zmm5, %zmm11
	vmovaps	%zmm5, %zmm12
	vmovaps	%zmm5, %zmm13
	vmovaps	%zmm5, %zmm14
	vmovaps	%zmm5, %zmm15
	vmovaps	%zmm5, %zmm16
	vmovaps	%zmm5, %zmm17
	vmovaps	%zmm5, %zmm18
	vmovaps	%zmm5, %zmm19
	vmovaps	%zmm5, %zmm20
	vmovaps	%zmm5, %zmm21
	vmovaps	%zmm5, %zmm22
	vmovaps	%zmm5, %zmm23
	vmovaps	%zmm5, %zmm24
	vmovaps	%zmm5, %zmm25
	vmovaps	%zmm5, %zmm26
	vmovaps	%zmm5, %zmm27
	vmovaps	%zmm5, %zmm28
	jmp	.Lz_bf16_new_336
	.p2align 6
	.globl z_f32_new
z_f32_new:
	endbr64
	pushq	%rbp
	movq	%rsi, %r10
	movq	%rdx, %rsi
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	movq	16(%rbp), %rdx
	pushq	%r12
	pushq	%rbx
	movq	%rcx, %rbx
	testq	%r9, %r9
	je	.Lz_f32_new_169
	vmovups	(%r9), %zmm28
	vmovups	64(%r9), %zmm27
	vmovups	128(%r9), %zmm26
	vmovups	192(%r9), %zmm25
	vmovups	256(%r9), %zmm24
	vmovups	320(%r9), %zmm23
	vmovups	384(%r9), %zmm22
	vmovups	448(%r9), %zmm21
	vmovups	512(%r9), %zmm20
	vmovups	576(%r9), %zmm19
	vmovups	640(%r9), %zmm18
	vmovups	704(%r9), %zmm17
	vmovups	768(%r9), %zmm16
	vmovups	832(%r9), %zmm15
	vmovups	896(%r9), %zmm14
	vmovups	960(%r9), %zmm13
	vmovups	1024(%r9), %zmm12
	vmovups	1088(%r9), %zmm11
	vmovups	1152(%r9), %zmm10
	vmovups	1216(%r9), %zmm9
	vmovups	1280(%r9), %zmm8
	vmovups	1344(%r9), %zmm7
	vmovups	1408(%r9), %zmm6
	vmovups	1472(%r9), %zmm5
.Lz_f32_new_166:
	leaq	(%r10,%r10), %rax
	cmpq	$15, %r8
	jle	.Lz_f32_new_167
	leaq	(%rsi,%rbx,2), %r13
	leaq	-16(%r8), %rcx
	leaq	(%rdi,%rax), %r8
	leaq	(%rdi,%r10), %r15
	leaq	0(%r13,%rbx), %r12
	andq	$-16, %rcx
	leaq	(%r8,%r10), %r14
	xorl	%eax, %eax
	leaq	(%r12,%rbx), %r11
	addq	$16, %rcx
	leaq	(%r11,%rbx), %r9
	negq	%rbx
	leaq	(%r9,%rbx,4), %r10
	.p2align 4
	.p2align 3
.Lz_f32_new_168:
	vmovups	(%rdi,%rax,4), %zmm4
	vmovups	(%r15,%rax,4), %zmm3
	vmovups	(%r8,%rax,4), %zmm2
	vmovups	(%r14,%rax,4), %zmm1
	vmovups	(%rsi,%rax,4), %zmm0
	vfmadd231ps	%zmm0, %zmm4, %zmm28
	vfmadd231ps	%zmm0, %zmm3, %zmm27
	vfmadd231ps	%zmm0, %zmm2, %zmm26
	vfmadd231ps	%zmm0, %zmm1, %zmm25
	vmovups	(%r10,%rax,4), %zmm0
	vfmadd231ps	%zmm0, %zmm4, %zmm24
	vfmadd231ps	%zmm0, %zmm3, %zmm23
	vfmadd231ps	%zmm0, %zmm2, %zmm22
	vfmadd231ps	%zmm0, %zmm1, %zmm21
	vmovups	0(%r13,%rax,4), %zmm0
	vfmadd231ps	%zmm0, %zmm4, %zmm20
	vfmadd231ps	%zmm0, %zmm3, %zmm19
	vfmadd231ps	%zmm0, %zmm2, %zmm18
	vfmadd231ps	%zmm0, %zmm1, %zmm17
	vmovups	(%r12,%rax,4), %zmm0
	vfmadd231ps	%zmm0, %zmm4, %zmm16
	vfmadd231ps	%zmm0, %zmm3, %zmm15
	vfmadd231ps	%zmm0, %zmm2, %zmm14
	vfmadd231ps	%zmm0, %zmm1, %zmm13
	vmovups	(%r11,%rax,4), %zmm0
	vfmadd231ps	%zmm0, %zmm4, %zmm12
	vfmadd231ps	%zmm0, %zmm3, %zmm11
	vfmadd231ps	%zmm0, %zmm2, %zmm10
	vfmadd231ps	%zmm0, %zmm1, %zmm9
	vmovups	(%r9,%rax,4), %zmm0
	addq	$16, %rax
	vfmadd231ps	%zmm0, %zmm4, %zmm8
	vfmadd231ps	%zmm0, %zmm3, %zmm7
	vfmadd231ps	%zmm0, %zmm2, %zmm6
	vfmadd231ps	%zmm0, %zmm1, %zmm5
	cmpq	%rax, %rcx
	jne	.Lz_f32_new_168
.Lz_f32_new_167:
	vmovups	%zmm28, (%rdx)
	vmovups	%zmm27, 64(%rdx)
	vmovups	%zmm26, 128(%rdx)
	vmovups	%zmm25, 192(%rdx)
	vmovups	%zmm24, 256(%rdx)
	vmovups	%zmm23, 320(%rdx)
	vmovups	%zmm22, 384(%rdx)
	vmovups	%zmm21, 448(%rdx)
	vmovups	%zmm20, 512(%rdx)
	vmovups	%zmm19, 576(%rdx)
	vmovups	%zmm18, 640(%rdx)
	vmovups	%zmm17, 704(%rdx)
	vmovups	%zmm16, 768(%rdx)
	vmovups	%zmm15, 832(%rdx)
	vmovups	%zmm14, 896(%rdx)
	vmovups	%zmm13, 960(%rdx)
	vmovups	%zmm12, 1024(%rdx)
	vmovups	%zmm11, 1088(%rdx)
	vmovups	%zmm10, 1152(%rdx)
	vmovups	%zmm9, 1216(%rdx)
	vmovups	%zmm8, 1280(%rdx)
	vmovups	%zmm7, 1344(%rdx)
	vmovups	%zmm6, 1408(%rdx)
	vmovups	%zmm5, 1472(%rdx)
	vzeroupper
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	ret
	.p2align 4
	.p2align 3
.Lz_f32_new_169:
	vxorps	%xmm5, %xmm5, %xmm5
	vmovaps	%zmm5, %zmm6
	vmovaps	%zmm5, %zmm7
	vmovaps	%zmm5, %zmm8
	vmovaps	%zmm5, %zmm9
	vmovaps	%zmm5, %zmm10
	vmovaps	%zmm5, %zmm11
	vmovaps	%zmm5, %zmm12
	vmovaps	%zmm5, %zmm13
	vmovaps	%zmm5, %zmm14
	vmovaps	%zmm5, %zmm15
	vmovaps	%zmm5, %zmm16
	vmovaps	%zmm5, %zmm17
	vmovaps	%zmm5, %zmm18
	vmovaps	%zmm5, %zmm19
	vmovaps	%zmm5, %zmm20
	vmovaps	%zmm5, %zmm21
	vmovaps	%zmm5, %zmm22
	vmovaps	%zmm5, %zmm23
	vmovaps	%zmm5, %zmm24
	vmovaps	%zmm5, %zmm25
	vmovaps	%zmm5, %zmm26
	vmovaps	%zmm5, %zmm27
	vmovaps	%zmm5, %zmm28
	jmp	.Lz_f32_new_166
	.p2align 6
	.globl a_f32_new
a_f32_new:
	endbr64
	pushq	%rbp
	movq	%rsi, %r10
	movq	%rcx, %r11
	movq	%rdx, %rsi
	movq	%rsp, %rbp
	pushq	%r12
	pushq	%rbx
	movq	16(%rbp), %rcx
	testq	%r9, %r9
	je	.La_f32_new_85
	vmovups	(%r9), %ymm15
	vmovups	32(%r9), %ymm14
	vmovups	64(%r9), %ymm13
	vmovups	96(%r9), %ymm12
	vmovups	128(%r9), %ymm11
	vmovups	160(%r9), %ymm10
	vmovups	192(%r9), %ymm9
	vmovups	224(%r9), %ymm8
	vmovups	256(%r9), %ymm7
	vmovups	288(%r9), %ymm6
	vmovups	320(%r9), %ymm5
	vmovups	352(%r9), %ymm4
.La_f32_new_82:
	leaq	(%r10,%r10), %rax
	cmpq	$7, %r8
	jle	.La_f32_new_83
	subq	$8, %r8
	leaq	(%rsi,%r11,2), %r12
	leaq	(%rdi,%r10), %r9
	addq	%rsi, %r11
	andq	$-8, %r8
	leaq	8(%r8), %rdx
	leaq	(%rdi,%rax), %r8
	xorl	%eax, %eax
	leaq	(%r8,%r10), %rbx
	.p2align 4
	.p2align 3
.La_f32_new_84:
	vmovups	(%rsi,%rax,4), %ymm2
	vmovups	(%r11,%rax,4), %ymm1
	vmovups	(%r12,%rax,4), %ymm0
	vmovups	(%rdi,%rax,4), %ymm3
	vfmadd231ps	%ymm2, %ymm3, %ymm15
	vfmadd231ps	%ymm1, %ymm3, %ymm11
	vfmadd231ps	%ymm0, %ymm3, %ymm7
	vmovups	(%r9,%rax,4), %ymm3
	vfmadd231ps	%ymm2, %ymm3, %ymm14
	vfmadd231ps	%ymm1, %ymm3, %ymm10
	vfmadd231ps	%ymm0, %ymm3, %ymm6
	vmovups	(%r8,%rax,4), %ymm3
	vfmadd231ps	%ymm2, %ymm3, %ymm13
	vfmadd231ps	%ymm1, %ymm3, %ymm9
	vfmadd231ps	%ymm0, %ymm3, %ymm5
	vmovups	(%rbx,%rax,4), %ymm3
	addq	$8, %rax
	vfmadd231ps	%ymm2, %ymm3, %ymm12
	vfmadd231ps	%ymm1, %ymm3, %ymm8
	vfmadd231ps	%ymm0, %ymm3, %ymm4
	cmpq	%rax, %rdx
	jne	.La_f32_new_84
.La_f32_new_83:
	vmovups	%ymm15, (%rcx)
	vmovups	%ymm14, 32(%rcx)
	vmovups	%ymm13, 64(%rcx)
	vmovups	%ymm12, 96(%rcx)
	vmovups	%ymm11, 128(%rcx)
	vmovups	%ymm10, 160(%rcx)
	vmovups	%ymm9, 192(%rcx)
	vmovups	%ymm8, 224(%rcx)
	vmovups	%ymm7, 256(%rcx)
	vmovups	%ymm6, 288(%rcx)
	vmovups	%ymm5, 320(%rcx)
	vmovups	%ymm4, 352(%rcx)
	vzeroupper
	popq	%rbx
	popq	%r12
	popq	%rbp
	ret
	.p2align 4
	.p2align 3
.La_f32_new_85:
	vxorps	%xmm4, %xmm4, %xmm4
	vmovaps	%ymm4, %ymm5
	vmovaps	%ymm4, %ymm6
	vmovaps	%ymm4, %ymm7
	vmovaps	%ymm4, %ymm8
	vmovaps	%ymm4, %ymm9
	vmovaps	%ymm4, %ymm10
	vmovaps	%ymm4, %ymm11
	vmovaps	%ymm4, %ymm12
	vmovaps	%ymm4, %ymm13
	vmovaps	%ymm4, %ymm14
	vmovaps	%ymm4, %ymm15
	jmp	.La_f32_new_82
