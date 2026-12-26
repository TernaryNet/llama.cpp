# tile5.s: the AVX2 tile (4 columns; 8, 4 and 1 products a 16-bit sum) as GCC 13.3 makes it with plain AVX2 flags (g) and tuned for Zen 3 (z)
	.text
	.p2align 6
	.globl g_8
g_8:
	endbr64
	pushq	%rbp
	movq	%rsi, %rax
	movq	%rdi, %r11
	movq	%rsp, %rbp
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	movl	%ecx, %ebx
	andq	$-32, %rsp
	subq	$192, %rsp
	movq	(%rsi), %rdi
	movq	16(%rbp), %r10
	movq	8(%rsi), %rsi
	movq	16(%rax), %rcx
	movq	24(%rax), %r13
	cmpl	%r8d, %ebx
	jge	.Lg_8_262
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm1, %xmm1, %xmm1
	vbroadcastss	.Lg_8_C16(%rip), %ymm12
	leaq	(%r12,%rdx,4), %rax
	addq	%r12, %r8
	vmovaps	%ymm1, (%rsp)
	vmovaps	%ymm1, %ymm14
	salq	$6, %rax
	salq	$9, %r8
	vmovaps	%ymm1, %ymm15
	vmovaps	%ymm1, 32(%rsp)
	addq	%rax, %rdi
	addq	%rax, %rsi
	addq	%rax, %rcx
	addq	%r11, %r8
	leaq	0(%r13,%rax), %rdx
	movq	%r12, %rax
	vmovaps	%ymm1, 64(%rsp)
	salq	$9, %rax
	vmovaps	%ymm1, 96(%rsp)
	vmovaps	%ymm1, 128(%rsp)
	addq	%r11, %rax
	movl	$1, %r11d
	vmovaps	%ymm1, 160(%rsp)
	vmovd	%r11d, %xmm10
	vpbroadcastw	%xmm10, %ymm10
	.p2align 4,,10
	.p2align 3
.Lg_8_261:
	vmovdqa	(%rax), %ymm3
	vmovdqa	32(%rax), %ymm2
	vpbroadcastd	(%rdx), %ymm0
	vpbroadcastd	(%rdi), %ymm8
	vpbroadcastd	(%rsi), %ymm7
	vpbroadcastd	(%rcx), %ymm4
	vmovdqa	64(%rax), %ymm1
	vpbroadcastd	4(%rdi), %ymm5
	vpmaddubsw	%ymm8, %ymm3, %ymm11
	vpmaddubsw	%ymm8, %ymm2, %ymm8
	vpmaddubsw	%ymm7, %ymm3, %ymm13
	vpmaddubsw	%ymm4, %ymm3, %ymm9
	vpmaddubsw	%ymm7, %ymm2, %ymm7
	vpmaddubsw	%ymm4, %ymm2, %ymm4
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm2, %ymm2
	vmovdqa	96(%rax), %ymm0
	vpmaddubsw	%ymm5, %ymm1, %ymm6
	vpmaddubsw	%ymm5, %ymm0, %ymm5
	vpaddw	%ymm8, %ymm5, %ymm5
	vpbroadcastd	4(%rsi), %ymm8
	vpaddw	%ymm11, %ymm6, %ymm6
	vpmaddubsw	%ymm8, %ymm1, %ymm11
	vpmaddubsw	%ymm8, %ymm0, %ymm8
	vpaddw	%ymm13, %ymm11, %ymm13
	vpaddw	%ymm7, %ymm8, %ymm11
	vpbroadcastd	4(%rcx), %ymm7
	vpmaddubsw	%ymm7, %ymm1, %ymm8
	vpmaddubsw	%ymm7, %ymm0, %ymm7
	vpaddw	%ymm9, %ymm8, %ymm9
	vpaddw	%ymm4, %ymm7, %ymm8
	vpbroadcastd	4(%rdx), %ymm4
	vpmaddubsw	%ymm4, %ymm1, %ymm1
	vpmaddubsw	%ymm4, %ymm0, %ymm0
	vpbroadcastd	8(%rdi), %ymm4
	vpaddw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm2, %ymm0, %ymm0
	vmovdqa	128(%rax), %ymm3
	vmovdqa	160(%rax), %ymm2
	vpmaddubsw	%ymm4, %ymm3, %ymm7
	vpmaddubsw	%ymm4, %ymm2, %ymm4
	vpaddw	%ymm5, %ymm4, %ymm4
	vpbroadcastd	8(%rsi), %ymm5
	vpaddw	%ymm6, %ymm7, %ymm7
	vpmaddubsw	%ymm5, %ymm3, %ymm6
	vpmaddubsw	%ymm5, %ymm2, %ymm5
	vpaddw	%ymm11, %ymm5, %ymm5
	vpbroadcastd	8(%rcx), %ymm11
	vpaddw	%ymm13, %ymm6, %ymm6
	vpmaddubsw	%ymm11, %ymm3, %ymm13
	vpmaddubsw	%ymm11, %ymm2, %ymm11
	vpaddw	%ymm8, %ymm11, %ymm11
	vpbroadcastd	8(%rdx), %ymm8
	vpmaddubsw	%ymm8, %ymm3, %ymm3
	vpmaddubsw	%ymm8, %ymm2, %ymm2
	vpbroadcastd	12(%rdi), %ymm8
	vpaddw	%ymm1, %ymm3, %ymm3
	vpaddw	%ymm0, %ymm2, %ymm2
	vmovdqa	192(%rax), %ymm1
	vmovdqa	224(%rax), %ymm0
	vpaddw	%ymm9, %ymm13, %ymm13
	vpmaddubsw	%ymm8, %ymm1, %ymm9
	vpmaddubsw	%ymm8, %ymm0, %ymm8
	vpaddw	%ymm4, %ymm8, %ymm8
	vpbroadcastd	12(%rsi), %ymm4
	vpaddw	%ymm7, %ymm9, %ymm9
	vpmaddubsw	%ymm4, %ymm1, %ymm7
	vpmaddubsw	%ymm4, %ymm0, %ymm4
	vpaddw	%ymm5, %ymm4, %ymm4
	vpbroadcastd	12(%rcx), %ymm5
	vpaddw	%ymm6, %ymm7, %ymm7
	vpmaddubsw	%ymm5, %ymm1, %ymm6
	vpmaddubsw	%ymm5, %ymm0, %ymm5
	vpaddw	%ymm11, %ymm5, %ymm5
	vpbroadcastd	12(%rdx), %ymm11
	vpmaddubsw	%ymm11, %ymm1, %ymm1
	vpmaddubsw	%ymm11, %ymm0, %ymm0
	vpbroadcastd	16(%rdi), %ymm11
	vpaddw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm2, %ymm0, %ymm0
	vmovdqa	256(%rax), %ymm3
	vmovdqa	288(%rax), %ymm2
	vpaddw	%ymm13, %ymm6, %ymm6
	vpmaddubsw	%ymm11, %ymm3, %ymm13
	vpmaddubsw	%ymm11, %ymm2, %ymm11
	vpaddw	%ymm8, %ymm11, %ymm11
	vpbroadcastd	16(%rsi), %ymm8
	vpaddw	%ymm9, %ymm13, %ymm13
	vpmaddubsw	%ymm8, %ymm3, %ymm9
	vpmaddubsw	%ymm8, %ymm2, %ymm8
	vpaddw	%ymm4, %ymm8, %ymm8
	vpbroadcastd	16(%rcx), %ymm4
	vpaddw	%ymm7, %ymm9, %ymm9
	vpmaddubsw	%ymm4, %ymm3, %ymm7
	vpmaddubsw	%ymm4, %ymm2, %ymm4
	vpaddw	%ymm5, %ymm4, %ymm4
	vpbroadcastd	16(%rdx), %ymm5
	vpmaddubsw	%ymm5, %ymm3, %ymm3
	vpmaddubsw	%ymm5, %ymm2, %ymm2
	vpbroadcastd	20(%rdi), %ymm5
	vpaddw	%ymm1, %ymm3, %ymm3
	vpaddw	%ymm0, %ymm2, %ymm2
	vmovdqa	320(%rax), %ymm1
	vmovdqa	352(%rax), %ymm0
	vpaddw	%ymm6, %ymm7, %ymm7
	vpmaddubsw	%ymm5, %ymm1, %ymm6
	vpmaddubsw	%ymm5, %ymm0, %ymm5
	vpaddw	%ymm11, %ymm5, %ymm5
	vpbroadcastd	20(%rsi), %ymm11
	vpaddw	%ymm13, %ymm6, %ymm6
	vpmaddubsw	%ymm11, %ymm1, %ymm13
	vpmaddubsw	%ymm11, %ymm0, %ymm11
	vpaddw	%ymm8, %ymm11, %ymm11
	vpbroadcastd	20(%rcx), %ymm8
	vpaddw	%ymm9, %ymm13, %ymm13
	vpmaddubsw	%ymm8, %ymm1, %ymm9
	vpmaddubsw	%ymm8, %ymm0, %ymm8
	vpaddw	%ymm4, %ymm8, %ymm8
	vpbroadcastd	20(%rdx), %ymm4
	vpmaddubsw	%ymm4, %ymm0, %ymm0
	vpaddw	%ymm7, %ymm9, %ymm9
	vmovdqa	384(%rax), %ymm7
	vpmaddubsw	%ymm4, %ymm1, %ymm1
	vpaddw	%ymm2, %ymm0, %ymm0
	vmovdqa	416(%rax), %ymm4
	vpbroadcastd	24(%rdi), %ymm2
	vpaddw	%ymm3, %ymm1, %ymm1
	vpmaddubsw	%ymm2, %ymm7, %ymm3
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vpaddw	%ymm6, %ymm3, %ymm6
	vpaddw	%ymm5, %ymm2, %ymm3
	vpbroadcastd	24(%rsi), %ymm2
	vpmaddubsw	%ymm2, %ymm7, %ymm5
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vpaddw	%ymm11, %ymm2, %ymm2
	vpbroadcastd	24(%rcx), %ymm11
	vpaddw	%ymm13, %ymm5, %ymm5
	vpmaddubsw	%ymm11, %ymm7, %ymm13
	vpmaddubsw	%ymm11, %ymm4, %ymm11
	vpaddw	%ymm8, %ymm11, %ymm11
	vpbroadcastd	24(%rdx), %ymm8
	vpmaddubsw	%ymm8, %ymm7, %ymm7
	vpmaddubsw	%ymm8, %ymm4, %ymm4
	vpaddw	%ymm9, %ymm13, %ymm13
	vpaddw	%ymm0, %ymm4, %ymm8
	vmovdqa	480(%rax), %ymm0
	vpbroadcastd	28(%rdi), %ymm4
	vpaddw	%ymm1, %ymm7, %ymm9
	vmovdqa	448(%rax), %ymm1
	vpmaddubsw	%ymm4, %ymm1, %ymm7
	vpmaddubsw	%ymm4, %ymm0, %ymm4
	vpaddw	%ymm3, %ymm4, %ymm4
	vpbroadcastd	28(%rsi), %ymm3
	vpaddw	%ymm6, %ymm7, %ymm7
	vpmaddubsw	%ymm3, %ymm1, %ymm6
	vpmaddubsw	%ymm3, %ymm0, %ymm3
	vpaddw	%ymm2, %ymm3, %ymm3
	vpbroadcastd	28(%rcx), %ymm2
	vpaddw	%ymm5, %ymm6, %ymm6
	vpmaddubsw	%ymm2, %ymm1, %ymm5
	vpmaddubsw	%ymm2, %ymm0, %ymm2
	vpaddw	%ymm11, %ymm2, %ymm2
	vpbroadcastd	28(%rdx), %ymm11
	vpmaddubsw	%ymm11, %ymm0, %ymm0
	vpmaddubsw	%ymm11, %ymm1, %ymm1
	vpaddw	%ymm8, %ymm0, %ymm0
	vpbroadcastd	32(%rdi), %ymm8
	vpmaddwd	%ymm10, %ymm7, %ymm7
	vpmaddwd	%ymm10, %ymm4, %ymm4
	vpaddd	%ymm8, %ymm7, %ymm7
	vpaddd	%ymm8, %ymm4, %ymm4
	vpbroadcastd	32(%rsi), %ymm8
	vpmaddwd	%ymm10, %ymm6, %ymm6
	vpmaddwd	%ymm10, %ymm3, %ymm3
	vpaddd	%ymm8, %ymm6, %ymm6
	vpaddd	%ymm8, %ymm3, %ymm3
	vpbroadcastd	32(%rcx), %ymm8
	vpaddw	%ymm13, %ymm5, %ymm5
	vpmaddwd	%ymm10, %ymm2, %ymm2
	vpmaddwd	%ymm10, %ymm5, %ymm5
	vpaddd	%ymm8, %ymm2, %ymm2
	vpaddd	%ymm8, %ymm5, %ymm5
	vpbroadcastd	32(%rdx), %ymm8
	vpaddw	%ymm9, %ymm1, %ymm1
	vpmaddwd	%ymm10, %ymm0, %ymm0
	vpmaddwd	%ymm10, %ymm1, %ymm1
	vpaddd	%ymm8, %ymm0, %ymm0
	addq	$64, %rdi
	addq	$64, %rsi
	vaddps	%ymm4, %ymm12, %ymm4
	vpaddd	%ymm8, %ymm1, %ymm1
	addq	$64, %rcx
	addq	$64, %rdx
	vbroadcastss	-4(%rdi), %ymm8
	vaddps	%ymm7, %ymm12, %ymm7
	addq	$512, %rax
	vfmadd231ps	%ymm8, %ymm4, %ymm14
	vaddps	%ymm3, %ymm12, %ymm3
	vbroadcastss	-4(%rsi), %ymm4
	vfmadd213ps	128(%rsp), %ymm4, %ymm3
	vfmadd231ps	%ymm8, %ymm7, %ymm15
	vaddps	%ymm6, %ymm12, %ymm6
	vaddps	%ymm5, %ymm12, %ymm5
	vfmadd213ps	160(%rsp), %ymm4, %ymm6
	vmovaps	%ymm3, 128(%rsp)
	vaddps	%ymm2, %ymm12, %ymm2
	vbroadcastss	-4(%rcx), %ymm3
	vfmadd213ps	64(%rsp), %ymm3, %ymm2
	vfmadd213ps	96(%rsp), %ymm3, %ymm5
	vmovaps	%ymm6, 160(%rsp)
	vaddps	%ymm1, %ymm12, %ymm1
	vmovaps	%ymm2, 64(%rsp)
	vaddps	%ymm0, %ymm12, %ymm0
	vbroadcastss	-4(%rdx), %ymm2
	vmovaps	%ymm5, 96(%rsp)
	vfmadd213ps	32(%rsp), %ymm2, %ymm1
	vfmadd213ps	(%rsp), %ymm2, %ymm0
	vmovaps	%ymm1, 32(%rsp)
	vmovaps	%ymm0, (%rsp)
	cmpq	%rax, %r8
	jne	.Lg_8_261
	vmovaps	%ymm6, %ymm0
.Lg_8_260:
	vmovaps	(%r10), %ymm1
	vfmadd132ps	(%r9), %ymm1, %ymm15
	vmovaps	32(%r10), %ymm6
	vmovaps	64(%r10), %ymm1
	vmovaps	%ymm15, (%r10)
	vfmadd132ps	32(%r9), %ymm6, %ymm14
	vmovaps	96(%r10), %ymm6
	vmovaps	%ymm14, 32(%r10)
	vfmadd132ps	(%r9), %ymm1, %ymm0
	vmovaps	128(%r10), %ymm1
	vmovaps	%ymm0, 64(%r10)
	vmovaps	128(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm6, %ymm0
	vmovaps	160(%r10), %ymm6
	vmovaps	%ymm0, 96(%r10)
	vmovaps	96(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm1, %ymm0
	vmovaps	192(%r10), %ymm1
	vmovaps	%ymm0, 128(%r10)
	vmovaps	64(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm6, %ymm0
	vmovaps	224(%r10), %ymm6
	vmovaps	%ymm0, 160(%r10)
	vmovaps	32(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm1, %ymm0
	vmovaps	%ymm0, 192(%r10)
	vmovaps	(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm6, %ymm0
	vmovaps	%ymm0, 224(%r10)
	vzeroupper
	leaq	-24(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%rbp
	ret
.Lg_8_262:
	vxorps	%xmm1, %xmm1, %xmm1
	vmovaps	%ymm1, (%rsp)
	vmovaps	%ymm1, %ymm14
	vmovaps	%ymm1, %ymm15
	vmovaps	%ymm1, %ymm0
	vmovaps	%ymm1, 32(%rsp)
	vmovaps	%ymm1, 64(%rsp)
	vmovaps	%ymm1, 96(%rsp)
	vmovaps	%ymm1, 128(%rsp)
	vmovaps	%ymm1, 160(%rsp)
	jmp	.Lg_8_260
	.p2align 5
.Lg_8_C16:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.p2align 6
	.globl z_8
z_8:
	endbr64
	pushq	%rbp
	movq	%rsi, %rax
	movq	%rdi, %r11
	movq	%rsp, %rbp
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-32, %rsp
	movl	%ecx, %ebx
	subq	$160, %rsp
	movq	(%rsi), %rdi
	movq	16(%rbp), %r10
	movq	8(%rsi), %rsi
	movq	16(%rax), %rcx
	movq	24(%rax), %r13
	cmpl	%r8d, %ebx
	jge	.Lz_8_262
	movslq	%ebx, %r12
	vbroadcastss	.Lz_8_C16(%rip), %ymm10
	subl	%ebx, %r8d
	vxorps	%xmm4, %xmm4, %xmm4
	leaq	(%r12,%rdx,4), %rax
	addq	%r12, %r8
	vmovaps	%ymm4, 32(%rsp)
	vmovaps	%ymm4, 64(%rsp)
	salq	$6, %rax
	salq	$9, %r8
	vmovaps	%ymm4, 96(%rsp)
	vmovaps	%ymm4, 128(%rsp)
	addq	%rax, %rdi
	addq	%rax, %rsi
	addq	%rax, %rcx
	leaq	0(%r13,%rax), %rdx
	movq	%r12, %rax
	addq	%r11, %r8
	vmovaps	%ymm4, %ymm13
	vmovaps	%ymm4, %ymm14
	salq	$9, %rax
	vmovaps	%ymm4, %ymm15
	vmovaps	%ymm4, (%rsp)
	addq	%r11, %rax
	movl	$1, %r11d
	vmovd	%r11d, %xmm8
	vpbroadcastw	%xmm8, %ymm8
	.p2align 4
	.p2align 3
.Lz_8_261:
	vmovdqa	(%rax), %ymm2
	vmovdqa	32(%rax), %ymm7
	vpbroadcastd	(%rdi), %ymm1
	vpbroadcastd	(%rsi), %ymm0
	vpbroadcastd	(%rcx), %ymm6
	vpbroadcastd	(%rdx), %ymm3
	vmovdqa	96(%rax), %ymm12
	vpmaddubsw	%ymm1, %ymm2, %ymm5
	vpmaddubsw	%ymm0, %ymm2, %ymm4
	vpmaddubsw	%ymm1, %ymm7, %ymm1
	vpmaddubsw	%ymm6, %ymm2, %ymm11
	vpmaddubsw	%ymm3, %ymm2, %ymm9
	vpmaddubsw	%ymm0, %ymm7, %ymm0
	vpbroadcastd	4(%rdi), %ymm2
	vpmaddubsw	%ymm6, %ymm7, %ymm6
	vpmaddubsw	%ymm3, %ymm7, %ymm3
	vmovdqa	64(%rax), %ymm7
	vpmaddubsw	%ymm2, %ymm7, %ymm7
	vpmaddubsw	%ymm2, %ymm12, %ymm2
	vpaddw	%ymm5, %ymm7, %ymm7
	vpaddw	%ymm1, %ymm2, %ymm2
	vmovdqa	64(%rax), %ymm5
	vpbroadcastd	4(%rsi), %ymm1
	vpmaddubsw	%ymm1, %ymm5, %ymm5
	vpmaddubsw	%ymm1, %ymm12, %ymm1
	vpaddw	%ymm4, %ymm5, %ymm5
	vpaddw	%ymm0, %ymm1, %ymm1
	vmovdqa	64(%rax), %ymm4
	vpbroadcastd	4(%rcx), %ymm0
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vmovdqa	64(%rax), %ymm12
	vpaddw	%ymm6, %ymm0, %ymm0
	vpbroadcastd	4(%rdx), %ymm6
	vpaddw	%ymm11, %ymm4, %ymm4
	vpmaddubsw	%ymm6, %ymm12, %ymm11
	vmovdqa	96(%rax), %ymm12
	vpaddw	%ymm9, %ymm11, %ymm11
	vpmaddubsw	%ymm6, %ymm12, %ymm6
	vmovdqa	128(%rax), %ymm12
	vpaddw	%ymm3, %ymm6, %ymm6
	vpbroadcastd	8(%rdi), %ymm3
	vpmaddubsw	%ymm3, %ymm12, %ymm9
	vmovdqa	160(%rax), %ymm12
	vpaddw	%ymm7, %ymm9, %ymm9
	vmovdqa	128(%rax), %ymm7
	vpmaddubsw	%ymm3, %ymm12, %ymm3
	vpaddw	%ymm2, %ymm3, %ymm3
	vpbroadcastd	8(%rsi), %ymm2
	vpmaddubsw	%ymm2, %ymm7, %ymm7
	vpmaddubsw	%ymm2, %ymm12, %ymm2
	vpaddw	%ymm5, %ymm7, %ymm7
	vpaddw	%ymm1, %ymm2, %ymm2
	vmovdqa	128(%rax), %ymm5
	vpbroadcastd	8(%rcx), %ymm1
	vpmaddubsw	%ymm1, %ymm5, %ymm5
	vpmaddubsw	%ymm1, %ymm12, %ymm1
	vpaddw	%ymm4, %ymm5, %ymm5
	vpaddw	%ymm0, %ymm1, %ymm1
	vmovdqa	128(%rax), %ymm4
	vpbroadcastd	8(%rdx), %ymm0
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vmovdqa	192(%rax), %ymm12
	vpaddw	%ymm6, %ymm0, %ymm0
	vpbroadcastd	12(%rdi), %ymm6
	vpaddw	%ymm11, %ymm4, %ymm4
	vpmaddubsw	%ymm6, %ymm12, %ymm11
	vmovdqa	224(%rax), %ymm12
	vpaddw	%ymm9, %ymm11, %ymm11
	vpmaddubsw	%ymm6, %ymm12, %ymm6
	vmovdqa	192(%rax), %ymm12
	vpaddw	%ymm3, %ymm6, %ymm6
	vpbroadcastd	12(%rsi), %ymm3
	vpmaddubsw	%ymm3, %ymm12, %ymm9
	vmovdqa	224(%rax), %ymm12
	vpaddw	%ymm7, %ymm9, %ymm9
	vpmaddubsw	%ymm3, %ymm12, %ymm3
	vpaddw	%ymm2, %ymm3, %ymm3
	vpbroadcastd	12(%rcx), %ymm2
	vmovdqa	192(%rax), %ymm7
	vpmaddubsw	%ymm2, %ymm7, %ymm7
	vpmaddubsw	%ymm2, %ymm12, %ymm2
	vpaddw	%ymm5, %ymm7, %ymm7
	vpaddw	%ymm1, %ymm2, %ymm2
	vmovdqa	192(%rax), %ymm5
	vpbroadcastd	12(%rdx), %ymm1
	vpmaddubsw	%ymm1, %ymm5, %ymm5
	vpmaddubsw	%ymm1, %ymm12, %ymm1
	vmovdqa	288(%rax), %ymm12
	vpaddw	%ymm4, %ymm5, %ymm5
	vpaddw	%ymm0, %ymm1, %ymm1
	vmovdqa	256(%rax), %ymm4
	vpbroadcastd	16(%rdi), %ymm0
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vmovdqa	256(%rax), %ymm12
	vpaddw	%ymm6, %ymm0, %ymm0
	vpbroadcastd	16(%rsi), %ymm6
	vpaddw	%ymm11, %ymm4, %ymm4
	vpmaddubsw	%ymm6, %ymm12, %ymm11
	vmovdqa	288(%rax), %ymm12
	vpaddw	%ymm9, %ymm11, %ymm11
	vpmaddubsw	%ymm6, %ymm12, %ymm6
	vmovdqa	256(%rax), %ymm12
	vpaddw	%ymm3, %ymm6, %ymm6
	vpbroadcastd	16(%rcx), %ymm3
	vpmaddubsw	%ymm3, %ymm12, %ymm9
	vmovdqa	288(%rax), %ymm12
	vpaddw	%ymm7, %ymm9, %ymm9
	vmovdqa	256(%rax), %ymm7
	vpmaddubsw	%ymm3, %ymm12, %ymm3
	vpaddw	%ymm2, %ymm3, %ymm3
	vpbroadcastd	16(%rdx), %ymm2
	vpmaddubsw	%ymm2, %ymm7, %ymm7
	vpmaddubsw	%ymm2, %ymm12, %ymm2
	vmovdqa	352(%rax), %ymm12
	vpaddw	%ymm5, %ymm7, %ymm7
	vpaddw	%ymm1, %ymm2, %ymm2
	vmovdqa	320(%rax), %ymm5
	vpbroadcastd	20(%rdi), %ymm1
	vpmaddubsw	%ymm1, %ymm5, %ymm5
	vpmaddubsw	%ymm1, %ymm12, %ymm1
	vpaddw	%ymm4, %ymm5, %ymm5
	vpaddw	%ymm0, %ymm1, %ymm1
	vmovdqa	320(%rax), %ymm4
	vpbroadcastd	20(%rsi), %ymm0
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vpaddw	%ymm11, %ymm4, %ymm4
	vpaddw	%ymm6, %ymm0, %ymm0
	vmovdqa	320(%rax), %ymm11
	vpbroadcastd	20(%rcx), %ymm6
	vpmaddubsw	%ymm6, %ymm11, %ymm11
	vpmaddubsw	%ymm6, %ymm12, %ymm6
	vmovdqa	320(%rax), %ymm12
	vpaddw	%ymm3, %ymm6, %ymm6
	vpbroadcastd	20(%rdx), %ymm3
	vpaddw	%ymm9, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm12, %ymm9
	vmovdqa	352(%rax), %ymm12
	vpaddw	%ymm7, %ymm9, %ymm9
	vmovdqa	384(%rax), %ymm7
	vpmaddubsw	%ymm3, %ymm12, %ymm3
	vmovdqa	416(%rax), %ymm12
	vpaddw	%ymm2, %ymm3, %ymm3
	vpbroadcastd	24(%rdi), %ymm2
	vpmaddubsw	%ymm2, %ymm7, %ymm7
	vpmaddubsw	%ymm2, %ymm12, %ymm2
	vpaddw	%ymm5, %ymm7, %ymm7
	vpaddw	%ymm1, %ymm2, %ymm2
	vmovdqa	384(%rax), %ymm5
	vpbroadcastd	24(%rsi), %ymm1
	vpmaddubsw	%ymm1, %ymm5, %ymm5
	vpmaddubsw	%ymm1, %ymm12, %ymm1
	vpaddw	%ymm4, %ymm5, %ymm5
	vpaddw	%ymm0, %ymm1, %ymm1
	vmovdqa	384(%rax), %ymm4
	vpbroadcastd	24(%rcx), %ymm0
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vpaddw	%ymm11, %ymm4, %ymm4
	vpaddw	%ymm6, %ymm0, %ymm0
	vpbroadcastd	24(%rdx), %ymm6
	vmovdqa	384(%rax), %ymm11
	vpmaddubsw	%ymm6, %ymm11, %ymm11
	vpmaddubsw	%ymm6, %ymm12, %ymm6
	vmovdqa	480(%rax), %ymm12
	vpaddw	%ymm9, %ymm11, %ymm11
	vpaddw	%ymm3, %ymm6, %ymm9
	vpbroadcastd	28(%rdi), %ymm3
	vmovdqa	448(%rax), %ymm6
	vpmaddubsw	%ymm3, %ymm6, %ymm6
	vpmaddubsw	%ymm3, %ymm12, %ymm3
	vpaddw	%ymm7, %ymm6, %ymm7
	vpaddw	%ymm2, %ymm3, %ymm3
	vmovdqa	448(%rax), %ymm6
	vpbroadcastd	28(%rsi), %ymm2
	vpmaddwd	%ymm8, %ymm7, %ymm7
	vpmaddwd	%ymm8, %ymm3, %ymm3
	vpmaddubsw	%ymm2, %ymm6, %ymm6
	vpmaddubsw	%ymm2, %ymm12, %ymm2
	vpaddw	%ymm5, %ymm6, %ymm6
	vpaddw	%ymm1, %ymm2, %ymm2
	vmovdqa	448(%rax), %ymm5
	vpbroadcastd	28(%rcx), %ymm1
	vpmaddwd	%ymm8, %ymm6, %ymm6
	vpmaddwd	%ymm8, %ymm2, %ymm2
	vpmaddubsw	%ymm1, %ymm5, %ymm5
	vpmaddubsw	%ymm1, %ymm12, %ymm1
	vpaddw	%ymm4, %ymm5, %ymm5
	vpaddw	%ymm0, %ymm1, %ymm1
	vmovdqa	448(%rax), %ymm4
	vpbroadcastd	28(%rdx), %ymm0
	vpmaddwd	%ymm8, %ymm5, %ymm5
	vpmaddwd	%ymm8, %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vpaddw	%ymm9, %ymm0, %ymm0
	vpbroadcastd	32(%rdi), %ymm9
	vpaddw	%ymm11, %ymm4, %ymm4
	vpmaddwd	%ymm8, %ymm0, %ymm0
	vpmaddwd	%ymm8, %ymm4, %ymm4
	vpaddd	%ymm9, %ymm7, %ymm7
	vpaddd	%ymm9, %ymm3, %ymm3
	vpbroadcastd	32(%rsi), %ymm9
	vaddps	%ymm3, %ymm10, %ymm3
	vaddps	%ymm7, %ymm10, %ymm7
	addq	$512, %rax
	addq	$64, %rdi
	addq	$64, %rsi
	addq	$64, %rcx
	addq	$64, %rdx
	vpaddd	%ymm9, %ymm6, %ymm6
	vpaddd	%ymm9, %ymm2, %ymm2
	vpbroadcastd	-32(%rcx), %ymm9
	vaddps	%ymm2, %ymm10, %ymm2
	vaddps	%ymm6, %ymm10, %ymm6
	vpaddd	%ymm9, %ymm5, %ymm5
	vpaddd	%ymm9, %ymm1, %ymm1
	vpbroadcastd	-32(%rdx), %ymm9
	vaddps	%ymm1, %ymm10, %ymm1
	vaddps	%ymm5, %ymm10, %ymm5
	vpaddd	%ymm9, %ymm4, %ymm4
	vpaddd	%ymm9, %ymm0, %ymm0
	vbroadcastss	-4(%rdi), %ymm9
	vaddps	%ymm4, %ymm10, %ymm4
	vaddps	%ymm0, %ymm10, %ymm0
	vfmadd231ps	%ymm9, %ymm3, %ymm14
	vbroadcastss	-4(%rsi), %ymm3
	vfmadd231ps	%ymm9, %ymm7, %ymm15
	vfmadd213ps	(%rsp), %ymm3, %ymm2
	vfmadd231ps	%ymm3, %ymm6, %ymm13
	vmovaps	%ymm2, (%rsp)
	vbroadcastss	-4(%rcx), %ymm2
	vfmadd213ps	96(%rsp), %ymm2, %ymm1
	vfmadd213ps	128(%rsp), %ymm2, %ymm5
	vmovaps	%ymm1, 96(%rsp)
	vbroadcastss	-4(%rdx), %ymm1
	vfmadd213ps	64(%rsp), %ymm1, %ymm4
	vmovaps	%ymm5, 128(%rsp)
	vfmadd213ps	32(%rsp), %ymm1, %ymm0
	vmovaps	%ymm4, 64(%rsp)
	vmovaps	%ymm0, 32(%rsp)
	cmpq	%rax, %r8
	jne	.Lz_8_261
	vmovaps	(%rsp), %ymm12
	vmovaps	%ymm5, %ymm0
.Lz_8_260:
	vmovaps	(%r10), %ymm7
	vmovaps	160(%r10), %ymm4
	vfmadd132ps	(%r9), %ymm7, %ymm15
	vmovaps	32(%r10), %ymm7
	vmovaps	192(%r10), %ymm5
	vmovaps	%ymm15, (%r10)
	vfmadd132ps	32(%r9), %ymm7, %ymm14
	vmovaps	64(%r10), %ymm7
	vmovaps	%ymm14, 32(%r10)
	vfmadd132ps	(%r9), %ymm7, %ymm13
	vmovaps	96(%r10), %ymm7
	vmovaps	%ymm13, 64(%r10)
	vfmadd132ps	32(%r9), %ymm7, %ymm12
	vmovaps	128(%r10), %ymm7
	vmovaps	%ymm12, 96(%r10)
	vfmadd132ps	(%r9), %ymm7, %ymm0
	vmovaps	224(%r10), %ymm7
	vmovaps	%ymm0, 128(%r10)
	vmovaps	96(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%r10)
	vmovaps	64(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	%ymm0, 192(%r10)
	vmovaps	32(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm7, %ymm0
	vmovaps	%ymm0, 224(%r10)
	vzeroupper
	leaq	-24(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%rbp
	ret
.Lz_8_262:
	vxorps	%xmm7, %xmm7, %xmm7
	vmovaps	%ymm7, 32(%rsp)
	vmovaps	%ymm7, 64(%rsp)
	vmovaps	%ymm7, 96(%rsp)
	vmovaps	%ymm7, %ymm12
	vmovaps	%ymm7, 128(%rsp)
	vmovaps	%ymm7, %ymm13
	vmovaps	%ymm7, %ymm14
	vmovaps	%ymm7, %ymm15
	vmovaps	%ymm7, %ymm0
	jmp	.Lz_8_260
	.p2align 5
.Lz_8_C16:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.p2align 6
	.globl g_4
g_4:
	endbr64
	pushq	%rbp
	movq	%rsi, %rax
	movq	%rdi, %r11
	movq	%rsp, %rbp
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	movl	%ecx, %ebx
	andq	$-32, %rsp
	subq	$416, %rsp
	movq	(%rsi), %rdi
	movq	16(%rbp), %r10
	movq	8(%rsi), %rsi
	movq	16(%rax), %rcx
	movq	24(%rax), %r13
	cmpl	%r8d, %ebx
	jge	.Lg_4_286
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm5, %xmm5, %xmm5
	vmovaps	%ymm5, 128(%rsp)
	leaq	(%r12,%rdx,4), %rax
	addq	%r12, %r8
	salq	$6, %rax
	salq	$9, %r8
	vmovaps	%ymm5, 160(%rsp)
	addq	%rax, %rdi
	addq	%rax, %rsi
	addq	%rax, %rcx
	addq	%r11, %r8
	vmovaps	%ymm5, 192(%rsp)
	leaq	0(%r13,%rax), %rdx
	movq	%r12, %rax
	vmovaps	%ymm5, 224(%rsp)
	salq	$9, %rax
	vmovaps	%ymm5, 256(%rsp)
	addq	%r11, %rax
	movl	$1, %r11d
	vmovaps	%ymm5, 288(%rsp)
	vmovaps	%ymm5, 320(%rsp)
	vmovaps	%ymm5, 352(%rsp)
	vmovd	%r11d, %xmm5
	vpbroadcastw	%xmm5, %ymm5
	vmovdqa	%ymm5, 384(%rsp)
	.p2align 4,,10
	.p2align 3
.Lg_4_285:
	vmovdqa	(%rax), %ymm3
	vmovdqa	32(%rax), %ymm2
	vpbroadcastd	(%rdx), %ymm0
	vpbroadcastd	(%rdi), %ymm6
	vpbroadcastd	(%rsi), %ymm5
	vpbroadcastd	(%rcx), %ymm4
	vmovdqa	64(%rax), %ymm1
	vpbroadcastd	4(%rdi), %ymm7
	vpmaddubsw	%ymm6, %ymm3, %ymm10
	vpmaddubsw	%ymm6, %ymm2, %ymm6
	vpmaddubsw	%ymm5, %ymm3, %ymm9
	vpmaddubsw	%ymm4, %ymm3, %ymm8
	vpmaddubsw	%ymm5, %ymm2, %ymm5
	vpmaddubsw	%ymm4, %ymm2, %ymm4
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm2, %ymm2
	vmovdqa	96(%rax), %ymm0
	vpmaddubsw	%ymm7, %ymm1, %ymm12
	vpmaddubsw	%ymm7, %ymm0, %ymm7
	vpaddw	%ymm6, %ymm7, %ymm7
	vpbroadcastd	4(%rsi), %ymm6
	vpmaddubsw	%ymm6, %ymm1, %ymm11
	vpmaddubsw	%ymm6, %ymm0, %ymm6
	vpaddw	%ymm10, %ymm12, %ymm12
	vpaddw	%ymm5, %ymm6, %ymm10
	vpbroadcastd	4(%rcx), %ymm5
	vpaddw	%ymm9, %ymm11, %ymm11
	vpmaddubsw	%ymm5, %ymm1, %ymm9
	vpmaddubsw	%ymm5, %ymm0, %ymm5
	vpaddw	%ymm4, %ymm5, %ymm6
	vpbroadcastd	4(%rdx), %ymm4
	vmovdqa	128(%rax), %ymm5
	vpmaddubsw	%ymm4, %ymm0, %ymm0
	vpmaddubsw	%ymm4, %ymm1, %ymm1
	vmovdqa	160(%rax), %ymm4
	vpaddw	%ymm2, %ymm0, %ymm0
	vpbroadcastd	8(%rdi), %ymm2
	vpaddw	%ymm8, %ymm9, %ymm9
	vpmaddubsw	%ymm2, %ymm5, %ymm8
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vpaddw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm7, %ymm2, %ymm3
	vpbroadcastd	8(%rsi), %ymm2
	vpmaddubsw	%ymm2, %ymm5, %ymm7
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vpaddw	%ymm10, %ymm2, %ymm2
	vpbroadcastd	8(%rcx), %ymm10
	vpaddw	%ymm11, %ymm7, %ymm7
	vpmaddubsw	%ymm10, %ymm5, %ymm11
	vpaddw	%ymm9, %ymm11, %ymm11
	vpbroadcastd	8(%rdx), %ymm9
	vpmaddubsw	%ymm10, %ymm4, %ymm10
	vpmaddubsw	%ymm9, %ymm5, %ymm5
	vpmaddubsw	%ymm9, %ymm4, %ymm4
	vpaddw	%ymm6, %ymm10, %ymm10
	vpaddw	%ymm1, %ymm5, %ymm6
	vmovdqa	192(%rax), %ymm1
	vpaddw	%ymm0, %ymm4, %ymm5
	vmovdqa	224(%rax), %ymm0
	vpbroadcastd	12(%rdi), %ymm4
	vpmaddubsw	%ymm4, %ymm1, %ymm9
	vpmaddubsw	%ymm4, %ymm0, %ymm4
	vpaddw	%ymm3, %ymm4, %ymm4
	vpbroadcastd	12(%rsi), %ymm3
	vpaddw	%ymm12, %ymm8, %ymm8
	vpaddw	%ymm8, %ymm9, %ymm9
	vpmaddubsw	%ymm3, %ymm1, %ymm8
	vpmaddubsw	%ymm3, %ymm0, %ymm3
	vpaddw	%ymm2, %ymm3, %ymm3
	vpbroadcastd	12(%rcx), %ymm2
	vpaddw	%ymm7, %ymm8, %ymm8
	vpmaddubsw	%ymm2, %ymm1, %ymm7
	vpmaddubsw	%ymm2, %ymm0, %ymm2
	vpaddw	%ymm10, %ymm2, %ymm2
	vpbroadcastd	12(%rdx), %ymm10
	vpmaddubsw	%ymm10, %ymm0, %ymm0
	vpmaddubsw	%ymm10, %ymm1, %ymm1
	vpaddw	%ymm5, %ymm0, %ymm0
	vmovdqa	384(%rsp), %ymm5
	vpaddw	%ymm6, %ymm1, %ymm1
	vpbroadcastd	32(%rdi), %ymm6
	vpmaddwd	%ymm5, %ymm9, %ymm9
	vpmaddwd	%ymm5, %ymm4, %ymm4
	vpaddw	%ymm11, %ymm7, %ymm7
	vpmaddwd	%ymm5, %ymm8, %ymm8
	vpaddd	%ymm6, %ymm9, %ymm11
	vpaddd	%ymm6, %ymm4, %ymm6
	vmovdqa	%ymm5, %ymm4
	vpbroadcastd	32(%rsi), %ymm5
	vpmaddwd	%ymm4, %ymm3, %ymm3
	vpaddd	%ymm5, %ymm8, %ymm10
	vpaddd	%ymm5, %ymm3, %ymm5
	vpbroadcastd	32(%rcx), %ymm3
	vpmaddwd	%ymm4, %ymm2, %ymm2
	vpaddd	%ymm3, %ymm2, %ymm2
	vpmaddwd	%ymm4, %ymm7, %ymm7
	vpaddd	%ymm3, %ymm7, %ymm7
	vmovdqa	%ymm2, %ymm3
	vpbroadcastd	32(%rdx), %ymm2
	vpmaddwd	%ymm4, %ymm1, %ymm1
	vpmaddwd	%ymm4, %ymm0, %ymm0
	vpaddd	%ymm2, %ymm1, %ymm1
	vpaddd	%ymm2, %ymm0, %ymm0
	vmovdqa	%ymm7, 96(%rsp)
	vmovdqa	%ymm3, 64(%rsp)
	vmovdqa	%ymm1, 32(%rsp)
	vmovdqa	%ymm0, (%rsp)
	vmovdqa	256(%rax), %ymm3
	vmovdqa	288(%rax), %ymm2
	vpbroadcastd	16(%rdx), %ymm0
	vpbroadcastd	16(%rdi), %ymm12
	vpbroadcastd	16(%rsi), %ymm9
	vpbroadcastd	16(%rcx), %ymm4
	vmovdqa	320(%rax), %ymm1
	vpbroadcastd	20(%rdi), %ymm7
	vpmaddubsw	%ymm12, %ymm3, %ymm14
	vpmaddubsw	%ymm12, %ymm2, %ymm12
	vpmaddubsw	%ymm9, %ymm3, %ymm15
	vpmaddubsw	%ymm4, %ymm3, %ymm13
	vpmaddubsw	%ymm9, %ymm2, %ymm9
	vpmaddubsw	%ymm4, %ymm2, %ymm4
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm2, %ymm2
	vmovdqa	352(%rax), %ymm0
	vpmaddubsw	%ymm7, %ymm1, %ymm8
	vpmaddubsw	%ymm7, %ymm0, %ymm7
	vpaddw	%ymm12, %ymm7, %ymm7
	vpbroadcastd	20(%rsi), %ymm12
	vpaddw	%ymm14, %ymm8, %ymm8
	vpmaddubsw	%ymm12, %ymm1, %ymm14
	vpmaddubsw	%ymm12, %ymm0, %ymm12
	vpaddw	%ymm15, %ymm14, %ymm15
	vpaddw	%ymm9, %ymm12, %ymm14
	vpbroadcastd	20(%rcx), %ymm9
	vpmaddubsw	%ymm9, %ymm1, %ymm12
	vpmaddubsw	%ymm9, %ymm0, %ymm9
	vpaddw	%ymm13, %ymm12, %ymm13
	vpaddw	%ymm4, %ymm9, %ymm12
	vpbroadcastd	20(%rdx), %ymm4
	vmovdqa	384(%rax), %ymm9
	vpmaddubsw	%ymm4, %ymm0, %ymm0
	vpmaddubsw	%ymm4, %ymm1, %ymm1
	vmovdqa	416(%rax), %ymm4
	vpaddw	%ymm2, %ymm0, %ymm0
	vpbroadcastd	24(%rdi), %ymm2
	vpaddw	%ymm3, %ymm1, %ymm1
	vpmaddubsw	%ymm2, %ymm9, %ymm3
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vpaddw	%ymm8, %ymm3, %ymm8
	vpaddw	%ymm7, %ymm2, %ymm3
	vpbroadcastd	24(%rsi), %ymm2
	vpmaddubsw	%ymm2, %ymm9, %ymm7
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vpaddw	%ymm14, %ymm2, %ymm2
	vpbroadcastd	24(%rcx), %ymm14
	vpaddw	%ymm15, %ymm7, %ymm7
	vpmaddubsw	%ymm14, %ymm9, %ymm15
	vpmaddubsw	%ymm14, %ymm4, %ymm14
	vpaddw	%ymm12, %ymm14, %ymm14
	vpbroadcastd	24(%rdx), %ymm12
	vpmaddubsw	%ymm12, %ymm9, %ymm9
	vpmaddubsw	%ymm12, %ymm4, %ymm4
	vpaddw	%ymm13, %ymm15, %ymm15
	vpaddw	%ymm0, %ymm4, %ymm12
	vmovdqa	480(%rax), %ymm0
	vpbroadcastd	28(%rdi), %ymm4
	vpaddw	%ymm1, %ymm9, %ymm13
	vmovdqa	448(%rax), %ymm1
	vpmaddubsw	%ymm4, %ymm1, %ymm9
	vpmaddubsw	%ymm4, %ymm0, %ymm4
	vpaddw	%ymm3, %ymm4, %ymm4
	vpbroadcastd	28(%rsi), %ymm3
	vpaddw	%ymm8, %ymm9, %ymm9
	vpmaddubsw	%ymm3, %ymm1, %ymm8
	vpmaddubsw	%ymm3, %ymm0, %ymm3
	vpaddw	%ymm2, %ymm3, %ymm3
	vpbroadcastd	28(%rcx), %ymm2
	vpaddw	%ymm7, %ymm8, %ymm8
	vpmaddubsw	%ymm2, %ymm1, %ymm7
	vpmaddubsw	%ymm2, %ymm0, %ymm2
	vpaddw	%ymm14, %ymm2, %ymm2
	vpbroadcastd	28(%rdx), %ymm14
	vpmaddubsw	%ymm14, %ymm1, %ymm1
	vpmaddubsw	%ymm14, %ymm0, %ymm0
	vpaddw	%ymm13, %ymm1, %ymm1
	vmovdqa	384(%rsp), %ymm13
	vpmaddwd	%ymm13, %ymm9, %ymm9
	vpmaddwd	%ymm13, %ymm3, %ymm3
	addq	$64, %rdi
	addq	$64, %rsi
	vpaddd	%ymm5, %ymm3, %ymm3
	vpaddd	%ymm11, %ymm9, %ymm9
	addq	$64, %rcx
	addq	$64, %rdx
	vbroadcastss	-4(%rdi), %ymm5
	vpaddw	%ymm15, %ymm7, %ymm7
	vpaddw	%ymm12, %ymm0, %ymm0
	addq	$512, %rax
	vaddps	.Lg_4_C15(%rip), %ymm9, %ymm9
	vfmadd213ps	352(%rsp), %ymm5, %ymm9
	vpmaddwd	%ymm13, %ymm4, %ymm4
	vpaddd	%ymm6, %ymm4, %ymm4
	vpmaddwd	%ymm13, %ymm7, %ymm7
	vpmaddwd	%ymm13, %ymm2, %ymm2
	vpaddd	96(%rsp), %ymm7, %ymm7
	vpaddd	64(%rsp), %ymm2, %ymm2
	vpmaddwd	%ymm13, %ymm1, %ymm1
	vpmaddwd	%ymm13, %ymm0, %ymm0
	vpaddd	32(%rsp), %ymm1, %ymm1
	vpaddd	(%rsp), %ymm0, %ymm0
	vmovaps	%ymm9, 352(%rsp)
	vaddps	.Lg_4_C15(%rip), %ymm4, %ymm4
	vfmadd213ps	320(%rsp), %ymm5, %ymm4
	vaddps	.Lg_4_C15(%rip), %ymm3, %ymm3
	vaddps	.Lg_4_C15(%rip), %ymm2, %ymm2
	vmovaps	%ymm4, 320(%rsp)
	vbroadcastss	-4(%rsi), %ymm4
	vfmadd213ps	256(%rsp), %ymm4, %ymm3
	vpmaddwd	%ymm13, %ymm8, %ymm8
	vpaddd	%ymm10, %ymm8, %ymm8
	vmovaps	%ymm3, 256(%rsp)
	vbroadcastss	-4(%rcx), %ymm3
	vfmadd213ps	192(%rsp), %ymm3, %ymm2
	vaddps	.Lg_4_C15(%rip), %ymm7, %ymm7
	vfmadd213ps	224(%rsp), %ymm3, %ymm7
	vaddps	.Lg_4_C15(%rip), %ymm8, %ymm8
	vaddps	.Lg_4_C15(%rip), %ymm1, %ymm1
	vfmadd213ps	288(%rsp), %ymm4, %ymm8
	vmovaps	%ymm2, 192(%rsp)
	vbroadcastss	-4(%rdx), %ymm2
	vfmadd213ps	160(%rsp), %ymm2, %ymm1
	vaddps	.Lg_4_C15(%rip), %ymm0, %ymm0
	vmovaps	%ymm7, 224(%rsp)
	vfmadd213ps	128(%rsp), %ymm2, %ymm0
	vmovaps	%ymm8, 288(%rsp)
	vmovaps	%ymm1, 160(%rsp)
	vmovaps	%ymm0, 128(%rsp)
	cmpq	%rax, %r8
	jne	.Lg_4_285
	vmovaps	%ymm9, %ymm0
.Lg_4_284:
	vmovaps	(%r10), %ymm5
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	32(%r10), %ymm5
	vmovaps	%ymm0, (%r10)
	vmovaps	320(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm5, %ymm0
	vmovaps	64(%r10), %ymm5
	vmovaps	%ymm0, 32(%r10)
	vmovaps	288(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	96(%r10), %ymm5
	vmovaps	%ymm0, 64(%r10)
	vmovaps	256(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm5, %ymm0
	vmovaps	128(%r10), %ymm5
	vmovaps	%ymm0, 96(%r10)
	vmovaps	224(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	160(%r10), %ymm5
	vmovaps	%ymm0, 128(%r10)
	vmovaps	192(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm5, %ymm0
	vmovaps	192(%r10), %ymm5
	vmovaps	%ymm0, 160(%r10)
	vmovaps	160(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	224(%r10), %ymm5
	vmovaps	%ymm0, 192(%r10)
	vmovaps	128(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm5, %ymm0
	vmovaps	%ymm0, 224(%r10)
	vzeroupper
	leaq	-24(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%rbp
	ret
.Lg_4_286:
	vxorps	%xmm5, %xmm5, %xmm5
	vmovaps	%ymm5, 128(%rsp)
	vmovaps	%ymm5, %ymm0
	vmovaps	%ymm5, 160(%rsp)
	vmovaps	%ymm5, 192(%rsp)
	vmovaps	%ymm5, 224(%rsp)
	vmovaps	%ymm5, 256(%rsp)
	vmovaps	%ymm5, 288(%rsp)
	vmovaps	%ymm5, 320(%rsp)
	vmovaps	%ymm5, 352(%rsp)
	jmp	.Lg_4_284
	.p2align 5
.Lg_4_C15:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.p2align 6
	.globl z_4
z_4:
	endbr64
	pushq	%rbp
	movq	%rsi, %rax
	movq	%rdi, %r11
	movq	%rsp, %rbp
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-32, %rsp
	movl	%ecx, %ebx
	subq	$384, %rsp
	movq	(%rsi), %rdi
	movq	16(%rbp), %r10
	movq	8(%rsi), %rsi
	movq	16(%rax), %rcx
	movq	24(%rax), %r13
	cmpl	%r8d, %ebx
	jge	.Lz_4_286
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm5, %xmm5, %xmm5
	leaq	(%r12,%rdx,4), %rax
	addq	%r12, %r8
	vmovaps	%ymm5, 96(%rsp)
	vmovaps	%ymm5, 128(%rsp)
	salq	$6, %rax
	salq	$9, %r8
	vmovaps	%ymm5, 160(%rsp)
	vmovaps	%ymm5, 192(%rsp)
	addq	%rax, %rdi
	addq	%rax, %rsi
	addq	%rax, %rcx
	leaq	0(%r13,%rax), %rdx
	movq	%r12, %rax
	addq	%r11, %r8
	vmovaps	%ymm5, 224(%rsp)
	vmovaps	%ymm5, 256(%rsp)
	salq	$9, %rax
	vmovaps	%ymm5, 288(%rsp)
	vmovaps	%ymm5, 320(%rsp)
	addq	%r11, %rax
	movl	$1, %r11d
	vmovd	%r11d, %xmm5
	vpbroadcastw	%xmm5, %ymm5
	vmovdqa	%ymm5, 352(%rsp)
	.p2align 4
	.p2align 3
.Lz_4_285:
	vmovdqa	32(%rax), %ymm1
	vmovdqa	(%rax), %ymm0
	vpbroadcastd	(%rdi), %ymm3
	vpbroadcastd	(%rsi), %ymm5
	vpbroadcastd	(%rcx), %ymm4
	vpbroadcastd	(%rdx), %ymm2
	vmovdqa	64(%rax), %ymm10
	vmovdqa	96(%rax), %ymm11
	vmovdqa	160(%rax), %ymm12
	vmovdqa	352(%rsp), %ymm14
	vpmaddubsw	%ymm3, %ymm0, %ymm9
	vpmaddubsw	%ymm3, %ymm1, %ymm3
	vpmaddubsw	%ymm5, %ymm0, %ymm8
	vpmaddubsw	%ymm4, %ymm0, %ymm6
	vpmaddubsw	%ymm5, %ymm1, %ymm5
	vpmaddubsw	%ymm4, %ymm1, %ymm4
	vpmaddubsw	%ymm2, %ymm0, %ymm0
	vpmaddubsw	%ymm2, %ymm1, %ymm2
	vpbroadcastd	4(%rdi), %ymm1
	vpmaddubsw	%ymm1, %ymm10, %ymm7
	vpmaddubsw	%ymm1, %ymm11, %ymm1
	vpaddw	%ymm3, %ymm1, %ymm1
	vpbroadcastd	4(%rsi), %ymm3
	vpaddw	%ymm9, %ymm7, %ymm7
	vpmaddubsw	%ymm3, %ymm10, %ymm9
	vpmaddubsw	%ymm3, %ymm11, %ymm3
	vpaddw	%ymm5, %ymm3, %ymm3
	vpbroadcastd	4(%rcx), %ymm5
	vpaddw	%ymm8, %ymm9, %ymm9
	vpmaddubsw	%ymm5, %ymm10, %ymm8
	vpmaddubsw	%ymm5, %ymm11, %ymm5
	vpaddw	%ymm4, %ymm5, %ymm5
	vpbroadcastd	4(%rdx), %ymm4
	vpaddw	%ymm6, %ymm8, %ymm8
	vpmaddubsw	%ymm4, %ymm10, %ymm6
	vpmaddubsw	%ymm4, %ymm11, %ymm4
	vmovdqa	128(%rax), %ymm11
	vpaddw	%ymm0, %ymm6, %ymm6
	vpbroadcastd	8(%rdi), %ymm0
	vpaddw	%ymm2, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm11, %ymm10
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vpaddw	%ymm1, %ymm0, %ymm2
	vpbroadcastd	8(%rsi), %ymm0
	vpaddw	%ymm7, %ymm10, %ymm10
	vpmaddubsw	%ymm0, %ymm11, %ymm7
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vpaddw	%ymm3, %ymm0, %ymm1
	vpbroadcastd	8(%rcx), %ymm0
	vpaddw	%ymm9, %ymm7, %ymm7
	vpmaddubsw	%ymm0, %ymm11, %ymm3
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vpaddw	%ymm5, %ymm0, %ymm0
	vpbroadcastd	8(%rdx), %ymm5
	vpaddw	%ymm8, %ymm3, %ymm3
	vpmaddubsw	%ymm5, %ymm11, %ymm9
	vpmaddubsw	%ymm5, %ymm12, %ymm5
	vmovdqa	192(%rax), %ymm11
	vmovdqa	224(%rax), %ymm12
	vpaddw	%ymm4, %ymm5, %ymm8
	vpbroadcastd	12(%rdi), %ymm4
	vpaddw	%ymm6, %ymm9, %ymm9
	vpmaddubsw	%ymm4, %ymm11, %ymm6
	vpmaddubsw	%ymm4, %ymm12, %ymm4
	vpaddw	%ymm2, %ymm4, %ymm4
	vpbroadcastd	12(%rsi), %ymm2
	vpaddw	%ymm10, %ymm6, %ymm6
	vpmaddwd	%ymm14, %ymm4, %ymm4
	vpmaddwd	%ymm14, %ymm6, %ymm6
	vpmaddubsw	%ymm2, %ymm11, %ymm5
	vpmaddubsw	%ymm2, %ymm12, %ymm2
	vpaddw	%ymm1, %ymm2, %ymm2
	vpbroadcastd	12(%rcx), %ymm1
	vpaddw	%ymm7, %ymm5, %ymm5
	vpmaddwd	%ymm14, %ymm2, %ymm2
	vpmaddwd	%ymm14, %ymm5, %ymm5
	vpmaddubsw	%ymm1, %ymm11, %ymm7
	vpmaddubsw	%ymm1, %ymm12, %ymm1
	vpaddw	%ymm0, %ymm1, %ymm1
	vpbroadcastd	12(%rdx), %ymm0
	vpaddw	%ymm3, %ymm7, %ymm7
	vpmaddwd	%ymm14, %ymm1, %ymm1
	vpmaddwd	%ymm14, %ymm7, %ymm7
	vpmaddubsw	%ymm0, %ymm11, %ymm3
	vpmaddubsw	%ymm0, %ymm12, %ymm0
	vpaddw	%ymm8, %ymm0, %ymm0
	vpbroadcastd	32(%rdi), %ymm8
	vpaddw	%ymm9, %ymm3, %ymm3
	vpmaddwd	%ymm14, %ymm0, %ymm0
	vpmaddwd	%ymm14, %ymm3, %ymm3
	vpaddd	%ymm8, %ymm6, %ymm13
	vpaddd	%ymm8, %ymm4, %ymm6
	vpbroadcastd	32(%rsi), %ymm4
	vpaddd	%ymm4, %ymm5, %ymm12
	vpaddd	%ymm4, %ymm2, %ymm5
	vpbroadcastd	32(%rcx), %ymm2
	vpaddd	%ymm2, %ymm1, %ymm4
	vpbroadcastd	32(%rdx), %ymm1
	vpaddd	%ymm2, %ymm7, %ymm11
	vmovdqa	%ymm4, %ymm7
	vmovdqa	%ymm7, 64(%rsp)
	vpaddd	%ymm1, %ymm3, %ymm3
	vpaddd	%ymm1, %ymm0, %ymm0
	vmovdqa	%ymm3, %ymm7
	vmovdqa	%ymm0, %ymm2
	vmovdqa	%ymm7, 32(%rsp)
	vmovdqa	%ymm2, (%rsp)
	vpbroadcastd	16(%rdi), %ymm0
	vmovdqa	256(%rax), %ymm1
	vmovdqa	288(%rax), %ymm8
	vpbroadcastd	16(%rsi), %ymm9
	vpbroadcastd	16(%rcx), %ymm3
	vpbroadcastd	16(%rdx), %ymm2
	vmovdqa	352(%rax), %ymm4
	vpmaddubsw	%ymm0, %ymm1, %ymm7
	vpmaddubsw	%ymm9, %ymm1, %ymm15
	vpmaddubsw	%ymm0, %ymm8, %ymm0
	vpmaddubsw	%ymm9, %ymm8, %ymm9
	vpmaddubsw	%ymm3, %ymm1, %ymm14
	vpmaddubsw	%ymm2, %ymm1, %ymm10
	vpmaddubsw	%ymm3, %ymm8, %ymm3
	vpbroadcastd	20(%rdi), %ymm1
	vpmaddubsw	%ymm2, %ymm8, %ymm2
	vmovdqa	320(%rax), %ymm8
	vpmaddubsw	%ymm1, %ymm8, %ymm8
	vpmaddubsw	%ymm1, %ymm4, %ymm1
	vmovdqa	320(%rax), %ymm4
	vpaddw	%ymm0, %ymm1, %ymm1
	vpbroadcastd	20(%rsi), %ymm0
	vpaddw	%ymm7, %ymm8, %ymm8
	vpmaddubsw	%ymm0, %ymm4, %ymm7
	vmovdqa	352(%rax), %ymm4
	vpaddw	%ymm15, %ymm7, %ymm7
	vpmaddubsw	%ymm0, %ymm4, %ymm0
	vmovdqa	320(%rax), %ymm4
	vpaddw	%ymm9, %ymm0, %ymm0
	vpbroadcastd	20(%rcx), %ymm9
	vpmaddubsw	%ymm9, %ymm4, %ymm15
	vmovdqa	352(%rax), %ymm4
	vpaddw	%ymm14, %ymm15, %ymm15
	vpmaddubsw	%ymm9, %ymm4, %ymm9
	vmovdqa	320(%rax), %ymm4
	vpaddw	%ymm3, %ymm9, %ymm9
	vpbroadcastd	20(%rdx), %ymm3
	vpmaddubsw	%ymm3, %ymm4, %ymm14
	vmovdqa	352(%rax), %ymm4
	vpaddw	%ymm10, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm4, %ymm3
	vmovdqa	384(%rax), %ymm4
	vpaddw	%ymm2, %ymm3, %ymm3
	vpbroadcastd	24(%rdi), %ymm2
	vpmaddubsw	%ymm2, %ymm4, %ymm10
	vmovdqa	416(%rax), %ymm4
	vpaddw	%ymm8, %ymm10, %ymm10
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vmovdqa	384(%rax), %ymm4
	vpaddw	%ymm1, %ymm2, %ymm2
	vpbroadcastd	24(%rsi), %ymm1
	vpmaddubsw	%ymm1, %ymm4, %ymm8
	vmovdqa	416(%rax), %ymm4
	vpaddw	%ymm7, %ymm8, %ymm8
	vpmaddubsw	%ymm1, %ymm4, %ymm1
	vmovdqa	384(%rax), %ymm4
	vpaddw	%ymm0, %ymm1, %ymm1
	vpbroadcastd	24(%rcx), %ymm0
	vpmaddubsw	%ymm0, %ymm4, %ymm7
	vmovdqa	416(%rax), %ymm4
	vpaddw	%ymm15, %ymm7, %ymm7
	vpmaddubsw	%ymm0, %ymm4, %ymm0
	vmovdqa	384(%rax), %ymm4
	vpaddw	%ymm9, %ymm0, %ymm0
	vpbroadcastd	24(%rdx), %ymm9
	vpmaddubsw	%ymm9, %ymm4, %ymm15
	vmovdqa	416(%rax), %ymm4
	vpaddw	%ymm14, %ymm15, %ymm15
	vpmaddubsw	%ymm9, %ymm4, %ymm9
	vmovdqa	448(%rax), %ymm4
	vpaddw	%ymm3, %ymm9, %ymm14
	vpbroadcastd	28(%rdi), %ymm3
	vpmaddubsw	%ymm3, %ymm4, %ymm9
	vmovdqa	480(%rax), %ymm4
	vpaddw	%ymm10, %ymm9, %ymm10
	addq	$512, %rax
	addq	$64, %rdi
	addq	$64, %rsi
	addq	$64, %rcx
	addq	$64, %rdx
	vpmaddubsw	%ymm3, %ymm4, %ymm3
	vmovdqa	-64(%rax), %ymm4
	vpaddw	%ymm2, %ymm3, %ymm3
	vpbroadcastd	-36(%rsi), %ymm2
	vpmaddubsw	%ymm2, %ymm4, %ymm9
	vmovdqa	-32(%rax), %ymm4
	vpaddw	%ymm8, %ymm9, %ymm9
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vmovdqa	-64(%rax), %ymm4
	vpaddw	%ymm1, %ymm2, %ymm2
	vpbroadcastd	-36(%rcx), %ymm1
	vpmaddubsw	%ymm1, %ymm4, %ymm8
	vmovdqa	-32(%rax), %ymm4
	vpaddw	%ymm7, %ymm8, %ymm8
	vpmaddubsw	%ymm1, %ymm4, %ymm1
	vmovdqa	-64(%rax), %ymm4
	vpaddw	%ymm0, %ymm1, %ymm1
	vpbroadcastd	-36(%rdx), %ymm0
	vpmaddubsw	%ymm0, %ymm4, %ymm7
	vmovdqa	-32(%rax), %ymm4
	vpaddw	%ymm15, %ymm7, %ymm7
	vpmaddubsw	%ymm0, %ymm4, %ymm0
	vbroadcastss	-4(%rdi), %ymm4
	vpaddw	%ymm14, %ymm0, %ymm0
	vmovdqa	352(%rsp), %ymm14
	vpmaddwd	%ymm14, %ymm3, %ymm3
	vpmaddwd	%ymm14, %ymm2, %ymm2
	vpmaddwd	%ymm14, %ymm10, %ymm10
	vpaddd	%ymm6, %ymm3, %ymm3
	vpaddd	%ymm5, %ymm2, %ymm2
	vpmaddwd	%ymm14, %ymm9, %ymm9
	vaddps	.Lz_4_C15(%rip), %ymm3, %ymm3
	vpmaddwd	%ymm14, %ymm8, %ymm8
	vpaddd	%ymm13, %ymm10, %ymm10
	vpaddd	%ymm12, %ymm9, %ymm9
	vaddps	.Lz_4_C15(%rip), %ymm2, %ymm2
	vpaddd	%ymm11, %ymm8, %ymm8
	vpmaddwd	%ymm14, %ymm1, %ymm1
	vpmaddwd	%ymm14, %ymm7, %ymm7
	vfmadd213ps	288(%rsp), %ymm4, %ymm3
	vpaddd	64(%rsp), %ymm1, %ymm1
	vpmaddwd	%ymm14, %ymm0, %ymm0
	vaddps	.Lz_4_C15(%rip), %ymm10, %ymm10
	vaddps	.Lz_4_C15(%rip), %ymm9, %ymm9
	vaddps	.Lz_4_C15(%rip), %ymm8, %ymm8
	vpaddd	32(%rsp), %ymm7, %ymm7
	vfmadd213ps	320(%rsp), %ymm4, %ymm10
	vpaddd	(%rsp), %ymm0, %ymm0
	vmovaps	%ymm3, 288(%rsp)
	vbroadcastss	-4(%rsi), %ymm3
	vfmadd213ps	224(%rsp), %ymm3, %ymm2
	vfmadd213ps	256(%rsp), %ymm3, %ymm9
	vmovaps	%ymm10, 320(%rsp)
	vmovaps	%ymm2, 224(%rsp)
	vbroadcastss	-4(%rcx), %ymm2
	vfmadd213ps	192(%rsp), %ymm2, %ymm8
	vmovaps	%ymm9, 256(%rsp)
	vmovaps	%ymm8, 192(%rsp)
	vaddps	.Lz_4_C15(%rip), %ymm1, %ymm1
	vaddps	.Lz_4_C15(%rip), %ymm7, %ymm7
	vaddps	.Lz_4_C15(%rip), %ymm0, %ymm0
	vfmadd213ps	160(%rsp), %ymm2, %ymm1
	vmovaps	%ymm1, 160(%rsp)
	vbroadcastss	-4(%rdx), %ymm1
	vfmadd213ps	128(%rsp), %ymm1, %ymm7
	vfmadd213ps	96(%rsp), %ymm1, %ymm0
	vmovaps	%ymm7, 128(%rsp)
	vmovaps	%ymm0, 96(%rsp)
	cmpq	%rax, %r8
	jne	.Lz_4_285
	vmovaps	%ymm10, %ymm0
.Lz_4_284:
	vmovaps	(%r10), %ymm5
	vmovaps	32(%r10), %ymm6
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	64(%r10), %ymm5
	vmovaps	%ymm0, (%r10)
	vmovaps	288(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm6, %ymm0
	vmovaps	96(%r10), %ymm6
	vmovaps	%ymm0, 32(%r10)
	vmovaps	256(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	128(%r10), %ymm5
	vmovaps	%ymm0, 64(%r10)
	vmovaps	224(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm6, %ymm0
	vmovaps	160(%r10), %ymm6
	vmovaps	%ymm0, 96(%r10)
	vmovaps	192(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	192(%r10), %ymm5
	vmovaps	%ymm0, 128(%r10)
	vmovaps	160(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm6, %ymm0
	vmovaps	224(%r10), %ymm6
	vmovaps	%ymm0, 160(%r10)
	vmovaps	128(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	%ymm0, 192(%r10)
	vmovaps	96(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm6, %ymm0
	vmovaps	%ymm0, 224(%r10)
	vzeroupper
	leaq	-24(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%rbp
	ret
.Lz_4_286:
	vxorps	%xmm6, %xmm6, %xmm6
	vmovaps	%ymm6, 96(%rsp)
	vmovaps	%ymm6, 128(%rsp)
	vmovaps	%ymm6, 160(%rsp)
	vmovaps	%ymm6, %ymm0
	vmovaps	%ymm6, 192(%rsp)
	vmovaps	%ymm6, 224(%rsp)
	vmovaps	%ymm6, 256(%rsp)
	vmovaps	%ymm6, 288(%rsp)
	vmovaps	%ymm6, 320(%rsp)
	jmp	.Lz_4_284
	.p2align 5
.Lz_4_C15:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.p2align 6
	.globl g_1
g_1:
	endbr64
	pushq	%rbp
	movq	%rsi, %rax
	movq	%rdi, %r11
	movq	%rsp, %rbp
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	movl	%ecx, %ebx
	andq	$-32, %rsp
	subq	$320, %rsp
	movq	(%rsi), %rdi
	movq	16(%rbp), %r10
	movq	8(%rsi), %rsi
	movq	16(%rax), %rcx
	movq	24(%rax), %r13
	cmpl	%r8d, %ebx
	jge	.Lg_1_310
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm1, %xmm1, %xmm1
	leaq	(%r12,%rdx,4), %rax
	addq	%r12, %r8
	vmovaps	%ymm1, 64(%rsp)
	salq	$6, %rax
	salq	$9, %r8
	vmovaps	%ymm1, 96(%rsp)
	addq	%rax, %rdi
	addq	%rax, %rsi
	addq	%rax, %rcx
	addq	%r11, %r8
	vmovaps	%ymm1, 128(%rsp)
	leaq	0(%r13,%rax), %rdx
	movq	%r12, %rax
	vmovaps	%ymm1, 160(%rsp)
	salq	$9, %rax
	vmovaps	%ymm1, 192(%rsp)
	addq	%r11, %rax
	movl	$1, %r11d
	vmovaps	%ymm1, 224(%rsp)
	vmovd	%r11d, %xmm12
	vmovaps	%ymm1, 256(%rsp)
	vpbroadcastw	%xmm12, %ymm12
	vmovaps	%ymm1, 288(%rsp)
	.p2align 4,,10
	.p2align 3
.Lg_1_309:
	vpbroadcastd	(%rdi), %ymm2
	vmovdqa	(%rax), %ymm1
	vmovdqa	32(%rax), %ymm0
	vpbroadcastd	(%rdx), %ymm5
	vpbroadcastd	(%rsi), %ymm4
	vpbroadcastd	(%rcx), %ymm7
	vpmaddubsw	%ymm2, %ymm1, %ymm11
	vpmaddubsw	%ymm2, %ymm0, %ymm2
	vpbroadcastd	4(%rdi), %ymm6
	vpbroadcastd	4(%rcx), %ymm8
	vpmaddubsw	%ymm4, %ymm1, %ymm3
	vpmaddubsw	%ymm7, %ymm1, %ymm9
	vpmaddubsw	%ymm4, %ymm0, %ymm4
	vpmaddubsw	%ymm7, %ymm0, %ymm7
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpmaddubsw	%ymm5, %ymm0, %ymm0
	vpbroadcastd	32(%rdi), %ymm5
	vpmaddwd	%ymm12, %ymm2, %ymm2
	vpaddd	%ymm5, %ymm2, %ymm2
	vpmaddwd	%ymm12, %ymm11, %ymm11
	vpaddd	%ymm5, %ymm11, %ymm11
	vmovdqa	%ymm2, %ymm5
	vpbroadcastd	32(%rsi), %ymm2
	vpmaddwd	%ymm12, %ymm3, %ymm3
	vpmaddwd	%ymm12, %ymm4, %ymm4
	vpaddd	%ymm2, %ymm3, %ymm3
	vpaddd	%ymm2, %ymm4, %ymm4
	vpbroadcastd	32(%rcx), %ymm2
	vpmaddwd	%ymm12, %ymm9, %ymm9
	vpmaddwd	%ymm12, %ymm7, %ymm7
	vmovdqa	%ymm3, %ymm15
	vmovdqa	64(%rax), %ymm3
	vpaddd	%ymm2, %ymm9, %ymm9
	vpaddd	%ymm2, %ymm7, %ymm7
	vpbroadcastd	32(%rdx), %ymm2
	vpmaddwd	%ymm12, %ymm1, %ymm1
	vpmaddwd	%ymm12, %ymm0, %ymm0
	vpaddd	%ymm2, %ymm1, %ymm1
	vmovdqa	%ymm5, 32(%rsp)
	vpaddd	%ymm2, %ymm0, %ymm0
	vpbroadcastd	4(%rsi), %ymm5
	vmovdqa	96(%rax), %ymm2
	vpmaddubsw	%ymm6, %ymm3, %ymm14
	vpmaddubsw	%ymm8, %ymm3, %ymm10
	vpmaddubsw	%ymm5, %ymm3, %ymm13
	vpmaddubsw	%ymm6, %ymm2, %ymm6
	vpmaddubsw	%ymm5, %ymm2, %ymm5
	vpmaddubsw	%ymm8, %ymm2, %ymm8
	vpbroadcastd	4(%rdx), %ymm2
	vpmaddubsw	%ymm2, %ymm3, %ymm3
	vmovdqa	%ymm3, (%rsp)
	vmovdqa	96(%rax), %ymm3
	vpmaddubsw	%ymm2, %ymm3, %ymm2
	vmovdqa	(%rsp), %ymm3
	vpmaddwd	%ymm12, %ymm2, %ymm2
	vpmaddwd	%ymm12, %ymm3, %ymm3
	vpaddd	%ymm0, %ymm2, %ymm2
	vpaddd	%ymm1, %ymm3, %ymm3
	vmovdqa	160(%rax), %ymm0
	vpmaddwd	%ymm12, %ymm13, %ymm13
	vmovdqa	%ymm3, %ymm1
	vmovdqa	128(%rax), %ymm3
	vpaddd	%ymm15, %ymm13, %ymm13
	vmovdqa	%ymm2, %ymm15
	vpbroadcastd	8(%rdi), %ymm2
	vpmaddwd	%ymm12, %ymm6, %ymm6
	vpmaddwd	%ymm12, %ymm5, %ymm5
	vpaddd	32(%rsp), %ymm6, %ymm6
	vmovdqa	%ymm1, 32(%rsp)
	vpbroadcastd	8(%rsi), %ymm1
	vpaddd	%ymm4, %ymm5, %ymm5
	vpmaddwd	%ymm12, %ymm8, %ymm4
	vpmaddwd	%ymm12, %ymm14, %ymm14
	vpmaddwd	%ymm12, %ymm10, %ymm10
	vpaddd	%ymm11, %ymm14, %ymm14
	vpaddd	%ymm7, %ymm4, %ymm4
	vmovdqa	160(%rax), %ymm7
	vpaddd	%ymm9, %ymm10, %ymm11
	vpmaddubsw	%ymm2, %ymm3, %ymm10
	vpmaddubsw	%ymm1, %ymm3, %ymm9
	vpmaddubsw	%ymm2, %ymm0, %ymm2
	vpmaddubsw	%ymm1, %ymm0, %ymm1
	vpbroadcastd	8(%rcx), %ymm0
	vpmaddubsw	%ymm0, %ymm3, %ymm8
	vpmaddubsw	%ymm0, %ymm7, %ymm0
	vpbroadcastd	8(%rdx), %ymm7
	vpmaddubsw	%ymm7, %ymm3, %ymm3
	vmovdqa	%ymm3, (%rsp)
	vmovdqa	160(%rax), %ymm3
	vpmaddubsw	%ymm7, %ymm3, %ymm7
	vmovdqa	(%rsp), %ymm3
	vpmaddwd	%ymm12, %ymm3, %ymm3
	vpaddd	32(%rsp), %ymm3, %ymm3
	vpmaddwd	%ymm12, %ymm2, %ymm2
	vpmaddwd	%ymm12, %ymm1, %ymm1
	vpmaddwd	%ymm12, %ymm0, %ymm0
	vpaddd	%ymm6, %ymm2, %ymm2
	vmovdqa	192(%rax), %ymm6
	vpaddd	%ymm5, %ymm1, %ymm1
	vpaddd	%ymm4, %ymm0, %ymm0
	vpbroadcastd	12(%rdi), %ymm5
	vmovdqa	%ymm3, %ymm4
	vmovdqa	224(%rax), %ymm3
	vpmaddwd	%ymm12, %ymm7, %ymm7
	vpmaddwd	%ymm12, %ymm10, %ymm10
	vmovdqa	%ymm4, 32(%rsp)
	vpbroadcastd	12(%rsi), %ymm4
	vpaddd	%ymm15, %ymm7, %ymm7
	vpaddd	%ymm14, %ymm10, %ymm10
	vpmaddwd	%ymm12, %ymm9, %ymm9
	vpmaddubsw	%ymm5, %ymm6, %ymm14
	vmovdqa	%ymm7, %ymm15
	vmovdqa	224(%rax), %ymm7
	vpaddd	%ymm13, %ymm9, %ymm9
	vpmaddubsw	%ymm5, %ymm3, %ymm5
	vpmaddubsw	%ymm4, %ymm6, %ymm13
	vpmaddubsw	%ymm4, %ymm3, %ymm4
	vpbroadcastd	12(%rcx), %ymm3
	vpmaddwd	%ymm12, %ymm8, %ymm8
	vpaddd	%ymm11, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm6, %ymm11
	vpmaddubsw	%ymm3, %ymm7, %ymm3
	vpbroadcastd	12(%rdx), %ymm7
	vpmaddubsw	%ymm7, %ymm6, %ymm6
	vpmaddwd	%ymm12, %ymm5, %ymm5
	vmovdqa	%ymm6, (%rsp)
	vmovdqa	224(%rax), %ymm6
	vpmaddubsw	%ymm7, %ymm6, %ymm7
	vmovdqa	(%rsp), %ymm6
	vpmaddwd	%ymm12, %ymm4, %ymm4
	vpmaddwd	%ymm12, %ymm6, %ymm6
	vpaddd	32(%rsp), %ymm6, %ymm6
	vpmaddwd	%ymm12, %ymm3, %ymm3
	vpaddd	%ymm2, %ymm5, %ymm5
	vpaddd	%ymm1, %ymm4, %ymm4
	vpbroadcastd	16(%rdi), %ymm2
	vmovdqa	%ymm6, %ymm1
	vpaddd	%ymm0, %ymm3, %ymm3
	vmovdqa	256(%rax), %ymm6
	vmovdqa	288(%rax), %ymm0
	vmovdqa	%ymm1, 32(%rsp)
	vpmaddwd	%ymm12, %ymm7, %ymm7
	vpbroadcastd	16(%rsi), %ymm1
	vpaddd	%ymm15, %ymm7, %ymm7
	vpmaddwd	%ymm12, %ymm14, %ymm14
	vpmaddwd	%ymm12, %ymm13, %ymm13
	vmovdqa	%ymm7, %ymm15
	vmovdqa	288(%rax), %ymm7
	vpaddd	%ymm10, %ymm14, %ymm14
	vpaddd	%ymm9, %ymm13, %ymm13
	vpmaddubsw	%ymm2, %ymm6, %ymm10
	vpmaddubsw	%ymm1, %ymm6, %ymm9
	vpmaddubsw	%ymm2, %ymm0, %ymm2
	vpmaddubsw	%ymm1, %ymm0, %ymm1
	vpbroadcastd	16(%rcx), %ymm0
	vpmaddwd	%ymm12, %ymm11, %ymm11
	vpaddd	%ymm8, %ymm11, %ymm11
	vpmaddubsw	%ymm0, %ymm6, %ymm8
	vpmaddubsw	%ymm0, %ymm7, %ymm0
	vpbroadcastd	16(%rdx), %ymm7
	vpmaddubsw	%ymm7, %ymm6, %ymm6
	vmovdqa	%ymm6, (%rsp)
	vmovdqa	288(%rax), %ymm6
	vpmaddubsw	%ymm7, %ymm6, %ymm7
	vmovdqa	(%rsp), %ymm6
	vpmaddwd	%ymm12, %ymm6, %ymm6
	vpaddd	32(%rsp), %ymm6, %ymm6
	vpmaddwd	%ymm12, %ymm2, %ymm2
	vpmaddwd	%ymm12, %ymm1, %ymm1
	vpaddd	%ymm5, %ymm2, %ymm2
	vpaddd	%ymm4, %ymm1, %ymm1
	vmovdqa	%ymm6, %ymm5
	vmovdqa	352(%rax), %ymm4
	vmovdqa	320(%rax), %ymm6
	vpmaddwd	%ymm12, %ymm10, %ymm10
	vmovdqa	%ymm5, 32(%rsp)
	vpbroadcastd	20(%rdi), %ymm5
	vpaddd	%ymm14, %ymm10, %ymm10
	vpmaddwd	%ymm12, %ymm0, %ymm0
	vpmaddubsw	%ymm5, %ymm6, %ymm14
	vpaddd	%ymm3, %ymm0, %ymm0
	vpmaddubsw	%ymm5, %ymm4, %ymm5
	vmovdqa	352(%rax), %ymm3
	vpbroadcastd	20(%rsi), %ymm4
	vpmaddwd	%ymm12, %ymm7, %ymm7
	vpaddd	%ymm15, %ymm7, %ymm7
	vpmaddwd	%ymm12, %ymm9, %ymm9
	vmovdqa	%ymm7, %ymm15
	vpaddd	%ymm13, %ymm9, %ymm9
	vpmaddubsw	%ymm4, %ymm6, %ymm13
	vpmaddubsw	%ymm4, %ymm3, %ymm4
	vpbroadcastd	20(%rcx), %ymm3
	vmovdqa	352(%rax), %ymm7
	vpmaddwd	%ymm12, %ymm8, %ymm8
	vpaddd	%ymm11, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm6, %ymm11
	vpmaddubsw	%ymm3, %ymm7, %ymm3
	vpbroadcastd	20(%rdx), %ymm7
	vpmaddubsw	%ymm7, %ymm6, %ymm6
	vpmaddwd	%ymm12, %ymm5, %ymm5
	vmovdqa	%ymm6, (%rsp)
	vmovdqa	352(%rax), %ymm6
	vpmaddubsw	%ymm7, %ymm6, %ymm7
	vmovdqa	(%rsp), %ymm6
	vpmaddwd	%ymm12, %ymm4, %ymm4
	vpmaddwd	%ymm12, %ymm6, %ymm6
	vpaddd	32(%rsp), %ymm6, %ymm6
	vpmaddwd	%ymm12, %ymm3, %ymm3
	vpaddd	%ymm2, %ymm5, %ymm5
	vpaddd	%ymm1, %ymm4, %ymm4
	vpbroadcastd	24(%rdi), %ymm2
	vmovdqa	%ymm6, %ymm1
	vpaddd	%ymm0, %ymm3, %ymm3
	vmovdqa	384(%rax), %ymm6
	vmovdqa	416(%rax), %ymm0
	vmovdqa	%ymm1, 32(%rsp)
	vpmaddwd	%ymm12, %ymm7, %ymm7
	vpbroadcastd	24(%rsi), %ymm1
	vpaddd	%ymm15, %ymm7, %ymm7
	vpmaddwd	%ymm12, %ymm14, %ymm14
	vpmaddwd	%ymm12, %ymm13, %ymm13
	vmovdqa	%ymm7, %ymm15
	vmovdqa	416(%rax), %ymm7
	vpaddd	%ymm10, %ymm14, %ymm14
	vpaddd	%ymm9, %ymm13, %ymm13
	vpmaddubsw	%ymm2, %ymm6, %ymm10
	vpmaddubsw	%ymm1, %ymm6, %ymm9
	vpmaddubsw	%ymm2, %ymm0, %ymm2
	vpmaddubsw	%ymm1, %ymm0, %ymm1
	vpbroadcastd	24(%rcx), %ymm0
	vpmaddwd	%ymm12, %ymm11, %ymm11
	vpaddd	%ymm8, %ymm11, %ymm11
	vpmaddubsw	%ymm0, %ymm6, %ymm8
	vpmaddubsw	%ymm0, %ymm7, %ymm0
	vpbroadcastd	24(%rdx), %ymm7
	vpmaddubsw	%ymm7, %ymm6, %ymm6
	vmovdqa	%ymm6, (%rsp)
	vmovdqa	416(%rax), %ymm6
	vpmaddubsw	%ymm7, %ymm6, %ymm7
	vmovdqa	(%rsp), %ymm6
	vpmaddwd	%ymm12, %ymm6, %ymm6
	vpmaddwd	%ymm12, %ymm7, %ymm7
	vpaddd	32(%rsp), %ymm6, %ymm6
	vpaddd	%ymm15, %ymm7, %ymm7
	vpmaddwd	%ymm12, %ymm2, %ymm2
	vpmaddwd	%ymm12, %ymm1, %ymm1
	vmovdqa	%ymm7, %ymm15
	vpbroadcastd	28(%rdi), %ymm7
	vpmaddwd	%ymm12, %ymm0, %ymm0
	vpaddd	%ymm5, %ymm2, %ymm2
	vmovdqa	480(%rax), %ymm5
	vpaddd	%ymm4, %ymm1, %ymm1
	vpaddd	%ymm3, %ymm0, %ymm0
	vmovdqa	%ymm6, %ymm4
	vmovdqa	448(%rax), %ymm3
	vpbroadcastd	28(%rsi), %ymm6
	vpmaddwd	%ymm12, %ymm10, %ymm10
	vpmaddwd	%ymm12, %ymm9, %ymm9
	vpaddd	%ymm14, %ymm10, %ymm10
	vpmaddubsw	%ymm7, %ymm3, %ymm14
	vmovdqa	%ymm4, 32(%rsp)
	vpaddd	%ymm13, %ymm9, %ymm9
	vmovdqa	480(%rax), %ymm4
	vpmaddubsw	%ymm6, %ymm3, %ymm13
	vpmaddubsw	%ymm7, %ymm5, %ymm7
	vpmaddubsw	%ymm6, %ymm5, %ymm6
	vpbroadcastd	28(%rcx), %ymm5
	vpmaddwd	%ymm12, %ymm8, %ymm8
	vpaddd	%ymm11, %ymm8, %ymm8
	vpmaddubsw	%ymm5, %ymm3, %ymm11
	vpmaddubsw	%ymm5, %ymm4, %ymm5
	vpbroadcastd	28(%rdx), %ymm4
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpmaddwd	%ymm12, %ymm14, %ymm14
	vmovdqa	%ymm3, (%rsp)
	vmovdqa	480(%rax), %ymm3
	vpmaddubsw	%ymm4, %ymm3, %ymm4
	vpmaddwd	%ymm12, %ymm7, %ymm7
	vmovdqa	(%rsp), %ymm3
	vpmaddwd	%ymm12, %ymm13, %ymm13
	vpmaddwd	%ymm12, %ymm6, %ymm6
	vpmaddwd	%ymm12, %ymm11, %ymm11
	vpmaddwd	%ymm12, %ymm5, %ymm5
	vpmaddwd	%ymm12, %ymm4, %ymm4
	vpaddd	%ymm0, %ymm5, %ymm5
	vpaddd	%ymm10, %ymm14, %ymm14
	vbroadcastss	60(%rdi), %ymm0
	vaddps	.Lg_1_C15(%rip), %ymm14, %ymm14
	vpaddd	%ymm2, %ymm7, %ymm7
	vpaddd	%ymm9, %ymm13, %ymm13
	vpaddd	%ymm1, %ymm6, %ymm6
	vpaddd	%ymm8, %ymm11, %ymm11
	vpmaddwd	%ymm12, %ymm3, %ymm3
	vpaddd	32(%rsp), %ymm3, %ymm3
	vpaddd	%ymm15, %ymm4, %ymm4
	vfmadd213ps	288(%rsp), %ymm0, %ymm14
	vaddps	.Lg_1_C15(%rip), %ymm7, %ymm7
	vaddps	.Lg_1_C15(%rip), %ymm13, %ymm13
	addq	$64, %rdi
	addq	$512, %rax
	vfmadd213ps	256(%rsp), %ymm0, %ymm7
	vaddps	.Lg_1_C15(%rip), %ymm6, %ymm6
	addq	$64, %rsi
	addq	$64, %rcx
	vbroadcastss	-4(%rsi), %ymm0
	vaddps	.Lg_1_C15(%rip), %ymm11, %ymm11
	vmovaps	%ymm14, 288(%rsp)
	addq	$64, %rdx
	vaddps	.Lg_1_C15(%rip), %ymm5, %ymm5
	vaddps	.Lg_1_C15(%rip), %ymm3, %ymm3
	vfmadd213ps	224(%rsp), %ymm0, %ymm13
	vaddps	.Lg_1_C15(%rip), %ymm4, %ymm4
	vfmadd213ps	192(%rsp), %ymm0, %ymm6
	vbroadcastss	-4(%rcx), %ymm0
	vfmadd213ps	160(%rsp), %ymm0, %ymm11
	vfmadd213ps	128(%rsp), %ymm0, %ymm5
	vmovaps	%ymm7, 256(%rsp)
	vbroadcastss	-4(%rdx), %ymm0
	vfmadd213ps	96(%rsp), %ymm0, %ymm3
	vfmadd213ps	64(%rsp), %ymm0, %ymm4
	vmovaps	%ymm13, 224(%rsp)
	vmovaps	%ymm6, 192(%rsp)
	vmovaps	%ymm11, 160(%rsp)
	vmovaps	%ymm5, 128(%rsp)
	vmovaps	%ymm3, 96(%rsp)
	vmovaps	%ymm4, 64(%rsp)
	cmpq	%rax, %r8
	jne	.Lg_1_309
	vmovaps	%ymm14, %ymm0
.Lg_1_308:
	vmovaps	160(%r10), %ymm1
	vmovaps	(%r10), %ymm4
	vmovaps	192(%r10), %ymm5
	vfmadd132ps	(%r9), %ymm4, %ymm0
	vmovaps	32(%r10), %ymm4
	vmovaps	%ymm0, (%r10)
	vmovaps	256(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm4, %ymm0
	vmovaps	64(%r10), %ymm4
	vmovaps	%ymm0, 32(%r10)
	vmovaps	224(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm4, %ymm0
	vmovaps	96(%r10), %ymm4
	vmovaps	%ymm0, 64(%r10)
	vmovaps	192(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm4, %ymm0
	vmovaps	128(%r10), %ymm4
	vmovaps	%ymm0, 96(%r10)
	vmovaps	160(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm4, %ymm0
	vmovaps	224(%r10), %ymm4
	vmovaps	%ymm0, 128(%r10)
	vmovaps	128(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm1, %ymm0
	vmovaps	%ymm0, 160(%r10)
	vmovaps	96(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	%ymm0, 192(%r10)
	vmovaps	64(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm4, %ymm0
	vmovaps	%ymm0, 224(%r10)
	vzeroupper
	leaq	-24(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%rbp
	ret
.Lg_1_310:
	vxorps	%xmm1, %xmm1, %xmm1
	vmovaps	%ymm1, 64(%rsp)
	vmovaps	%ymm1, %ymm0
	vmovaps	%ymm1, 96(%rsp)
	vmovaps	%ymm1, 128(%rsp)
	vmovaps	%ymm1, 160(%rsp)
	vmovaps	%ymm1, 192(%rsp)
	vmovaps	%ymm1, 224(%rsp)
	vmovaps	%ymm1, 256(%rsp)
	vmovaps	%ymm1, 288(%rsp)
	jmp	.Lg_1_308
	.p2align 5
.Lg_1_C15:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.p2align 6
	.globl z_1
z_1:
	endbr64
	pushq	%rbp
	movq	%rsi, %rax
	movq	%rdi, %r11
	movq	%rsp, %rbp
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-32, %rsp
	movl	%ecx, %ebx
	subq	$320, %rsp
	movq	(%rsi), %rdi
	movq	16(%rbp), %r10
	movq	8(%rsi), %rsi
	movq	16(%rax), %rcx
	movq	24(%rax), %r13
	cmpl	%r8d, %ebx
	jge	.Lz_1_310
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm0, %xmm0, %xmm0
	leaq	(%r12,%rdx,4), %rax
	addq	%r12, %r8
	vmovaps	%ymm0, 32(%rsp)
	vmovaps	%ymm0, 64(%rsp)
	salq	$6, %rax
	salq	$9, %r8
	vmovaps	%ymm0, 96(%rsp)
	vmovaps	%ymm0, 128(%rsp)
	addq	%rax, %rdi
	addq	%rax, %rsi
	addq	%rax, %rcx
	leaq	0(%r13,%rax), %rdx
	movq	%r12, %rax
	addq	%r11, %r8
	vmovaps	%ymm0, 160(%rsp)
	vmovaps	%ymm0, 192(%rsp)
	salq	$9, %rax
	vmovaps	%ymm0, 224(%rsp)
	vmovaps	%ymm0, 256(%rsp)
	addq	%r11, %rax
	movl	$1, %r11d
	vmovd	%r11d, %xmm0
	vpbroadcastw	%xmm0, %ymm0
	vmovdqa	%ymm0, 288(%rsp)
	.p2align 4
	.p2align 3
.Lz_1_309:
	vpbroadcastd	(%rdi), %ymm3
	vmovdqa	32(%rax), %ymm4
	vmovdqa	(%rax), %ymm0
	vpbroadcastd	(%rsi), %ymm2
	vpbroadcastd	(%rcx), %ymm1
	vpbroadcastd	(%rdx), %ymm5
	vmovdqa	288(%rsp), %ymm7
	vmovdqa	64(%rax), %ymm11
	vpbroadcastd	4(%rsi), %ymm9
	vpmaddubsw	%ymm3, %ymm0, %ymm15
	vpmaddubsw	%ymm3, %ymm4, %ymm3
	vpmaddubsw	%ymm2, %ymm0, %ymm14
	vpmaddubsw	%ymm1, %ymm0, %ymm12
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vpmaddubsw	%ymm1, %ymm4, %ymm1
	vpmaddubsw	%ymm5, %ymm0, %ymm0
	vpmaddubsw	%ymm5, %ymm4, %ymm5
	vpbroadcastd	32(%rdi), %ymm4
	vpmaddwd	%ymm7, %ymm15, %ymm15
	vpmaddwd	%ymm7, %ymm3, %ymm3
	vpmaddubsw	%ymm9, %ymm11, %ymm8
	vpmaddwd	%ymm7, %ymm14, %ymm14
	vpmaddwd	%ymm7, %ymm2, %ymm2
	vpaddd	%ymm4, %ymm15, %ymm15
	vpaddd	%ymm4, %ymm3, %ymm3
	vpbroadcastd	32(%rsi), %ymm4
	vpmaddwd	%ymm7, %ymm12, %ymm12
	vpmaddwd	%ymm7, %ymm1, %ymm1
	vpmaddwd	%ymm7, %ymm0, %ymm0
	vpmaddwd	%ymm7, %ymm5, %ymm5
	vpbroadcastd	4(%rcx), %ymm7
	vpaddd	%ymm4, %ymm14, %ymm14
	vpaddd	%ymm4, %ymm2, %ymm2
	vpbroadcastd	32(%rcx), %ymm4
	vpmaddubsw	%ymm7, %ymm11, %ymm13
	vpaddd	%ymm4, %ymm12, %ymm12
	vpaddd	%ymm4, %ymm1, %ymm1
	vpbroadcastd	32(%rdx), %ymm4
	vpaddd	%ymm4, %ymm0, %ymm0
	vpaddd	%ymm4, %ymm5, %ymm5
	vpbroadcastd	4(%rdi), %ymm4
	vmovdqa	%ymm0, %ymm6
	vmovdqa	96(%rax), %ymm0
	vmovdqa	%ymm6, (%rsp)
	vmovdqa	96(%rax), %ymm6
	vpmaddubsw	%ymm4, %ymm11, %ymm10
	vpmaddubsw	%ymm4, %ymm6, %ymm4
	vpmaddubsw	%ymm9, %ymm6, %ymm9
	vpmaddubsw	%ymm7, %ymm6, %ymm7
	vpbroadcastd	4(%rdx), %ymm6
	vpmaddubsw	%ymm6, %ymm11, %ymm11
	vpmaddubsw	%ymm6, %ymm0, %ymm6
	vmovdqa	288(%rsp), %ymm0
	vpmaddwd	%ymm0, %ymm4, %ymm4
	vpmaddwd	%ymm0, %ymm13, %ymm13
	vpmaddwd	%ymm0, %ymm11, %ymm11
	vpaddd	%ymm3, %ymm4, %ymm4
	vpmaddwd	%ymm0, %ymm9, %ymm3
	vpmaddwd	%ymm0, %ymm10, %ymm10
	vpaddd	%ymm2, %ymm3, %ymm3
	vpmaddwd	%ymm0, %ymm7, %ymm2
	vpmaddwd	%ymm0, %ymm8, %ymm8
	vpaddd	(%rsp), %ymm11, %ymm7
	vpaddd	%ymm1, %ymm2, %ymm2
	vpmaddwd	%ymm0, %ymm6, %ymm1
	vmovdqa	128(%rax), %ymm11
	vpbroadcastd	8(%rdi), %ymm0
	vpaddd	%ymm5, %ymm1, %ymm1
	vmovdqa	160(%rax), %ymm5
	vpaddd	%ymm12, %ymm13, %ymm9
	vpaddd	%ymm15, %ymm10, %ymm10
	vpmaddubsw	%ymm0, %ymm11, %ymm12
	vpaddd	%ymm14, %ymm8, %ymm8
	vpbroadcastd	8(%rsi), %ymm14
	vpmaddubsw	%ymm0, %ymm5, %ymm0
	vmovdqa	%ymm0, %ymm6
	vmovdqa	160(%rax), %ymm0
	vmovdqa	%ymm6, (%rsp)
	vpbroadcastd	8(%rcx), %ymm6
	vpmaddubsw	%ymm14, %ymm11, %ymm15
	vpmaddubsw	%ymm14, %ymm5, %ymm14
	vpmaddubsw	%ymm6, %ymm11, %ymm13
	vpmaddubsw	%ymm6, %ymm5, %ymm6
	vpbroadcastd	8(%rdx), %ymm5
	vpmaddubsw	%ymm5, %ymm11, %ymm11
	vpmaddubsw	%ymm5, %ymm0, %ymm5
	vmovdqa	288(%rsp), %ymm0
	vpmaddwd	%ymm0, %ymm12, %ymm12
	vpaddd	%ymm10, %ymm12, %ymm12
	vmovdqa	%ymm0, %ymm10
	vpmaddwd	(%rsp), %ymm0, %ymm0
	vpmaddwd	%ymm10, %ymm15, %ymm15
	vpaddd	%ymm4, %ymm0, %ymm0
	vmovdqa	%ymm0, %ymm4
	vmovdqa	%ymm4, (%rsp)
	vmovdqa	%ymm10, %ymm4
	vpaddd	%ymm8, %ymm15, %ymm10
	vmovdqa	224(%rax), %ymm0
	vmovdqa	%ymm4, %ymm15
	vpmaddwd	%ymm4, %ymm14, %ymm4
	vpaddd	%ymm3, %ymm4, %ymm4
	vpmaddwd	%ymm15, %ymm6, %ymm3
	vpmaddwd	%ymm15, %ymm13, %ymm13
	vpbroadcastd	12(%rcx), %ymm6
	vpaddd	%ymm2, %ymm3, %ymm3
	vpmaddwd	%ymm15, %ymm11, %ymm11
	vpmaddwd	%ymm15, %ymm5, %ymm2
	vpaddd	%ymm9, %ymm13, %ymm8
	vmovdqa	224(%rax), %ymm5
	vmovdqa	192(%rax), %ymm13
	vpaddd	%ymm7, %ymm11, %ymm11
	vpbroadcastd	12(%rsi), %ymm7
	vpaddd	%ymm1, %ymm2, %ymm2
	vpbroadcastd	12(%rdi), %ymm1
	vpmaddubsw	%ymm6, %ymm13, %ymm14
	vpmaddubsw	%ymm6, %ymm5, %ymm6
	vpmaddubsw	%ymm7, %ymm13, %ymm15
	vpmaddubsw	%ymm7, %ymm5, %ymm7
	vpmaddubsw	%ymm1, %ymm13, %ymm9
	vpmaddubsw	%ymm1, %ymm5, %ymm1
	vpbroadcastd	12(%rdx), %ymm5
	vpmaddubsw	%ymm5, %ymm13, %ymm13
	vpmaddubsw	%ymm5, %ymm0, %ymm5
	vmovdqa	288(%rsp), %ymm0
	vpmaddwd	%ymm0, %ymm15, %ymm15
	vpmaddwd	%ymm0, %ymm9, %ymm9
	vpmaddwd	%ymm0, %ymm1, %ymm1
	vpaddd	(%rsp), %ymm1, %ymm1
	vpaddd	%ymm12, %ymm9, %ymm9
	vpaddd	%ymm10, %ymm15, %ymm12
	vmovdqa	%ymm0, %ymm10
	vpmaddwd	%ymm0, %ymm7, %ymm0
	vmovdqa	%ymm10, %ymm7
	vpmaddwd	%ymm10, %ymm14, %ymm14
	vpaddd	%ymm4, %ymm0, %ymm0
	vpmaddwd	%ymm7, %ymm13, %ymm13
	vpaddd	%ymm8, %ymm14, %ymm10
	vmovdqa	%ymm0, %ymm4
	vpaddd	%ymm11, %ymm13, %ymm8
	vmovdqa	256(%rax), %ymm13
	vmovdqa	288(%rax), %ymm0
	vmovdqa	%ymm4, (%rsp)
	vpmaddwd	%ymm7, %ymm6, %ymm4
	vpbroadcastd	16(%rcx), %ymm6
	vpaddd	%ymm3, %ymm4, %ymm4
	vpmaddwd	%ymm7, %ymm5, %ymm3
	vmovdqa	288(%rax), %ymm5
	vpbroadcastd	16(%rsi), %ymm7
	vpaddd	%ymm2, %ymm3, %ymm3
	vpbroadcastd	16(%rdi), %ymm2
	vpmaddubsw	%ymm6, %ymm13, %ymm14
	vpmaddubsw	%ymm6, %ymm5, %ymm6
	vpmaddubsw	%ymm2, %ymm13, %ymm11
	vpmaddubsw	%ymm7, %ymm13, %ymm15
	vpmaddubsw	%ymm2, %ymm5, %ymm2
	vpmaddubsw	%ymm7, %ymm5, %ymm7
	vpbroadcastd	16(%rdx), %ymm5
	vpmaddubsw	%ymm5, %ymm13, %ymm13
	vpmaddubsw	%ymm5, %ymm0, %ymm5
	vmovdqa	288(%rsp), %ymm0
	vpmaddwd	%ymm0, %ymm2, %ymm2
	vpmaddwd	%ymm0, %ymm15, %ymm15
	vpmaddwd	%ymm0, %ymm14, %ymm14
	vpmaddwd	%ymm0, %ymm11, %ymm11
	vpaddd	%ymm1, %ymm2, %ymm2
	vpmaddwd	%ymm0, %ymm7, %ymm1
	vmovdqa	%ymm0, %ymm7
	vpmaddwd	%ymm0, %ymm6, %ymm0
	vpaddd	(%rsp), %ymm1, %ymm1
	vpmaddwd	%ymm7, %ymm13, %ymm13
	vmovdqa	352(%rax), %ymm6
	vpaddd	%ymm4, %ymm0, %ymm0
	vmovdqa	%ymm0, %ymm4
	vpaddd	%ymm9, %ymm11, %ymm11
	vpaddd	%ymm12, %ymm15, %ymm9
	vmovdqa	352(%rax), %ymm0
	vmovdqa	%ymm4, (%rsp)
	vpmaddwd	%ymm7, %ymm5, %ymm4
	vpaddd	%ymm10, %ymm14, %ymm12
	vpaddd	%ymm3, %ymm4, %ymm4
	vpaddd	%ymm8, %ymm13, %ymm10
	vpbroadcastd	20(%rdi), %ymm3
	vmovdqa	320(%rax), %ymm13
	vpbroadcastd	20(%rsi), %ymm8
	vmovdqa	%ymm6, %ymm5
	vpmaddubsw	%ymm3, %ymm13, %ymm7
	vpmaddubsw	%ymm8, %ymm13, %ymm15
	vpmaddubsw	%ymm3, %ymm6, %ymm3
	vpmaddubsw	%ymm8, %ymm6, %ymm8
	vpbroadcastd	20(%rcx), %ymm6
	vpmaddubsw	%ymm6, %ymm13, %ymm14
	vpmaddubsw	%ymm6, %ymm5, %ymm6
	vpbroadcastd	20(%rdx), %ymm5
	vpmaddubsw	%ymm5, %ymm13, %ymm13
	vpmaddubsw	%ymm5, %ymm0, %ymm5
	vmovdqa	288(%rsp), %ymm0
	vpmaddwd	%ymm0, %ymm3, %ymm3
	vpmaddwd	%ymm0, %ymm15, %ymm15
	vpmaddwd	%ymm0, %ymm14, %ymm14
	vpaddd	%ymm2, %ymm3, %ymm3
	vpmaddwd	%ymm0, %ymm8, %ymm2
	vpmaddwd	%ymm0, %ymm13, %ymm13
	vpmaddwd	%ymm0, %ymm7, %ymm7
	vpaddd	%ymm1, %ymm2, %ymm2
	vpmaddwd	%ymm0, %ymm6, %ymm1
	vpaddd	(%rsp), %ymm1, %ymm1
	vpmaddwd	%ymm0, %ymm5, %ymm0
	vpaddd	%ymm10, %ymm13, %ymm8
	vmovdqa	384(%rax), %ymm10
	vpaddd	%ymm4, %ymm0, %ymm0
	vpaddd	%ymm11, %ymm7, %ymm7
	vmovdqa	%ymm0, %ymm6
	vpaddd	%ymm9, %ymm15, %ymm11
	vpbroadcastd	24(%rdi), %ymm15
	vpaddd	%ymm12, %ymm14, %ymm9
	vmovdqa	%ymm6, (%rsp)
	vmovdqa	416(%rax), %ymm4
	vpbroadcastd	24(%rsi), %ymm6
	vpbroadcastd	24(%rcx), %ymm5
	vmovdqa	416(%rax), %ymm0
	vpmaddubsw	%ymm15, %ymm10, %ymm12
	vpmaddubsw	%ymm6, %ymm10, %ymm13
	vpmaddubsw	%ymm15, %ymm4, %ymm15
	vpmaddubsw	%ymm6, %ymm4, %ymm6
	vpmaddubsw	%ymm5, %ymm10, %ymm14
	vpmaddubsw	%ymm5, %ymm4, %ymm5
	vpbroadcastd	24(%rdx), %ymm4
	vpmaddubsw	%ymm4, %ymm10, %ymm10
	vpmaddubsw	%ymm4, %ymm0, %ymm4
	vmovdqa	288(%rsp), %ymm0
	vpmaddwd	%ymm0, %ymm12, %ymm12
	vpmaddwd	%ymm0, %ymm10, %ymm10
	vpmaddwd	%ymm0, %ymm6, %ymm6
	vpaddd	%ymm7, %ymm12, %ymm12
	vpmaddwd	%ymm0, %ymm5, %ymm5
	vpmaddwd	%ymm0, %ymm15, %ymm7
	vpaddd	%ymm3, %ymm7, %ymm7
	vpaddd	%ymm8, %ymm10, %ymm15
	vpbroadcastd	28(%rdi), %ymm3
	vmovdqa	448(%rax), %ymm8
	vpmaddwd	%ymm0, %ymm13, %ymm13
	vpaddd	%ymm2, %ymm6, %ymm6
	vpmaddwd	%ymm0, %ymm14, %ymm14
	vpbroadcastd	28(%rsi), %ymm2
	vpaddd	%ymm1, %ymm5, %ymm5
	vpmaddwd	%ymm0, %ymm4, %ymm4
	vpbroadcastd	28(%rcx), %ymm1
	vmovdqa	480(%rax), %ymm0
	vpaddd	%ymm11, %ymm13, %ymm13
	vpaddd	(%rsp), %ymm4, %ymm4
	vpaddd	%ymm9, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm8, %ymm11
	vpmaddubsw	%ymm2, %ymm8, %ymm10
	vpmaddubsw	%ymm1, %ymm8, %ymm9
	vpmaddubsw	%ymm3, %ymm0, %ymm3
	vpmaddubsw	%ymm2, %ymm0, %ymm2
	vpmaddubsw	%ymm1, %ymm0, %ymm1
	vpbroadcastd	28(%rdx), %ymm0
	vmovdqa	%ymm1, (%rsp)
	vmovdqa	480(%rax), %ymm1
	vpmaddubsw	%ymm0, %ymm8, %ymm8
	vpmaddubsw	%ymm0, %ymm1, %ymm0
	vmovdqa	288(%rsp), %ymm1
	vpmaddwd	%ymm1, %ymm11, %ymm11
	vpmaddwd	%ymm1, %ymm3, %ymm3
	vpmaddwd	%ymm1, %ymm10, %ymm10
	vpaddd	%ymm12, %ymm11, %ymm11
	vpaddd	%ymm7, %ymm3, %ymm3
	vmovdqa	%ymm1, %ymm12
	vpmaddwd	%ymm1, %ymm2, %ymm2
	vaddps	.Lz_1_C15(%rip), %ymm3, %ymm3
	vpmaddwd	%ymm12, %ymm0, %ymm0
	vpaddd	%ymm13, %ymm10, %ymm10
	vpaddd	%ymm6, %ymm2, %ymm2
	vpaddd	%ymm4, %ymm0, %ymm0
	vbroadcastss	60(%rdi), %ymm4
	vpmaddwd	%ymm1, %ymm9, %ymm9
	vpmaddwd	(%rsp), %ymm1, %ymm1
	vfmadd213ps	224(%rsp), %ymm4, %ymm3
	vaddps	.Lz_1_C15(%rip), %ymm11, %ymm11
	vpmaddwd	%ymm12, %ymm8, %ymm8
	vpaddd	%ymm14, %ymm9, %ymm9
	vaddps	.Lz_1_C15(%rip), %ymm10, %ymm10
	vaddps	.Lz_1_C15(%rip), %ymm2, %ymm2
	vpaddd	%ymm15, %ymm8, %ymm8
	vfmadd213ps	256(%rsp), %ymm4, %ymm11
	vpaddd	%ymm5, %ymm1, %ymm1
	addq	$64, %rdi
	addq	$512, %rax
	addq	$64, %rsi
	addq	$64, %rcx
	vmovaps	%ymm3, 224(%rsp)
	vbroadcastss	-4(%rsi), %ymm3
	addq	$64, %rdx
	vfmadd213ps	192(%rsp), %ymm3, %ymm10
	vfmadd213ps	160(%rsp), %ymm3, %ymm2
	vmovaps	%ymm11, 256(%rsp)
	vmovaps	%ymm10, 192(%rsp)
	vmovaps	%ymm2, 160(%rsp)
	vbroadcastss	-4(%rcx), %ymm2
	vaddps	.Lz_1_C15(%rip), %ymm1, %ymm1
	vaddps	.Lz_1_C15(%rip), %ymm9, %ymm9
	vaddps	.Lz_1_C15(%rip), %ymm8, %ymm8
	vaddps	.Lz_1_C15(%rip), %ymm0, %ymm0
	vfmadd213ps	96(%rsp), %ymm2, %ymm1
	vfmadd213ps	128(%rsp), %ymm2, %ymm9
	vmovaps	%ymm1, 96(%rsp)
	vbroadcastss	-4(%rdx), %ymm1
	vfmadd213ps	64(%rsp), %ymm1, %ymm8
	vmovaps	%ymm9, 128(%rsp)
	vfmadd213ps	32(%rsp), %ymm1, %ymm0
	vmovaps	%ymm8, 64(%rsp)
	vmovaps	%ymm0, 32(%rsp)
	cmpq	%rax, %r8
	jne	.Lz_1_309
	vmovaps	%ymm11, %ymm0
.Lz_1_308:
	vmovaps	(%r10), %ymm1
	vfmadd132ps	(%r9), %ymm1, %ymm0
	vmovaps	32(%r10), %ymm1
	vmovaps	%ymm0, (%r10)
	vmovaps	224(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm1, %ymm0
	vmovaps	64(%r10), %ymm1
	vmovaps	%ymm0, 32(%r10)
	vmovaps	192(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm1, %ymm0
	vmovaps	96(%r10), %ymm1
	vmovaps	%ymm0, 64(%r10)
	vmovaps	160(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm1, %ymm0
	vmovaps	128(%r10), %ymm1
	vmovaps	%ymm0, 96(%r10)
	vmovaps	128(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm1, %ymm0
	vmovaps	160(%r10), %ymm1
	vmovaps	%ymm0, 128(%r10)
	vmovaps	96(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm1, %ymm0
	vmovaps	192(%r10), %ymm1
	vmovaps	%ymm0, 160(%r10)
	vmovaps	64(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm1, %ymm0
	vmovaps	224(%r10), %ymm1
	vmovaps	%ymm0, 192(%r10)
	vmovaps	32(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%r10)
	vzeroupper
	leaq	-24(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%rbp
	ret
.Lz_1_310:
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, 32(%rsp)
	vmovaps	%ymm0, 64(%rsp)
	vmovaps	%ymm0, 96(%rsp)
	vmovaps	%ymm0, 128(%rsp)
	vmovaps	%ymm0, 160(%rsp)
	vmovaps	%ymm0, 192(%rsp)
	vmovaps	%ymm0, 224(%rsp)
	vmovaps	%ymm0, 256(%rsp)
	jmp	.Lz_1_308
	.p2align 5
.Lz_1_C15:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
