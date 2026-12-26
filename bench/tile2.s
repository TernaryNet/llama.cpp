	.p2align 6
	.globl gcc_base
gcc_base:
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
	jge	.Lgcc_base_261
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm1, %xmm1, %xmm1
	vbroadcastss	.Lgcc_base_C16(%rip), %ymm12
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
.Lgcc_base_260:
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
	jne	.Lgcc_base_260
	vmovaps	%ymm6, %ymm0
.Lgcc_base_259:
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
.Lgcc_base_261:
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
	jmp	.Lgcc_base_259
	.p2align 5
.Lgcc_base_C16:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.p2align 6
	.globl gcc_each
gcc_each:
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
	jge	.Lgcc_each_261
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm3, %xmm3, %xmm3
	vbroadcastss	.Lgcc_each_C16(%rip), %ymm11
	leaq	(%r12,%rdx,4), %rax
	addq	%r12, %r8
	vmovaps	%ymm3, (%rsp)
	vmovaps	%ymm3, %ymm13
	salq	$6, %rax
	salq	$9, %r8
	vmovaps	%ymm3, %ymm14
	vmovaps	%ymm3, 32(%rsp)
	addq	%rax, %rdi
	addq	%rax, %rsi
	addq	%rax, %rcx
	addq	%r11, %r8
	leaq	0(%r13,%rax), %rdx
	movq	%r12, %rax
	vmovaps	%ymm3, 64(%rsp)
	salq	$9, %rax
	vmovaps	%ymm3, 96(%rsp)
	vmovaps	%ymm3, 128(%rsp)
	addq	%r11, %rax
	movl	$1, %r11d
	vmovaps	%ymm3, 160(%rsp)
	vmovd	%r11d, %xmm9
	vpbroadcastw	%xmm9, %ymm9
	.p2align 4,,10
	.p2align 3
.Lgcc_each_260:
	vmovdqa	(%rax), %ymm2
	vmovdqa	32(%rax), %ymm1
	vpbroadcastd	(%rdx), %ymm0
	vpbroadcastd	(%rdi), %ymm4
	vpbroadcastd	(%rsi), %ymm5
	vpbroadcastd	(%rcx), %ymm10
	vpbroadcastd	4(%rdi), %ymm6
	vpmaddubsw	%ymm4, %ymm2, %ymm3
	vpmaddubsw	%ymm4, %ymm1, %ymm4
	vpmaddubsw	%ymm5, %ymm2, %ymm12
	vpmaddubsw	%ymm10, %ymm2, %ymm15
	vpmaddubsw	%ymm5, %ymm1, %ymm5
	vpmaddubsw	%ymm10, %ymm1, %ymm10
	vpmaddubsw	%ymm0, %ymm2, %ymm2
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vmovdqa	64(%rax), %ymm0
	vpmaddubsw	%ymm6, %ymm0, %ymm8
	vpaddw	%ymm3, %ymm8, %ymm8
	vmovdqa	96(%rax), %ymm3
	vpmaddubsw	%ymm6, %ymm3, %ymm7
	vpaddw	%ymm4, %ymm7, %ymm7
	vpbroadcastd	4(%rsi), %ymm4
	vpmaddubsw	%ymm4, %ymm0, %ymm6
	vpaddw	%ymm12, %ymm6, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm12
	vpaddw	%ymm5, %ymm12, %ymm12
	vpbroadcastd	4(%rcx), %ymm5
	vpmaddubsw	%ymm5, %ymm0, %ymm4
	vpmaddubsw	%ymm5, %ymm3, %ymm5
	vpaddw	%ymm10, %ymm5, %ymm5
	vpbroadcastd	4(%rdx), %ymm10
	vpmaddubsw	%ymm10, %ymm0, %ymm0
	vpaddw	%ymm2, %ymm0, %ymm0
	vpmaddubsw	%ymm10, %ymm3, %ymm2
	vmovdqa	160(%rax), %ymm3
	vpaddw	%ymm15, %ymm4, %ymm4
	vpaddw	%ymm1, %ymm2, %ymm2
	vpbroadcastd	8(%rdi), %ymm15
	vmovdqa	128(%rax), %ymm1
	vpmaddubsw	%ymm15, %ymm1, %ymm10
	vpaddw	%ymm8, %ymm10, %ymm10
	vpmaddubsw	%ymm15, %ymm3, %ymm8
	vpbroadcastd	8(%rsi), %ymm15
	vpaddw	%ymm7, %ymm8, %ymm8
	vpmaddubsw	%ymm15, %ymm1, %ymm7
	vpaddw	%ymm6, %ymm7, %ymm7
	vpmaddubsw	%ymm15, %ymm3, %ymm6
	vpbroadcastd	8(%rcx), %ymm15
	vpaddw	%ymm12, %ymm6, %ymm6
	vpmaddubsw	%ymm15, %ymm1, %ymm12
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm15, %ymm3, %ymm4
	vpbroadcastd	12(%rdi), %ymm15
	vpaddw	%ymm5, %ymm4, %ymm4
	vpbroadcastd	8(%rdx), %ymm5
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpaddw	%ymm0, %ymm1, %ymm1
	vpmaddubsw	%ymm5, %ymm3, %ymm0
	vmovdqa	224(%rax), %ymm3
	vpaddw	%ymm2, %ymm0, %ymm0
	vmovdqa	192(%rax), %ymm2
	vpmaddubsw	%ymm15, %ymm2, %ymm5
	vpaddw	%ymm10, %ymm5, %ymm5
	vpmaddubsw	%ymm15, %ymm3, %ymm10
	vpbroadcastd	12(%rsi), %ymm15
	vpaddw	%ymm8, %ymm10, %ymm10
	vpmaddubsw	%ymm15, %ymm2, %ymm8
	vpaddw	%ymm7, %ymm8, %ymm8
	vpmaddubsw	%ymm15, %ymm3, %ymm7
	vpbroadcastd	12(%rcx), %ymm15
	vpaddw	%ymm6, %ymm7, %ymm7
	vpmaddubsw	%ymm15, %ymm2, %ymm6
	vpaddw	%ymm12, %ymm6, %ymm6
	vpmaddubsw	%ymm15, %ymm3, %ymm12
	vpbroadcastd	16(%rdi), %ymm15
	vpaddw	%ymm4, %ymm12, %ymm12
	vpbroadcastd	12(%rdx), %ymm4
	vpmaddubsw	%ymm4, %ymm2, %ymm2
	vpaddw	%ymm1, %ymm2, %ymm2
	vpmaddubsw	%ymm4, %ymm3, %ymm1
	vmovdqa	288(%rax), %ymm3
	vpaddw	%ymm0, %ymm1, %ymm1
	vmovdqa	256(%rax), %ymm0
	vpmaddubsw	%ymm15, %ymm0, %ymm4
	vpaddw	%ymm5, %ymm4, %ymm4
	vpmaddubsw	%ymm15, %ymm3, %ymm5
	vpbroadcastd	16(%rsi), %ymm15
	vpaddw	%ymm10, %ymm5, %ymm5
	vpmaddubsw	%ymm15, %ymm0, %ymm10
	vpaddw	%ymm8, %ymm10, %ymm10
	vpmaddubsw	%ymm15, %ymm3, %ymm8
	vpbroadcastd	16(%rcx), %ymm15
	vpaddw	%ymm7, %ymm8, %ymm8
	vpmaddubsw	%ymm15, %ymm0, %ymm7
	vpaddw	%ymm6, %ymm7, %ymm7
	vpmaddubsw	%ymm15, %ymm3, %ymm6
	vpaddw	%ymm12, %ymm6, %ymm6
	vpbroadcastd	16(%rdx), %ymm12
	vpmaddubsw	%ymm12, %ymm0, %ymm0
	vpaddw	%ymm2, %ymm0, %ymm0
	vpmaddubsw	%ymm12, %ymm3, %ymm2
	vpbroadcastd	20(%rdi), %ymm3
	vpaddw	%ymm1, %ymm2, %ymm2
	vmovdqa	320(%rax), %ymm1
	vpmaddubsw	%ymm3, %ymm1, %ymm12
	vpaddw	%ymm4, %ymm12, %ymm12
	vmovdqa	352(%rax), %ymm4
	vpbroadcastd	20(%rsi), %ymm15
	vpmaddubsw	%ymm3, %ymm4, %ymm3
	vpaddw	%ymm5, %ymm3, %ymm3
	vpmaddubsw	%ymm15, %ymm1, %ymm5
	vpaddw	%ymm10, %ymm5, %ymm5
	vpmaddubsw	%ymm15, %ymm4, %ymm10
	vpbroadcastd	20(%rcx), %ymm15
	vpaddw	%ymm8, %ymm10, %ymm10
	vpmaddubsw	%ymm15, %ymm1, %ymm8
	vpaddw	%ymm7, %ymm8, %ymm8
	vpmaddubsw	%ymm15, %ymm4, %ymm7
	vpaddw	%ymm6, %ymm7, %ymm7
	vpbroadcastd	20(%rdx), %ymm6
	vpmaddubsw	%ymm6, %ymm1, %ymm1
	vpaddw	%ymm0, %ymm1, %ymm1
	vpmaddubsw	%ymm6, %ymm4, %ymm0
	vmovdqa	384(%rax), %ymm6
	vmovdqa	416(%rax), %ymm4
	vpaddw	%ymm2, %ymm0, %ymm0
	vpbroadcastd	24(%rdi), %ymm2
	vpmaddubsw	%ymm2, %ymm6, %ymm15
	vpmaddubsw	%ymm2, %ymm4, %ymm2
	vpaddw	%ymm12, %ymm15, %ymm15
	vpbroadcastd	24(%rsi), %ymm12
	vpaddw	%ymm3, %ymm2, %ymm2
	vpmaddubsw	%ymm12, %ymm6, %ymm3
	vpaddw	%ymm5, %ymm3, %ymm3
	vpmaddubsw	%ymm12, %ymm4, %ymm5
	vpaddw	%ymm10, %ymm5, %ymm5
	vpbroadcastd	24(%rcx), %ymm10
	vpmaddubsw	%ymm10, %ymm6, %ymm12
	vpmaddubsw	%ymm10, %ymm4, %ymm10
	vpaddw	%ymm7, %ymm10, %ymm10
	vpbroadcastd	24(%rdx), %ymm7
	vpmaddubsw	%ymm7, %ymm6, %ymm6
	vpmaddubsw	%ymm7, %ymm4, %ymm7
	vpbroadcastd	28(%rdi), %ymm4
	vpaddw	%ymm8, %ymm12, %ymm12
	vpaddw	%ymm0, %ymm7, %ymm7
	vmovdqa	480(%rax), %ymm0
	vpaddw	%ymm1, %ymm6, %ymm8
	vmovdqa	448(%rax), %ymm1
	vpmaddubsw	%ymm4, %ymm1, %ymm6
	vpmaddubsw	%ymm4, %ymm0, %ymm4
	vpaddw	%ymm2, %ymm4, %ymm4
	vpbroadcastd	28(%rsi), %ymm2
	vpaddw	%ymm15, %ymm6, %ymm6
	vpmaddubsw	%ymm2, %ymm1, %ymm15
	vpaddw	%ymm3, %ymm15, %ymm15
	vpmaddubsw	%ymm2, %ymm0, %ymm3
	vpbroadcastd	28(%rcx), %ymm2
	vpaddw	%ymm5, %ymm3, %ymm3
	vpmaddubsw	%ymm2, %ymm1, %ymm5
	vpmaddubsw	%ymm2, %ymm0, %ymm2
	vpaddw	%ymm10, %ymm2, %ymm2
	vpbroadcastd	28(%rdx), %ymm10
	vpmaddubsw	%ymm10, %ymm0, %ymm0
	vpmaddubsw	%ymm10, %ymm1, %ymm1
	vpaddw	%ymm7, %ymm0, %ymm0
	vpbroadcastd	32(%rdi), %ymm7
	vpmaddwd	%ymm9, %ymm6, %ymm6
	vpmaddwd	%ymm9, %ymm4, %ymm4
	vpaddd	%ymm7, %ymm6, %ymm6
	vpaddd	%ymm7, %ymm4, %ymm4
	vpbroadcastd	32(%rsi), %ymm7
	vpmaddwd	%ymm9, %ymm15, %ymm15
	vpmaddwd	%ymm9, %ymm3, %ymm3
	vpaddd	%ymm7, %ymm15, %ymm15
	vpaddd	%ymm7, %ymm3, %ymm3
	vpbroadcastd	32(%rcx), %ymm7
	vpaddw	%ymm12, %ymm5, %ymm5
	vpmaddwd	%ymm9, %ymm2, %ymm2
	vpmaddwd	%ymm9, %ymm5, %ymm5
	vpaddd	%ymm7, %ymm2, %ymm2
	vpaddd	%ymm7, %ymm5, %ymm5
	vpbroadcastd	32(%rdx), %ymm7
	vpaddw	%ymm8, %ymm1, %ymm1
	vpmaddwd	%ymm9, %ymm0, %ymm0
	vpmaddwd	%ymm9, %ymm1, %ymm1
	vpaddd	%ymm7, %ymm0, %ymm0
	addq	$64, %rdi
	addq	$64, %rsi
	vaddps	%ymm4, %ymm11, %ymm4
	vpaddd	%ymm7, %ymm1, %ymm1
	addq	$64, %rcx
	addq	$64, %rdx
	vbroadcastss	-4(%rdi), %ymm7
	vaddps	%ymm6, %ymm11, %ymm6
	addq	$512, %rax
	vfmadd231ps	%ymm7, %ymm4, %ymm13
	vaddps	%ymm3, %ymm11, %ymm3
	vbroadcastss	-4(%rsi), %ymm4
	vfmadd213ps	128(%rsp), %ymm4, %ymm3
	vfmadd231ps	%ymm7, %ymm6, %ymm14
	vaddps	%ymm15, %ymm11, %ymm15
	vaddps	%ymm5, %ymm11, %ymm5
	vfmadd213ps	160(%rsp), %ymm4, %ymm15
	vmovaps	%ymm3, 128(%rsp)
	vaddps	%ymm2, %ymm11, %ymm2
	vbroadcastss	-4(%rcx), %ymm3
	vfmadd213ps	64(%rsp), %ymm3, %ymm2
	vfmadd213ps	96(%rsp), %ymm3, %ymm5
	vmovaps	%ymm15, 160(%rsp)
	vaddps	%ymm1, %ymm11, %ymm1
	vmovaps	%ymm2, 64(%rsp)
	vaddps	%ymm0, %ymm11, %ymm0
	vbroadcastss	-4(%rdx), %ymm2
	vmovaps	%ymm5, 96(%rsp)
	vfmadd213ps	32(%rsp), %ymm2, %ymm1
	vfmadd213ps	(%rsp), %ymm2, %ymm0
	vmovaps	%ymm1, 32(%rsp)
	vmovaps	%ymm0, (%rsp)
	cmpq	%rax, %r8
	jne	.Lgcc_each_260
	vmovaps	%ymm15, %ymm0
.Lgcc_each_259:
	vmovaps	(%r10), %ymm3
	vfmadd132ps	(%r9), %ymm3, %ymm14
	vmovaps	32(%r10), %ymm7
	vmovaps	64(%r10), %ymm3
	vmovaps	128(%r10), %ymm1
	vmovaps	160(%r10), %ymm6
	vmovaps	%ymm14, (%r10)
	vfmadd132ps	32(%r9), %ymm7, %ymm13
	vmovaps	96(%r10), %ymm7
	vmovaps	%ymm13, 32(%r10)
	vfmadd132ps	(%r9), %ymm3, %ymm0
	vmovaps	192(%r10), %ymm3
	vmovaps	%ymm0, 64(%r10)
	vmovaps	128(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm7, %ymm0
	vmovaps	224(%r10), %ymm7
	vmovaps	%ymm0, 96(%r10)
	vmovaps	96(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm1, %ymm0
	vmovaps	%ymm0, 128(%r10)
	vmovaps	64(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm6, %ymm0
	vmovaps	%ymm0, 160(%r10)
	vmovaps	32(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm3, %ymm0
	vmovaps	%ymm0, 192(%r10)
	vmovaps	(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm7, %ymm0
	vmovaps	%ymm0, 224(%r10)
	vzeroupper
	leaq	-24(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%rbp
	ret
.Lgcc_each_261:
	vxorps	%xmm1, %xmm1, %xmm1
	vmovaps	%ymm1, (%rsp)
	vmovaps	%ymm1, %ymm13
	vmovaps	%ymm1, %ymm14
	vmovaps	%ymm1, %ymm0
	vmovaps	%ymm1, 32(%rsp)
	vmovaps	%ymm1, 64(%rsp)
	vmovaps	%ymm1, 96(%rsp)
	vmovaps	%ymm1, 128(%rsp)
	vmovaps	%ymm1, 160(%rsp)
	jmp	.Lgcc_each_259
	.p2align 5
.Lgcc_each_C16:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.p2align 6
	.globl clang_base
clang_base:
.Lclang_base_func_begin63:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$320, %rsp
.Lclang_base_tmp6460:
	movq	16(%rbp), %rax
.Lclang_base_tmp6461:
	vxorps	%xmm1, %xmm1, %xmm1
.Lclang_base_tmp6462:
	vxorps	%xmm15, %xmm15, %xmm15
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm6, %xmm6, %xmm6
	vxorps	%xmm7, %xmm7, %xmm7
	vxorps	%xmm13, %xmm13, %xmm13
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
.Lclang_base_tmp6463:
	subl	%ecx, %r8d
.Lclang_base_tmp6464:
	jle	.Lclang_base_BB63_3
.Lclang_base_tmp6465:
	shlq	$8, %rdx
.Lclang_base_tmp6466:
	movslq	%ecx, %rcx
.Lclang_base_tmp6467:
	movq	%rcx, %r10
	shlq	$9, %r10
	addq	%r10, %rdi
.Lclang_base_tmp6468:
	addq	$480, %rdi
	shlq	$6, %rcx
	addq	%rdx, %rcx
	movq	(%rsi), %rdx
	addq	%rcx, %rdx
	movq	8(%rsi), %r10
	addq	%rcx, %r10
	movq	16(%rsi), %r11
	addq	%rcx, %r11
	addq	24(%rsi), %rcx
	xorl	%esi, %esi
.Lclang_base_tmp6469:
.Lclang_base_tmp6470:
	.p2align	4
.Lclang_base_BB63_2:
	vmovaps	%ymm7, 64(%rsp)
.Lclang_base_tmp6471:
	vmovaps	%ymm9, 96(%rsp)
.Lclang_base_tmp6472:
	vmovaps	%ymm8, 128(%rsp)
.Lclang_base_tmp6473:
	vmovaps	%ymm13, 160(%rsp)
.Lclang_base_tmp6474:
	vmovaps	%ymm4, 192(%rsp)
.Lclang_base_tmp6475:
	vmovaps	%ymm15, 224(%rsp)
.Lclang_base_tmp6476:
	vmovaps	%ymm1, 256(%rsp)
.Lclang_base_tmp6477:
	vpbroadcastd	(%rdx,%rsi), %ymm0
.Lclang_base_tmp6478:
	vmovdqa	-480(%rdi,%rsi,8), %ymm1
.Lclang_base_tmp6479:
	vmovdqa	-448(%rdi,%rsi,8), %ymm2
.Lclang_base_tmp6480:
	vmovdqa	-416(%rdi,%rsi,8), %ymm10
	vmovdqa	-384(%rdi,%rsi,8), %ymm11
.Lclang_base_tmp6481:
	vpmaddubsw	%ymm0, %ymm2, %ymm8
.Lclang_base_tmp6482:
	vpmaddubsw	%ymm0, %ymm1, %ymm0
.Lclang_base_tmp6483:
.Lclang_base_tmp6484:
.Lclang_base_tmp6485:
	vpbroadcastd	(%r10,%rsi), %ymm3
.Lclang_base_tmp6486:
	vpmaddubsw	%ymm3, %ymm2, %ymm9
.Lclang_base_tmp6487:
	vpmaddubsw	%ymm3, %ymm1, %ymm13
.Lclang_base_tmp6488:
.Lclang_base_tmp6489:
.Lclang_base_tmp6490:
	vpbroadcastd	(%r11,%rsi), %ymm3
.Lclang_base_tmp6491:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6492:
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6493:
.Lclang_base_tmp6494:
.Lclang_base_tmp6495:
	vpbroadcastd	(%rcx,%rsi), %ymm12
.Lclang_base_tmp6496:
	vpmaddubsw	%ymm12, %ymm2, %ymm2
.Lclang_base_tmp6497:
	vpmaddubsw	%ymm12, %ymm1, %ymm1
.Lclang_base_tmp6498:
.Lclang_base_tmp6499:
.Lclang_base_tmp6500:
	vpbroadcastd	4(%rdx,%rsi), %ymm12
.Lclang_base_tmp6501:
	vpmaddubsw	%ymm12, %ymm11, %ymm14
.Lclang_base_tmp6502:
	vpaddw	%ymm8, %ymm14, %ymm8
	vpmaddubsw	%ymm12, %ymm10, %ymm12
.Lclang_base_tmp6503:
	vpaddw	%ymm0, %ymm12, %ymm0
.Lclang_base_tmp6504:
.Lclang_base_tmp6505:
.Lclang_base_tmp6506:
	vpbroadcastd	4(%r10,%rsi), %ymm14
.Lclang_base_tmp6507:
	vpmaddubsw	%ymm14, %ymm11, %ymm12
.Lclang_base_tmp6508:
	vpaddw	%ymm9, %ymm12, %ymm12
.Lclang_base_tmp6509:
	vpmaddubsw	%ymm14, %ymm10, %ymm9
.Lclang_base_tmp6510:
	vpaddw	%ymm13, %ymm9, %ymm9
.Lclang_base_tmp6511:
.Lclang_base_tmp6512:
.Lclang_base_tmp6513:
	vpbroadcastd	4(%r11,%rsi), %ymm13
.Lclang_base_tmp6514:
	vpmaddubsw	%ymm13, %ymm11, %ymm14
.Lclang_base_tmp6515:
	vpaddw	%ymm4, %ymm14, %ymm14
.Lclang_base_tmp6516:
	vpmaddubsw	%ymm13, %ymm10, %ymm4
.Lclang_base_tmp6517:
	vpaddw	%ymm3, %ymm4, %ymm13
.Lclang_base_tmp6518:
.Lclang_base_tmp6519:
.Lclang_base_tmp6520:
	vpbroadcastd	4(%rcx,%rsi), %ymm3
.Lclang_base_tmp6521:
	vpmaddubsw	%ymm3, %ymm11, %ymm4
.Lclang_base_tmp6522:
	vpaddw	%ymm2, %ymm4, %ymm11
	vpmaddubsw	%ymm3, %ymm10, %ymm2
.Lclang_base_tmp6523:
	vpaddw	%ymm1, %ymm2, %ymm10
.Lclang_base_tmp6524:
.Lclang_base_tmp6525:
.Lclang_base_tmp6526:
	vmovdqa	-352(%rdi,%rsi,8), %ymm1
	vmovdqa	-320(%rdi,%rsi,8), %ymm2
.Lclang_base_tmp6527:
	vpbroadcastd	8(%rdx,%rsi), %ymm3
.Lclang_base_tmp6528:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6529:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6530:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lclang_base_tmp6531:
.Lclang_base_tmp6532:
.Lclang_base_tmp6533:
	vpbroadcastd	8(%r10,%rsi), %ymm3
.Lclang_base_tmp6534:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6535:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6536:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lclang_base_tmp6537:
.Lclang_base_tmp6538:
.Lclang_base_tmp6539:
	vpbroadcastd	8(%r11,%rsi), %ymm3
.Lclang_base_tmp6540:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6541:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6542:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lclang_base_tmp6543:
.Lclang_base_tmp6544:
.Lclang_base_tmp6545:
	vpbroadcastd	8(%rcx,%rsi), %ymm3
.Lclang_base_tmp6546:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lclang_base_tmp6547:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lclang_base_tmp6548:
	vpaddw	%ymm1, %ymm10, %ymm10
.Lclang_base_tmp6549:
.Lclang_base_tmp6550:
.Lclang_base_tmp6551:
	vmovdqa	-288(%rdi,%rsi,8), %ymm1
.Lclang_base_tmp6552:
	vmovdqa	-256(%rdi,%rsi,8), %ymm2
.Lclang_base_tmp6553:
	vpbroadcastd	12(%rdx,%rsi), %ymm3
.Lclang_base_tmp6554:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6555:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6556:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lclang_base_tmp6557:
.Lclang_base_tmp6558:
.Lclang_base_tmp6559:
	vpbroadcastd	12(%r10,%rsi), %ymm3
.Lclang_base_tmp6560:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6561:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6562:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lclang_base_tmp6563:
.Lclang_base_tmp6564:
.Lclang_base_tmp6565:
	vpbroadcastd	12(%r11,%rsi), %ymm3
.Lclang_base_tmp6566:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6567:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6568:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lclang_base_tmp6569:
.Lclang_base_tmp6570:
.Lclang_base_tmp6571:
	vpbroadcastd	12(%rcx,%rsi), %ymm3
.Lclang_base_tmp6572:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lclang_base_tmp6573:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lclang_base_tmp6574:
	vpaddw	%ymm1, %ymm10, %ymm10
.Lclang_base_tmp6575:
.Lclang_base_tmp6576:
.Lclang_base_tmp6577:
	vmovdqa	-224(%rdi,%rsi,8), %ymm1
.Lclang_base_tmp6578:
	vmovdqa	-192(%rdi,%rsi,8), %ymm2
.Lclang_base_tmp6579:
	vpbroadcastd	16(%rdx,%rsi), %ymm3
.Lclang_base_tmp6580:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6581:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6582:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lclang_base_tmp6583:
.Lclang_base_tmp6584:
.Lclang_base_tmp6585:
	vpbroadcastd	16(%r10,%rsi), %ymm3
.Lclang_base_tmp6586:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6587:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6588:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lclang_base_tmp6589:
.Lclang_base_tmp6590:
.Lclang_base_tmp6591:
	vpbroadcastd	16(%r11,%rsi), %ymm3
.Lclang_base_tmp6592:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6593:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6594:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lclang_base_tmp6595:
.Lclang_base_tmp6596:
.Lclang_base_tmp6597:
	vpbroadcastd	16(%rcx,%rsi), %ymm3
.Lclang_base_tmp6598:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lclang_base_tmp6599:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lclang_base_tmp6600:
	vpaddw	%ymm1, %ymm10, %ymm10
.Lclang_base_tmp6601:
.Lclang_base_tmp6602:
.Lclang_base_tmp6603:
	vmovdqa	-160(%rdi,%rsi,8), %ymm1
.Lclang_base_tmp6604:
	vmovdqa	-128(%rdi,%rsi,8), %ymm2
.Lclang_base_tmp6605:
	vpbroadcastd	20(%rdx,%rsi), %ymm3
.Lclang_base_tmp6606:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6607:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6608:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lclang_base_tmp6609:
.Lclang_base_tmp6610:
.Lclang_base_tmp6611:
	vpbroadcastd	20(%r10,%rsi), %ymm3
.Lclang_base_tmp6612:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6613:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6614:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lclang_base_tmp6615:
.Lclang_base_tmp6616:
.Lclang_base_tmp6617:
	vpbroadcastd	20(%r11,%rsi), %ymm3
.Lclang_base_tmp6618:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lclang_base_tmp6619:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lclang_base_tmp6620:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lclang_base_tmp6621:
.Lclang_base_tmp6622:
.Lclang_base_tmp6623:
	vpbroadcastd	20(%rcx,%rsi), %ymm3
.Lclang_base_tmp6624:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lclang_base_tmp6625:
	vpaddw	%ymm2, %ymm11, %ymm15
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lclang_base_tmp6626:
	vpaddw	%ymm1, %ymm10, %ymm11
.Lclang_base_tmp6627:
.Lclang_base_tmp6628:
.Lclang_base_tmp6629:
	vmovdqa	-96(%rdi,%rsi,8), %ymm4
	vmovaps	%ymm6, %ymm7
	vmovdqa	-64(%rdi,%rsi,8), %ymm5
.Lclang_base_tmp6630:
	vpbroadcastd	24(%rdx,%rsi), %ymm1
.Lclang_base_tmp6631:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Lclang_base_tmp6632:
	vpaddw	%ymm2, %ymm8, %ymm8
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lclang_base_tmp6633:
	vpaddw	%ymm0, %ymm1, %ymm1
.Lclang_base_tmp6634:
.Lclang_base_tmp6635:
.Lclang_base_tmp6636:
	vpbroadcastd	24(%r10,%rsi), %ymm0
.Lclang_base_tmp6637:
	vpmaddubsw	%ymm0, %ymm5, %ymm2
.Lclang_base_tmp6638:
	vpaddw	%ymm2, %ymm12, %ymm3
	vpmaddubsw	%ymm0, %ymm4, %ymm0
.Lclang_base_tmp6639:
	vpaddw	%ymm0, %ymm9, %ymm2
.Lclang_base_tmp6640:
.Lclang_base_tmp6641:
.Lclang_base_tmp6642:
	vpbroadcastd	24(%r11,%rsi), %ymm0
.Lclang_base_tmp6643:
	vpmaddubsw	%ymm0, %ymm5, %ymm9
.Lclang_base_tmp6644:
	vpaddw	%ymm14, %ymm9, %ymm14
	vpmaddubsw	%ymm0, %ymm4, %ymm0
.Lclang_base_tmp6645:
	vpaddw	%ymm0, %ymm13, %ymm10
.Lclang_base_tmp6646:
.Lclang_base_tmp6647:
.Lclang_base_tmp6648:
	vpbroadcastd	24(%rcx,%rsi), %ymm9
.Lclang_base_tmp6649:
	vpmaddubsw	%ymm9, %ymm5, %ymm0
.Lclang_base_tmp6650:
	vpaddw	%ymm0, %ymm15, %ymm0
.Lclang_base_tmp6651:
	vpmaddubsw	%ymm9, %ymm4, %ymm4
.Lclang_base_tmp6652:
	vpaddw	%ymm4, %ymm11, %ymm12
.Lclang_base_tmp6653:
	vmovdqa	-32(%rdi,%rsi,8), %ymm4
.Lclang_base_tmp6654:
	vmovdqa	(%rdi,%rsi,8), %ymm5
.Lclang_base_tmp6655:
	vpbroadcastd	28(%rdx,%rsi), %ymm9
.Lclang_base_tmp6656:
	vpmaddubsw	%ymm9, %ymm5, %ymm11
.Lclang_base_tmp6657:
	vpaddw	%ymm8, %ymm11, %ymm8
	vpmaddubsw	%ymm9, %ymm4, %ymm9
.Lclang_base_tmp6658:
	vpaddw	%ymm1, %ymm9, %ymm9
.Lclang_base_tmp6659:
	vpbroadcastd	28(%r10,%rsi), %ymm1
.Lclang_base_tmp6660:
	vpmaddubsw	%ymm1, %ymm5, %ymm11
.Lclang_base_tmp6661:
	vpaddw	%ymm3, %ymm11, %ymm11
.Lclang_base_tmp6662:
	vmovaps	224(%rsp), %ymm15
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lclang_base_tmp6663:
	vpaddw	%ymm2, %ymm1, %ymm6
.Lclang_base_tmp6664:
	vpbroadcastd	28(%r11,%rsi), %ymm1
.Lclang_base_tmp6665:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Lclang_base_tmp6666:
	vpaddw	%ymm2, %ymm14, %ymm3
.Lclang_base_tmp6667:
.Lclang_base_tmp6668:
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lclang_base_tmp6669:
	vpaddw	%ymm1, %ymm10, %ymm14
.Lclang_base_tmp6670:
	vpbroadcastd	28(%rcx,%rsi), %ymm1
.Lclang_base_tmp6671:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Lclang_base_tmp6672:
	vmovaps	%ymm7, %ymm10
	vmovaps	64(%rsp), %ymm7
.Lclang_base_tmp6673:
	vmovaps	160(%rsp), %ymm13
	vpaddw	%ymm0, %ymm2, %ymm2
.Lclang_base_tmp6674:
	vpmaddubsw	%ymm1, %ymm4, %ymm0
.Lclang_base_tmp6675:
	vmovaps	192(%rsp), %ymm4
	vpaddw	%ymm0, %ymm12, %ymm12
.Lclang_base_tmp6676:
	vpbroadcastd	32(%rdx,%rsi), %ymm0
.Lclang_base_tmp6677:
.Lclang_base_tmp6678:
.Lclang_base_tmp6679:
.Lclang_base_tmp6680:
	vmovaps	%ymm11, (%rsp)
.Lclang_base_tmp6681:
	vmovaps	%ymm3, 32(%rsp)
.Lclang_base_tmp6682:
	vmovdqa	%ymm2, %ymm11
	vpbroadcastw	.Lclang_base_CPI63_2(%rip), %ymm3
.Lclang_base_tmp6683:
	vpmaddwd	%ymm3, %ymm9, %ymm1
.Lclang_base_tmp6684:
	vmovaps	96(%rsp), %ymm9
	vpaddd	%ymm0, %ymm1, %ymm1
.Lclang_base_tmp6685:
	vpmaddwd	%ymm3, %ymm8, %ymm2
	vmovaps	128(%rsp), %ymm8
	vpaddd	%ymm0, %ymm2, %ymm0
.Lclang_base_tmp6686:
.Lclang_base_tmp6687:
	vbroadcastss	60(%rdx,%rsi), %ymm2
.Lclang_base_tmp6688:
	vbroadcastss	.Lclang_base_CPI63_1(%rip), %ymm5
.Lclang_base_tmp6689:
	vaddps	%ymm5, %ymm1, %ymm1
.Lclang_base_tmp6690:
	vfmadd231ps	%ymm1, %ymm2, %ymm9
.Lclang_base_tmp6691:
.Lclang_base_tmp6692:
	vaddps	%ymm5, %ymm0, %ymm0
.Lclang_base_tmp6693:
	vfmadd231ps	%ymm0, %ymm2, %ymm8
.Lclang_base_tmp6694:
	vpbroadcastd	32(%r10,%rsi), %ymm0
.Lclang_base_tmp6695:
	vpmaddwd	%ymm3, %ymm6, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lclang_base_tmp6696:
	vpmaddwd	(%rsp), %ymm3, %ymm2
.Lclang_base_tmp6697:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lclang_base_tmp6698:
	vbroadcastss	60(%r10,%rsi), %ymm2
.Lclang_base_tmp6699:
.Lclang_base_tmp6700:
	vaddps	%ymm5, %ymm1, %ymm1
.Lclang_base_tmp6701:
	vfmadd231ps	%ymm1, %ymm2, %ymm13
.Lclang_base_tmp6702:
.Lclang_base_tmp6703:
	vaddps	%ymm5, %ymm0, %ymm0
.Lclang_base_tmp6704:
	vfmadd231ps	%ymm0, %ymm2, %ymm7
.Lclang_base_tmp6705:
	vpbroadcastd	32(%r11,%rsi), %ymm0
.Lclang_base_tmp6706:
	vpmaddwd	%ymm3, %ymm14, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lclang_base_tmp6707:
	vpmaddwd	32(%rsp), %ymm3, %ymm2
.Lclang_base_tmp6708:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lclang_base_tmp6709:
.Lclang_base_tmp6710:
	vbroadcastss	60(%r11,%rsi), %ymm2
.Lclang_base_tmp6711:
	vaddps	%ymm5, %ymm1, %ymm1
.Lclang_base_tmp6712:
	vfmadd231ps	%ymm1, %ymm2, %ymm10
.Lclang_base_tmp6713:
	vmovaps	%ymm10, %ymm6
.Lclang_base_tmp6714:
.Lclang_base_tmp6715:
	vaddps	%ymm5, %ymm0, %ymm0
.Lclang_base_tmp6716:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Lclang_base_tmp6717:
	vpbroadcastd	32(%rcx,%rsi), %ymm0
.Lclang_base_tmp6718:
	vpmaddwd	%ymm3, %ymm12, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lclang_base_tmp6719:
	vpmaddwd	%ymm3, %ymm11, %ymm2
.Lclang_base_tmp6720:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lclang_base_tmp6721:
	vbroadcastss	60(%rcx,%rsi), %ymm2
.Lclang_base_tmp6722:
.Lclang_base_tmp6723:
	vaddps	%ymm5, %ymm1, %ymm1
.Lclang_base_tmp6724:
	vfmadd231ps	%ymm1, %ymm2, %ymm15
.Lclang_base_tmp6725:
	vmovaps	256(%rsp), %ymm1
.Lclang_base_tmp6726:
.Lclang_base_tmp6727:
	vaddps	%ymm5, %ymm0, %ymm0
.Lclang_base_tmp6728:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Lclang_base_tmp6729:
	addq	$64, %rsi
	addl	$-1, %r8d
.Lclang_base_tmp6730:
	jne	.Lclang_base_BB63_2
.Lclang_base_tmp6731:
.Lclang_base_BB63_3:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, (%rax)
.Lclang_base_tmp6732:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	32(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Lclang_base_tmp6733:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	64(%rax), %ymm13, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Lclang_base_tmp6734:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	96(%rax), %ymm7, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Lclang_base_tmp6735:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	128(%rax), %ymm6, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Lclang_base_tmp6736:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Lclang_base_tmp6737:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	192(%rax), %ymm15, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Lclang_base_tmp6738:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Lclang_base_tmp6739:
	movq	%rbp, %rsp
	popq	%rbp
	vzeroupper
.Lclang_base_tmp6740:
	retq
.Lclang_base_tmp6741:
.Lclang_base_func_end63:
	.p2align 5
.Lclang_base_CPI63_1:
	.long	0xcb400000
	.p2align 5
.Lclang_base_CPI63_2:
	.short	1
	.p2align 6
	.globl hand_A
hand_A:
	movq %rsp,%rax
	pushq %rbx
	pushq %rbp
	movq 8(%rax),%rbp
	movl %ecx,%ebx
	subl %ecx,%r8d
	subq $320,%rsp
	andq $-64,%rsp
	movq %rax,288(%rsp)
	shlq $8,%rdx
	movslq %ebx,%rbx
	movq %rbx,%rcx
	shlq $6,%rcx
	addq %rcx,%rdx
	shlq $9,%rbx
	addq %rbx,%rdi
	movq 0(%rsi),%r10
	addq %rdx,%r10
	movq 8(%rsi),%r11
	addq %rdx,%r11
	movq 16(%rsi),%rax
	addq %rdx,%rax
	movq 24(%rsi),%rcx
	addq %rdx,%rcx
	vxorps %xmm0,%xmm0,%xmm0
	vmovaps %ymm0,0(%rsp)
	vmovaps %ymm0,32(%rsp)
	vmovaps %ymm0,64(%rsp)
	vmovaps %ymm0,96(%rsp)
	vmovaps %ymm0,128(%rsp)
	vmovaps %ymm0,160(%rsp)
	vmovaps %ymm0,192(%rsp)
	vmovaps %ymm0,224(%rsp)
	.p2align 6
.Lhand_A_1:
	vmovdqa 0(%rdi),%ymm0
	vmovdqa 32(%rdi),%ymm1
	vpbroadcastd 0(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm5
	vpmaddubsw %ymm2,%ymm1,%ymm6
	vpbroadcastd 0(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm7
	vpmaddubsw %ymm2,%ymm1,%ymm8
	vpbroadcastd 0(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm9
	vpmaddubsw %ymm2,%ymm1,%ymm10
	vpbroadcastd 0(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm11
	vpmaddubsw %ymm2,%ymm1,%ymm12
	vmovdqa 64(%rdi),%ymm0
	vmovdqa 96(%rdi),%ymm1
	vpbroadcastd 4(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm5,%ymm5
	vpbroadcastd 4(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm7,%ymm7
	vpbroadcastd 4(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm9,%ymm9
	vpbroadcastd 4(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm12,%ymm12
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm11,%ymm11
	vmovdqa 128(%rdi),%ymm0
	vmovdqa 160(%rdi),%ymm1
	vpbroadcastd 8(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm5,%ymm5
	vpbroadcastd 8(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm7,%ymm7
	vpbroadcastd 8(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm9,%ymm9
	vpbroadcastd 8(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm12,%ymm12
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm11,%ymm11
	vmovdqa 192(%rdi),%ymm0
	vmovdqa 224(%rdi),%ymm1
	vpbroadcastd 12(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm5,%ymm5
	vpbroadcastd 12(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm7,%ymm7
	vpbroadcastd 12(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm9,%ymm9
	vpbroadcastd 12(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm12,%ymm12
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm11,%ymm11
	vmovdqa 256(%rdi),%ymm0
	vmovdqa 288(%rdi),%ymm1
	vpbroadcastd 16(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm5,%ymm5
	vpbroadcastd 16(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm7,%ymm7
	vpbroadcastd 16(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm9,%ymm9
	vpbroadcastd 16(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm12,%ymm12
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm11,%ymm11
	vmovdqa 320(%rdi),%ymm0
	vmovdqa 352(%rdi),%ymm1
	vpbroadcastd 20(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm5,%ymm5
	vpbroadcastd 20(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm7,%ymm7
	vpbroadcastd 20(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm9,%ymm9
	vpbroadcastd 20(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm12,%ymm12
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm11,%ymm11
	vmovdqa 384(%rdi),%ymm0
	vmovdqa 416(%rdi),%ymm1
	vpbroadcastd 24(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm5,%ymm5
	vpbroadcastd 24(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm7,%ymm7
	vpbroadcastd 24(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm9,%ymm9
	vpbroadcastd 24(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm12,%ymm12
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm11,%ymm11
	vmovdqa 448(%rdi),%ymm0
	vmovdqa 480(%rdi),%ymm1
	vpbroadcastd 28(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm5,%ymm5
	vpbroadcastd 28(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm7,%ymm7
	vpbroadcastd 28(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm9,%ymm9
	vpbroadcastd 28(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm1,%ymm3
	vpaddw %ymm3,%ymm12,%ymm12
	vpmaddubsw %ymm2,%ymm0,%ymm2
	vpaddw %ymm2,%ymm11,%ymm11
	vmovdqa .Lhand_A_ones(%rip),%ymm0
	vmovaps .Lhand_A_bias(%rip),%ymm1
	vpbroadcastd 32(%r10),%ymm2
	vbroadcastss 60(%r10),%ymm3
	vpmaddwd %ymm0,%ymm5,%ymm5
	vpaddd %ymm2,%ymm5,%ymm5
	vsubps %ymm1,%ymm5,%ymm5
	vfmadd213ps 0(%rsp),%ymm3,%ymm5
	vmovaps %ymm5,0(%rsp)
	vpmaddwd %ymm0,%ymm6,%ymm6
	vpaddd %ymm2,%ymm6,%ymm6
	vsubps %ymm1,%ymm6,%ymm6
	vfmadd213ps 32(%rsp),%ymm3,%ymm6
	vmovaps %ymm6,32(%rsp)
	vpbroadcastd 32(%r11),%ymm2
	vbroadcastss 60(%r11),%ymm3
	vpmaddwd %ymm0,%ymm7,%ymm7
	vpaddd %ymm2,%ymm7,%ymm7
	vsubps %ymm1,%ymm7,%ymm7
	vfmadd213ps 64(%rsp),%ymm3,%ymm7
	vmovaps %ymm7,64(%rsp)
	vpmaddwd %ymm0,%ymm8,%ymm8
	vpaddd %ymm2,%ymm8,%ymm8
	vsubps %ymm1,%ymm8,%ymm8
	vfmadd213ps 96(%rsp),%ymm3,%ymm8
	vmovaps %ymm8,96(%rsp)
	vpbroadcastd 32(%rax),%ymm2
	vbroadcastss 60(%rax),%ymm3
	vpmaddwd %ymm0,%ymm9,%ymm9
	vpaddd %ymm2,%ymm9,%ymm9
	vsubps %ymm1,%ymm9,%ymm9
	vfmadd213ps 128(%rsp),%ymm3,%ymm9
	vmovaps %ymm9,128(%rsp)
	vpmaddwd %ymm0,%ymm10,%ymm10
	vpaddd %ymm2,%ymm10,%ymm10
	vsubps %ymm1,%ymm10,%ymm10
	vfmadd213ps 160(%rsp),%ymm3,%ymm10
	vmovaps %ymm10,160(%rsp)
	vpbroadcastd 32(%rcx),%ymm2
	vbroadcastss 60(%rcx),%ymm3
	vpmaddwd %ymm0,%ymm11,%ymm11
	vpaddd %ymm2,%ymm11,%ymm11
	vsubps %ymm1,%ymm11,%ymm11
	vfmadd213ps 192(%rsp),%ymm3,%ymm11
	vmovaps %ymm11,192(%rsp)
	vpmaddwd %ymm0,%ymm12,%ymm12
	vpaddd %ymm2,%ymm12,%ymm12
	vsubps %ymm1,%ymm12,%ymm12
	vfmadd213ps 224(%rsp),%ymm3,%ymm12
	vmovaps %ymm12,224(%rsp)
	addq $64,%r10
	addq $64,%r11
	addq $64,%rax
	addq $64,%rcx
	addq $512,%rdi
	decl %r8d
	jnz .Lhand_A_1
	vmovaps 0(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 0(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,0(%rbp)
	vmovaps 32(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 32(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,32(%rbp)
	vmovaps 64(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 64(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,64(%rbp)
	vmovaps 96(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 96(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,96(%rbp)
	vmovaps 128(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 128(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,128(%rbp)
	vmovaps 160(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 160(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,160(%rbp)
	vmovaps 192(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 192(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,192(%rbp)
	vmovaps 224(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 224(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,224(%rbp)
	vzeroupper
	movq 288(%rsp),%rax
	leaq -16(%rax),%rsp
	popq %rbp
	popq %rbx
	retq
	.p2align 5
.Lhand_A_ones:
	.long 0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001
.Lhand_A_bias:
	.long 0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000
	.p2align 6
	.globl hand_B
hand_B:
	movq %rsp,%rax
	pushq %rbx
	pushq %rbp
	movq 8(%rax),%rbp
	movl %ecx,%ebx
	subl %ecx,%r8d
	subq $320,%rsp
	andq $-64,%rsp
	movq %rax,288(%rsp)
	shlq $8,%rdx
	movslq %ebx,%rbx
	movq %rbx,%rcx
	shlq $6,%rcx
	addq %rcx,%rdx
	shlq $9,%rbx
	addq %rbx,%rdi
	movq 0(%rsi),%r10
	addq %rdx,%r10
	movq 8(%rsi),%r11
	addq %rdx,%r11
	movq 16(%rsi),%rax
	addq %rdx,%rax
	movq 24(%rsi),%rcx
	addq %rdx,%rcx
	vxorps %xmm0,%xmm0,%xmm0
	vmovaps %ymm0,0(%rsp)
	vmovaps %ymm0,32(%rsp)
	vmovaps %ymm0,64(%rsp)
	vmovaps %ymm0,96(%rsp)
	vmovaps %ymm0,128(%rsp)
	vmovaps %ymm0,160(%rsp)
	vmovaps %ymm0,192(%rsp)
	vmovaps %ymm0,224(%rsp)
	.p2align 6
.Lhand_B_1:
	vmovdqa 0(%rdi),%ymm0
	vmovdqa 32(%rdi),%ymm1
	vpbroadcastd 0(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm5
	vpmaddubsw %ymm2,%ymm1,%ymm6
	vpbroadcastd 0(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm7
	vpmaddubsw %ymm2,%ymm1,%ymm8
	vpbroadcastd 0(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm9
	vpmaddubsw %ymm2,%ymm1,%ymm10
	vpbroadcastd 0(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm11
	vpmaddubsw %ymm2,%ymm1,%ymm12
	vmovdqa 64(%rdi),%ymm0
	vmovdqa 96(%rdi),%ymm1
	vpbroadcastd 4(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 4(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 4(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 4(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 128(%rdi),%ymm0
	vmovdqa 160(%rdi),%ymm1
	vpbroadcastd 8(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 8(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 8(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 8(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 192(%rdi),%ymm0
	vmovdqa 224(%rdi),%ymm1
	vpbroadcastd 12(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 12(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 12(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 12(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 256(%rdi),%ymm0
	vmovdqa 288(%rdi),%ymm1
	vpbroadcastd 16(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 16(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 16(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 16(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 320(%rdi),%ymm0
	vmovdqa 352(%rdi),%ymm1
	vpbroadcastd 20(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 20(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 20(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 20(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 384(%rdi),%ymm0
	vmovdqa 416(%rdi),%ymm1
	vpbroadcastd 24(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 24(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 24(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 24(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 448(%rdi),%ymm0
	vmovdqa 480(%rdi),%ymm1
	vpbroadcastd 28(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 28(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 28(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 28(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa .Lhand_B_ones(%rip),%ymm0
	vmovaps .Lhand_B_bias(%rip),%ymm1
	vpbroadcastd 32(%r10),%ymm2
	vbroadcastss 60(%r10),%ymm3
	vpmaddwd %ymm0,%ymm5,%ymm5
	vpaddd %ymm2,%ymm5,%ymm5
	vsubps %ymm1,%ymm5,%ymm5
	vfmadd213ps 0(%rsp),%ymm3,%ymm5
	vmovaps %ymm5,0(%rsp)
	vpmaddwd %ymm0,%ymm6,%ymm6
	vpaddd %ymm2,%ymm6,%ymm6
	vsubps %ymm1,%ymm6,%ymm6
	vfmadd213ps 32(%rsp),%ymm3,%ymm6
	vmovaps %ymm6,32(%rsp)
	vpbroadcastd 32(%r11),%ymm2
	vbroadcastss 60(%r11),%ymm3
	vpmaddwd %ymm0,%ymm7,%ymm7
	vpaddd %ymm2,%ymm7,%ymm7
	vsubps %ymm1,%ymm7,%ymm7
	vfmadd213ps 64(%rsp),%ymm3,%ymm7
	vmovaps %ymm7,64(%rsp)
	vpmaddwd %ymm0,%ymm8,%ymm8
	vpaddd %ymm2,%ymm8,%ymm8
	vsubps %ymm1,%ymm8,%ymm8
	vfmadd213ps 96(%rsp),%ymm3,%ymm8
	vmovaps %ymm8,96(%rsp)
	vpbroadcastd 32(%rax),%ymm2
	vbroadcastss 60(%rax),%ymm3
	vpmaddwd %ymm0,%ymm9,%ymm9
	vpaddd %ymm2,%ymm9,%ymm9
	vsubps %ymm1,%ymm9,%ymm9
	vfmadd213ps 128(%rsp),%ymm3,%ymm9
	vmovaps %ymm9,128(%rsp)
	vpmaddwd %ymm0,%ymm10,%ymm10
	vpaddd %ymm2,%ymm10,%ymm10
	vsubps %ymm1,%ymm10,%ymm10
	vfmadd213ps 160(%rsp),%ymm3,%ymm10
	vmovaps %ymm10,160(%rsp)
	vpbroadcastd 32(%rcx),%ymm2
	vbroadcastss 60(%rcx),%ymm3
	vpmaddwd %ymm0,%ymm11,%ymm11
	vpaddd %ymm2,%ymm11,%ymm11
	vsubps %ymm1,%ymm11,%ymm11
	vfmadd213ps 192(%rsp),%ymm3,%ymm11
	vmovaps %ymm11,192(%rsp)
	vpmaddwd %ymm0,%ymm12,%ymm12
	vpaddd %ymm2,%ymm12,%ymm12
	vsubps %ymm1,%ymm12,%ymm12
	vfmadd213ps 224(%rsp),%ymm3,%ymm12
	vmovaps %ymm12,224(%rsp)
	addq $64,%r10
	addq $64,%r11
	addq $64,%rax
	addq $64,%rcx
	addq $512,%rdi
	decl %r8d
	jnz .Lhand_B_1
	vmovaps 0(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 0(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,0(%rbp)
	vmovaps 32(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 32(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,32(%rbp)
	vmovaps 64(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 64(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,64(%rbp)
	vmovaps 96(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 96(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,96(%rbp)
	vmovaps 128(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 128(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,128(%rbp)
	vmovaps 160(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 160(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,160(%rbp)
	vmovaps 192(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 192(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,192(%rbp)
	vmovaps 224(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 224(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,224(%rbp)
	vzeroupper
	movq 288(%rsp),%rax
	leaq -16(%rax),%rsp
	popq %rbp
	popq %rbx
	retq
	.p2align 5
.Lhand_B_ones:
	.long 0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001
.Lhand_B_bias:
	.long 0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000
	.p2align 6
	.globl hand_C
hand_C:
	movq %rsp,%rax
	pushq %rbx
	pushq %rbp
	movq 8(%rax),%rbp
	movl %ecx,%ebx
	subl %ecx,%r8d
	subq $320,%rsp
	andq $-64,%rsp
	movq %rax,288(%rsp)
	shlq $8,%rdx
	movslq %ebx,%rbx
	movq %rbx,%rcx
	shlq $6,%rcx
	addq %rcx,%rdx
	shlq $9,%rbx
	addq %rbx,%rdi
	movq 0(%rsi),%r10
	addq %rdx,%r10
	movq 8(%rsi),%r11
	addq %rdx,%r11
	movq 16(%rsi),%rax
	addq %rdx,%rax
	movq 24(%rsi),%rcx
	addq %rdx,%rcx
	vxorps %xmm0,%xmm0,%xmm0
	vmovaps %ymm0,0(%rsp)
	vmovaps %ymm0,32(%rsp)
	vmovaps %ymm0,64(%rsp)
	vmovaps %ymm0,96(%rsp)
	vmovaps %ymm0,128(%rsp)
	vmovaps %ymm0,160(%rsp)
	vmovaps %ymm0,192(%rsp)
	vmovaps %ymm0,224(%rsp)
	.p2align 6
.Lhand_C_1:
	vmovdqa 0(%rdi),%ymm0
	vmovdqa 32(%rdi),%ymm1
	vpbroadcastd 0(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm5
	vpmaddubsw %ymm2,%ymm1,%ymm6
	vpbroadcastd 0(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm7
	vpmaddubsw %ymm2,%ymm1,%ymm8
	vpbroadcastd 0(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm9
	vpmaddubsw %ymm2,%ymm1,%ymm10
	vpbroadcastd 0(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm11
	vpmaddubsw %ymm2,%ymm1,%ymm12
	vmovdqa 64(%rdi),%ymm0
	vmovdqa 96(%rdi),%ymm1
	vpbroadcastd 4(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 4(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm7,%ymm7
	vpaddw %ymm4,%ymm8,%ymm8
	vpbroadcastd 4(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpbroadcastd 4(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm11,%ymm11
	vpaddw %ymm4,%ymm12,%ymm12
	vmovdqa 128(%rdi),%ymm0
	vmovdqa 160(%rdi),%ymm1
	vpbroadcastd 8(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 8(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm7,%ymm7
	vpaddw %ymm4,%ymm8,%ymm8
	vpbroadcastd 8(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpbroadcastd 8(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm11,%ymm11
	vpaddw %ymm4,%ymm12,%ymm12
	vmovdqa 192(%rdi),%ymm0
	vmovdqa 224(%rdi),%ymm1
	vpbroadcastd 12(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 12(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm7,%ymm7
	vpaddw %ymm4,%ymm8,%ymm8
	vpbroadcastd 12(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpbroadcastd 12(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm11,%ymm11
	vpaddw %ymm4,%ymm12,%ymm12
	vmovdqa 256(%rdi),%ymm0
	vmovdqa 288(%rdi),%ymm1
	vpbroadcastd 16(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 16(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm7,%ymm7
	vpaddw %ymm4,%ymm8,%ymm8
	vpbroadcastd 16(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpbroadcastd 16(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm11,%ymm11
	vpaddw %ymm4,%ymm12,%ymm12
	vmovdqa 320(%rdi),%ymm0
	vmovdqa 352(%rdi),%ymm1
	vpbroadcastd 20(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 20(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm7,%ymm7
	vpaddw %ymm4,%ymm8,%ymm8
	vpbroadcastd 20(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpbroadcastd 20(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm11,%ymm11
	vpaddw %ymm4,%ymm12,%ymm12
	vmovdqa 384(%rdi),%ymm0
	vmovdqa 416(%rdi),%ymm1
	vpbroadcastd 24(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 24(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm7,%ymm7
	vpaddw %ymm4,%ymm8,%ymm8
	vpbroadcastd 24(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpbroadcastd 24(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm11,%ymm11
	vpaddw %ymm4,%ymm12,%ymm12
	vmovdqa 448(%rdi),%ymm0
	vmovdqa 480(%rdi),%ymm1
	vpbroadcastd 28(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpbroadcastd 28(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm7,%ymm7
	vpaddw %ymm4,%ymm8,%ymm8
	vpbroadcastd 28(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpbroadcastd 28(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpaddw %ymm3,%ymm11,%ymm11
	vpaddw %ymm4,%ymm12,%ymm12
	vmovdqa .Lhand_C_ones(%rip),%ymm0
	vmovaps .Lhand_C_bias(%rip),%ymm1
	vpbroadcastd 32(%r10),%ymm2
	vbroadcastss 60(%r10),%ymm3
	vpmaddwd %ymm0,%ymm5,%ymm5
	vpaddd %ymm2,%ymm5,%ymm5
	vsubps %ymm1,%ymm5,%ymm5
	vfmadd213ps 0(%rsp),%ymm3,%ymm5
	vmovaps %ymm5,0(%rsp)
	vpmaddwd %ymm0,%ymm6,%ymm6
	vpaddd %ymm2,%ymm6,%ymm6
	vsubps %ymm1,%ymm6,%ymm6
	vfmadd213ps 32(%rsp),%ymm3,%ymm6
	vmovaps %ymm6,32(%rsp)
	vpbroadcastd 32(%r11),%ymm2
	vbroadcastss 60(%r11),%ymm3
	vpmaddwd %ymm0,%ymm7,%ymm7
	vpaddd %ymm2,%ymm7,%ymm7
	vsubps %ymm1,%ymm7,%ymm7
	vfmadd213ps 64(%rsp),%ymm3,%ymm7
	vmovaps %ymm7,64(%rsp)
	vpmaddwd %ymm0,%ymm8,%ymm8
	vpaddd %ymm2,%ymm8,%ymm8
	vsubps %ymm1,%ymm8,%ymm8
	vfmadd213ps 96(%rsp),%ymm3,%ymm8
	vmovaps %ymm8,96(%rsp)
	vpbroadcastd 32(%rax),%ymm2
	vbroadcastss 60(%rax),%ymm3
	vpmaddwd %ymm0,%ymm9,%ymm9
	vpaddd %ymm2,%ymm9,%ymm9
	vsubps %ymm1,%ymm9,%ymm9
	vfmadd213ps 128(%rsp),%ymm3,%ymm9
	vmovaps %ymm9,128(%rsp)
	vpmaddwd %ymm0,%ymm10,%ymm10
	vpaddd %ymm2,%ymm10,%ymm10
	vsubps %ymm1,%ymm10,%ymm10
	vfmadd213ps 160(%rsp),%ymm3,%ymm10
	vmovaps %ymm10,160(%rsp)
	vpbroadcastd 32(%rcx),%ymm2
	vbroadcastss 60(%rcx),%ymm3
	vpmaddwd %ymm0,%ymm11,%ymm11
	vpaddd %ymm2,%ymm11,%ymm11
	vsubps %ymm1,%ymm11,%ymm11
	vfmadd213ps 192(%rsp),%ymm3,%ymm11
	vmovaps %ymm11,192(%rsp)
	vpmaddwd %ymm0,%ymm12,%ymm12
	vpaddd %ymm2,%ymm12,%ymm12
	vsubps %ymm1,%ymm12,%ymm12
	vfmadd213ps 224(%rsp),%ymm3,%ymm12
	vmovaps %ymm12,224(%rsp)
	addq $64,%r10
	addq $64,%r11
	addq $64,%rax
	addq $64,%rcx
	addq $512,%rdi
	decl %r8d
	jnz .Lhand_C_1
	vmovaps 0(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 0(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,0(%rbp)
	vmovaps 32(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 32(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,32(%rbp)
	vmovaps 64(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 64(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,64(%rbp)
	vmovaps 96(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 96(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,96(%rbp)
	vmovaps 128(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 128(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,128(%rbp)
	vmovaps 160(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 160(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,160(%rbp)
	vmovaps 192(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 192(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,192(%rbp)
	vmovaps 224(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 224(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,224(%rbp)
	vzeroupper
	movq 288(%rsp),%rax
	leaq -16(%rax),%rsp
	popq %rbp
	popq %rbx
	retq
	.p2align 5
.Lhand_C_ones:
	.long 0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001
.Lhand_C_bias:
	.long 0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000
	.p2align 6
	.globl hand_D
hand_D:
	movq %rsp,%rax
	pushq %rbx
	pushq %rbp
	movq 8(%rax),%rbp
	movl %ecx,%ebx
	subl %ecx,%r8d
	subq $320,%rsp
	andq $-64,%rsp
	movq %rax,288(%rsp)
	shlq $8,%rdx
	movslq %ebx,%rbx
	movq %rbx,%rcx
	shlq $6,%rcx
	addq %rcx,%rdx
	shlq $9,%rbx
	addq %rbx,%rdi
	movq 0(%rsi),%r10
	addq %rdx,%r10
	movq 8(%rsi),%r11
	addq %rdx,%r11
	movq 16(%rsi),%rax
	addq %rdx,%rax
	movq 24(%rsi),%rcx
	addq %rdx,%rcx
	vxorps %xmm0,%xmm0,%xmm0
	vmovaps %ymm0,0(%rsp)
	vmovaps %ymm0,32(%rsp)
	vmovaps %ymm0,64(%rsp)
	vmovaps %ymm0,96(%rsp)
	vmovaps %ymm0,128(%rsp)
	vmovaps %ymm0,160(%rsp)
	vmovaps %ymm0,192(%rsp)
	vmovaps %ymm0,224(%rsp)
	.p2align 6
.Lhand_D_1:
	vmovdqa 0(%rdi),%ymm0
	vmovdqa 32(%rdi),%ymm1
	vpbroadcastd 0(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm5
	vpmaddubsw %ymm2,%ymm1,%ymm6
	vpbroadcastd 0(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm7
	vpmaddubsw %ymm2,%ymm1,%ymm8
	vpbroadcastd 0(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm9
	vpmaddubsw %ymm2,%ymm1,%ymm10
	vpbroadcastd 0(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm11
	vpmaddubsw %ymm2,%ymm1,%ymm12
	vmovdqa 64(%rdi),%ymm0
	vmovdqa 96(%rdi),%ymm1
	vpbroadcastd 4(%r10),%ymm2
	vpbroadcastd 4(%r11),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 4(%rax),%ymm2
	vpbroadcastd 4(%rcx),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 128(%rdi),%ymm0
	vmovdqa 160(%rdi),%ymm1
	vpbroadcastd 8(%r10),%ymm2
	vpbroadcastd 8(%r11),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 8(%rax),%ymm2
	vpbroadcastd 8(%rcx),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 192(%rdi),%ymm0
	vmovdqa 224(%rdi),%ymm1
	vpbroadcastd 12(%r10),%ymm2
	vpbroadcastd 12(%r11),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 12(%rax),%ymm2
	vpbroadcastd 12(%rcx),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 256(%rdi),%ymm0
	vmovdqa 288(%rdi),%ymm1
	vpbroadcastd 16(%r10),%ymm2
	vpbroadcastd 16(%r11),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 16(%rax),%ymm2
	vpbroadcastd 16(%rcx),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 320(%rdi),%ymm0
	vmovdqa 352(%rdi),%ymm1
	vpbroadcastd 20(%r10),%ymm2
	vpbroadcastd 20(%r11),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 20(%rax),%ymm2
	vpbroadcastd 20(%rcx),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 384(%rdi),%ymm0
	vmovdqa 416(%rdi),%ymm1
	vpbroadcastd 24(%r10),%ymm2
	vpbroadcastd 24(%r11),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 24(%rax),%ymm2
	vpbroadcastd 24(%rcx),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa 448(%rdi),%ymm0
	vmovdqa 480(%rdi),%ymm1
	vpbroadcastd 28(%r10),%ymm2
	vpbroadcastd 28(%r11),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm5,%ymm5
	vpaddw %ymm4,%ymm6,%ymm6
	vpaddw %ymm13,%ymm7,%ymm7
	vpaddw %ymm14,%ymm8,%ymm8
	vpbroadcastd 28(%rax),%ymm2
	vpbroadcastd 28(%rcx),%ymm15
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpmaddubsw %ymm15,%ymm0,%ymm13
	vpmaddubsw %ymm15,%ymm1,%ymm14
	vpaddw %ymm3,%ymm9,%ymm9
	vpaddw %ymm4,%ymm10,%ymm10
	vpaddw %ymm13,%ymm11,%ymm11
	vpaddw %ymm14,%ymm12,%ymm12
	vmovdqa .Lhand_D_ones(%rip),%ymm0
	vmovaps .Lhand_D_bias(%rip),%ymm1
	vpbroadcastd 32(%r10),%ymm2
	vbroadcastss 60(%r10),%ymm3
	vpmaddwd %ymm0,%ymm5,%ymm5
	vpaddd %ymm2,%ymm5,%ymm5
	vsubps %ymm1,%ymm5,%ymm5
	vfmadd213ps 0(%rsp),%ymm3,%ymm5
	vmovaps %ymm5,0(%rsp)
	vpmaddwd %ymm0,%ymm6,%ymm6
	vpaddd %ymm2,%ymm6,%ymm6
	vsubps %ymm1,%ymm6,%ymm6
	vfmadd213ps 32(%rsp),%ymm3,%ymm6
	vmovaps %ymm6,32(%rsp)
	vpbroadcastd 32(%r11),%ymm2
	vbroadcastss 60(%r11),%ymm3
	vpmaddwd %ymm0,%ymm7,%ymm7
	vpaddd %ymm2,%ymm7,%ymm7
	vsubps %ymm1,%ymm7,%ymm7
	vfmadd213ps 64(%rsp),%ymm3,%ymm7
	vmovaps %ymm7,64(%rsp)
	vpmaddwd %ymm0,%ymm8,%ymm8
	vpaddd %ymm2,%ymm8,%ymm8
	vsubps %ymm1,%ymm8,%ymm8
	vfmadd213ps 96(%rsp),%ymm3,%ymm8
	vmovaps %ymm8,96(%rsp)
	vpbroadcastd 32(%rax),%ymm2
	vbroadcastss 60(%rax),%ymm3
	vpmaddwd %ymm0,%ymm9,%ymm9
	vpaddd %ymm2,%ymm9,%ymm9
	vsubps %ymm1,%ymm9,%ymm9
	vfmadd213ps 128(%rsp),%ymm3,%ymm9
	vmovaps %ymm9,128(%rsp)
	vpmaddwd %ymm0,%ymm10,%ymm10
	vpaddd %ymm2,%ymm10,%ymm10
	vsubps %ymm1,%ymm10,%ymm10
	vfmadd213ps 160(%rsp),%ymm3,%ymm10
	vmovaps %ymm10,160(%rsp)
	vpbroadcastd 32(%rcx),%ymm2
	vbroadcastss 60(%rcx),%ymm3
	vpmaddwd %ymm0,%ymm11,%ymm11
	vpaddd %ymm2,%ymm11,%ymm11
	vsubps %ymm1,%ymm11,%ymm11
	vfmadd213ps 192(%rsp),%ymm3,%ymm11
	vmovaps %ymm11,192(%rsp)
	vpmaddwd %ymm0,%ymm12,%ymm12
	vpaddd %ymm2,%ymm12,%ymm12
	vsubps %ymm1,%ymm12,%ymm12
	vfmadd213ps 224(%rsp),%ymm3,%ymm12
	vmovaps %ymm12,224(%rsp)
	addq $64,%r10
	addq $64,%r11
	addq $64,%rax
	addq $64,%rcx
	addq $512,%rdi
	decl %r8d
	jnz .Lhand_D_1
	vmovaps 0(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 0(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,0(%rbp)
	vmovaps 32(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 32(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,32(%rbp)
	vmovaps 64(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 64(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,64(%rbp)
	vmovaps 96(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 96(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,96(%rbp)
	vmovaps 128(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 128(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,128(%rbp)
	vmovaps 160(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 160(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,160(%rbp)
	vmovaps 192(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 192(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,192(%rbp)
	vmovaps 224(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 224(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,224(%rbp)
	vzeroupper
	movq 288(%rsp),%rax
	leaq -16(%rax),%rsp
	popq %rbp
	popq %rbx
	retq
	.p2align 5
.Lhand_D_ones:
	.long 0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001
.Lhand_D_bias:
	.long 0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000
	.p2align 6
	.globl hand_E
hand_E:
	movq %rsp,%rax
	pushq %rbx
	pushq %rbp
	movq 8(%rax),%rbp
	movl %ecx,%ebx
	subl %ecx,%r8d
	subq $320,%rsp
	andq $-64,%rsp
	movq %rax,288(%rsp)
	shlq $8,%rdx
	movslq %ebx,%rbx
	movq %rbx,%rcx
	shlq $6,%rcx
	addq %rcx,%rdx
	shlq $9,%rbx
	addq %rbx,%rdi
	movq 0(%rsi),%r10
	addq %rdx,%r10
	movq 8(%rsi),%r11
	addq %rdx,%r11
	movq 16(%rsi),%rax
	addq %rdx,%rax
	movq 24(%rsi),%rcx
	addq %rdx,%rcx
	vxorps %xmm0,%xmm0,%xmm0
	vmovaps %ymm0,0(%rsp)
	vmovaps %ymm0,32(%rsp)
	vmovaps %ymm0,64(%rsp)
	vmovaps %ymm0,96(%rsp)
	vmovaps %ymm0,128(%rsp)
	vmovaps %ymm0,160(%rsp)
	vmovaps %ymm0,192(%rsp)
	vmovaps %ymm0,224(%rsp)
	.p2align 6
.Lhand_E_1:
	vmovdqa 0(%rdi),%ymm0
	vmovdqa 32(%rdi),%ymm1
	vpbroadcastd 0(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm5
	vpmaddubsw %ymm2,%ymm1,%ymm6
	vpbroadcastd 0(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm7
	vpmaddubsw %ymm2,%ymm1,%ymm8
	vpbroadcastd 0(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm9
	vpmaddubsw %ymm2,%ymm1,%ymm10
	vpbroadcastd 0(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm11
	vpmaddubsw %ymm2,%ymm1,%ymm12
	vmovdqa 64(%rdi),%ymm0
	vmovdqa 96(%rdi),%ymm1
	vpbroadcastd 4(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 4(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpbroadcastd 4(%rax),%ymm2
	vpaddw %ymm3,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm0,%ymm15
	vpaddw %ymm4,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm1,%ymm2
	vpbroadcastd 4(%rcx),%ymm3
	vpaddw %ymm13,%ymm7,%ymm7
	vpmaddubsw %ymm3,%ymm0,%ymm4
	vpaddw %ymm14,%ymm8,%ymm8
	vpmaddubsw %ymm3,%ymm1,%ymm3
	vpaddw %ymm15,%ymm9,%ymm9
	vpaddw %ymm2,%ymm10,%ymm10
	vpaddw %ymm4,%ymm11,%ymm11
	vpaddw %ymm3,%ymm12,%ymm12
	vmovdqa 128(%rdi),%ymm0
	vmovdqa 160(%rdi),%ymm1
	vpbroadcastd 8(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 8(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpbroadcastd 8(%rax),%ymm2
	vpaddw %ymm3,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm0,%ymm15
	vpaddw %ymm4,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm1,%ymm2
	vpbroadcastd 8(%rcx),%ymm3
	vpaddw %ymm13,%ymm7,%ymm7
	vpmaddubsw %ymm3,%ymm0,%ymm4
	vpaddw %ymm14,%ymm8,%ymm8
	vpmaddubsw %ymm3,%ymm1,%ymm3
	vpaddw %ymm15,%ymm9,%ymm9
	vpaddw %ymm2,%ymm10,%ymm10
	vpaddw %ymm4,%ymm11,%ymm11
	vpaddw %ymm3,%ymm12,%ymm12
	vmovdqa 192(%rdi),%ymm0
	vmovdqa 224(%rdi),%ymm1
	vpbroadcastd 12(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 12(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpbroadcastd 12(%rax),%ymm2
	vpaddw %ymm3,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm0,%ymm15
	vpaddw %ymm4,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm1,%ymm2
	vpbroadcastd 12(%rcx),%ymm3
	vpaddw %ymm13,%ymm7,%ymm7
	vpmaddubsw %ymm3,%ymm0,%ymm4
	vpaddw %ymm14,%ymm8,%ymm8
	vpmaddubsw %ymm3,%ymm1,%ymm3
	vpaddw %ymm15,%ymm9,%ymm9
	vpaddw %ymm2,%ymm10,%ymm10
	vpaddw %ymm4,%ymm11,%ymm11
	vpaddw %ymm3,%ymm12,%ymm12
	vmovdqa 256(%rdi),%ymm0
	vmovdqa 288(%rdi),%ymm1
	vpbroadcastd 16(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 16(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpbroadcastd 16(%rax),%ymm2
	vpaddw %ymm3,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm0,%ymm15
	vpaddw %ymm4,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm1,%ymm2
	vpbroadcastd 16(%rcx),%ymm3
	vpaddw %ymm13,%ymm7,%ymm7
	vpmaddubsw %ymm3,%ymm0,%ymm4
	vpaddw %ymm14,%ymm8,%ymm8
	vpmaddubsw %ymm3,%ymm1,%ymm3
	vpaddw %ymm15,%ymm9,%ymm9
	vpaddw %ymm2,%ymm10,%ymm10
	vpaddw %ymm4,%ymm11,%ymm11
	vpaddw %ymm3,%ymm12,%ymm12
	vmovdqa 320(%rdi),%ymm0
	vmovdqa 352(%rdi),%ymm1
	vpbroadcastd 20(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 20(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpbroadcastd 20(%rax),%ymm2
	vpaddw %ymm3,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm0,%ymm15
	vpaddw %ymm4,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm1,%ymm2
	vpbroadcastd 20(%rcx),%ymm3
	vpaddw %ymm13,%ymm7,%ymm7
	vpmaddubsw %ymm3,%ymm0,%ymm4
	vpaddw %ymm14,%ymm8,%ymm8
	vpmaddubsw %ymm3,%ymm1,%ymm3
	vpaddw %ymm15,%ymm9,%ymm9
	vpaddw %ymm2,%ymm10,%ymm10
	vpaddw %ymm4,%ymm11,%ymm11
	vpaddw %ymm3,%ymm12,%ymm12
	vmovdqa 384(%rdi),%ymm0
	vmovdqa 416(%rdi),%ymm1
	vpbroadcastd 24(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 24(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpbroadcastd 24(%rax),%ymm2
	vpaddw %ymm3,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm0,%ymm15
	vpaddw %ymm4,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm1,%ymm2
	vpbroadcastd 24(%rcx),%ymm3
	vpaddw %ymm13,%ymm7,%ymm7
	vpmaddubsw %ymm3,%ymm0,%ymm4
	vpaddw %ymm14,%ymm8,%ymm8
	vpmaddubsw %ymm3,%ymm1,%ymm3
	vpaddw %ymm15,%ymm9,%ymm9
	vpaddw %ymm2,%ymm10,%ymm10
	vpaddw %ymm4,%ymm11,%ymm11
	vpaddw %ymm3,%ymm12,%ymm12
	vmovdqa 448(%rdi),%ymm0
	vmovdqa 480(%rdi),%ymm1
	vpbroadcastd 28(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm3
	vpmaddubsw %ymm2,%ymm1,%ymm4
	vpbroadcastd 28(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm13
	vpmaddubsw %ymm2,%ymm1,%ymm14
	vpbroadcastd 28(%rax),%ymm2
	vpaddw %ymm3,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm0,%ymm15
	vpaddw %ymm4,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm1,%ymm2
	vpbroadcastd 28(%rcx),%ymm3
	vpaddw %ymm13,%ymm7,%ymm7
	vpmaddubsw %ymm3,%ymm0,%ymm4
	vpaddw %ymm14,%ymm8,%ymm8
	vpmaddubsw %ymm3,%ymm1,%ymm3
	vpaddw %ymm15,%ymm9,%ymm9
	vpaddw %ymm2,%ymm10,%ymm10
	vpaddw %ymm4,%ymm11,%ymm11
	vpaddw %ymm3,%ymm12,%ymm12
	vmovdqa .Lhand_E_ones(%rip),%ymm0
	vmovaps .Lhand_E_bias(%rip),%ymm1
	vpbroadcastd 32(%r10),%ymm2
	vbroadcastss 60(%r10),%ymm3
	vpmaddwd %ymm0,%ymm5,%ymm5
	vpaddd %ymm2,%ymm5,%ymm5
	vsubps %ymm1,%ymm5,%ymm5
	vfmadd213ps 0(%rsp),%ymm3,%ymm5
	vmovaps %ymm5,0(%rsp)
	vpmaddwd %ymm0,%ymm6,%ymm6
	vpaddd %ymm2,%ymm6,%ymm6
	vsubps %ymm1,%ymm6,%ymm6
	vfmadd213ps 32(%rsp),%ymm3,%ymm6
	vmovaps %ymm6,32(%rsp)
	vpbroadcastd 32(%r11),%ymm2
	vbroadcastss 60(%r11),%ymm3
	vpmaddwd %ymm0,%ymm7,%ymm7
	vpaddd %ymm2,%ymm7,%ymm7
	vsubps %ymm1,%ymm7,%ymm7
	vfmadd213ps 64(%rsp),%ymm3,%ymm7
	vmovaps %ymm7,64(%rsp)
	vpmaddwd %ymm0,%ymm8,%ymm8
	vpaddd %ymm2,%ymm8,%ymm8
	vsubps %ymm1,%ymm8,%ymm8
	vfmadd213ps 96(%rsp),%ymm3,%ymm8
	vmovaps %ymm8,96(%rsp)
	vpbroadcastd 32(%rax),%ymm2
	vbroadcastss 60(%rax),%ymm3
	vpmaddwd %ymm0,%ymm9,%ymm9
	vpaddd %ymm2,%ymm9,%ymm9
	vsubps %ymm1,%ymm9,%ymm9
	vfmadd213ps 128(%rsp),%ymm3,%ymm9
	vmovaps %ymm9,128(%rsp)
	vpmaddwd %ymm0,%ymm10,%ymm10
	vpaddd %ymm2,%ymm10,%ymm10
	vsubps %ymm1,%ymm10,%ymm10
	vfmadd213ps 160(%rsp),%ymm3,%ymm10
	vmovaps %ymm10,160(%rsp)
	vpbroadcastd 32(%rcx),%ymm2
	vbroadcastss 60(%rcx),%ymm3
	vpmaddwd %ymm0,%ymm11,%ymm11
	vpaddd %ymm2,%ymm11,%ymm11
	vsubps %ymm1,%ymm11,%ymm11
	vfmadd213ps 192(%rsp),%ymm3,%ymm11
	vmovaps %ymm11,192(%rsp)
	vpmaddwd %ymm0,%ymm12,%ymm12
	vpaddd %ymm2,%ymm12,%ymm12
	vsubps %ymm1,%ymm12,%ymm12
	vfmadd213ps 224(%rsp),%ymm3,%ymm12
	vmovaps %ymm12,224(%rsp)
	addq $64,%r10
	addq $64,%r11
	addq $64,%rax
	addq $64,%rcx
	addq $512,%rdi
	decl %r8d
	jnz .Lhand_E_1
	vmovaps 0(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 0(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,0(%rbp)
	vmovaps 32(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 32(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,32(%rbp)
	vmovaps 64(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 64(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,64(%rbp)
	vmovaps 96(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 96(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,96(%rbp)
	vmovaps 128(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 128(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,128(%rbp)
	vmovaps 160(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 160(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,160(%rbp)
	vmovaps 192(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 192(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,192(%rbp)
	vmovaps 224(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 224(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,224(%rbp)
	vzeroupper
	movq 288(%rsp),%rax
	leaq -16(%rax),%rsp
	popq %rbp
	popq %rbx
	retq
	.p2align 5
.Lhand_E_ones:
	.long 0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001
.Lhand_E_bias:
	.long 0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000
	.p2align 6
	.globl hand_M
hand_M:
	movq %rsp,%rax
	pushq %rbx
	pushq %rbp
	movq 8(%rax),%rbp
	movl %ecx,%ebx
	subl %ecx,%r8d
	subq $320,%rsp
	andq $-64,%rsp
	movq %rax,288(%rsp)
	shlq $8,%rdx
	movslq %ebx,%rbx
	movq %rbx,%rcx
	shlq $6,%rcx
	addq %rcx,%rdx
	shlq $9,%rbx
	addq %rbx,%rdi
	movq 0(%rsi),%r10
	addq %rdx,%r10
	movq 8(%rsi),%r11
	addq %rdx,%r11
	movq 16(%rsi),%rax
	addq %rdx,%rax
	movq 24(%rsi),%rcx
	addq %rdx,%rcx
	vxorps %xmm0,%xmm0,%xmm0
	vmovaps %ymm0,0(%rsp)
	vmovaps %ymm0,32(%rsp)
	vmovaps %ymm0,64(%rsp)
	vmovaps %ymm0,96(%rsp)
	vmovaps %ymm0,128(%rsp)
	vmovaps %ymm0,160(%rsp)
	vmovaps %ymm0,192(%rsp)
	vmovaps %ymm0,224(%rsp)
	.p2align 6
.Lhand_M_1:
	vmovdqa 0(%rdi),%ymm0
	vmovdqa 32(%rdi),%ymm1
	vpbroadcastd 0(%r10),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm5
	vpmaddubsw %ymm2,%ymm1,%ymm6
	vpbroadcastd 0(%r11),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm7
	vpmaddubsw %ymm2,%ymm1,%ymm8
	vpbroadcastd 0(%rax),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm9
	vpmaddubsw %ymm2,%ymm1,%ymm10
	vpbroadcastd 0(%rcx),%ymm2
	vpmaddubsw %ymm2,%ymm0,%ymm11
	vpmaddubsw %ymm2,%ymm1,%ymm12
	vpbroadcastd 4(%r11),%ymm2
	vpbroadcastd 4(%r10),%ymm4
	vmovdqa 64(%rdi),%ymm3
	vmovdqa 96(%rdi),%ymm15
	vpmaddubsw %ymm4,%ymm3,%ymm0
	vpmaddubsw %ymm4,%ymm15,%ymm1
	vpaddw %ymm1,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 4(%rax),%ymm2
	vpaddw %ymm1,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm7,%ymm7
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 4(%rcx),%ymm2
	vpaddw %ymm0,%ymm9,%ymm9
	vpaddw %ymm1,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm11,%ymm11
	vpaddw %ymm1,%ymm12,%ymm12
	vpbroadcastd 8(%r11),%ymm2
	vpbroadcastd 8(%r10),%ymm4
	vmovdqa 128(%rdi),%ymm3
	vmovdqa 160(%rdi),%ymm15
	vpmaddubsw %ymm4,%ymm3,%ymm0
	vpmaddubsw %ymm4,%ymm15,%ymm1
	vpaddw %ymm1,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 8(%rax),%ymm2
	vpaddw %ymm1,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm7,%ymm7
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 8(%rcx),%ymm2
	vpaddw %ymm0,%ymm9,%ymm9
	vpaddw %ymm1,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm11,%ymm11
	vpaddw %ymm1,%ymm12,%ymm12
	vpbroadcastd 12(%r11),%ymm2
	vpbroadcastd 12(%r10),%ymm4
	vmovdqa 192(%rdi),%ymm3
	vmovdqa 224(%rdi),%ymm15
	vpmaddubsw %ymm4,%ymm3,%ymm0
	vpmaddubsw %ymm4,%ymm15,%ymm1
	vpaddw %ymm1,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 12(%rax),%ymm2
	vpaddw %ymm1,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm7,%ymm7
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 12(%rcx),%ymm2
	vpaddw %ymm0,%ymm9,%ymm9
	vpaddw %ymm1,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm11,%ymm11
	vpaddw %ymm1,%ymm12,%ymm12
	vpbroadcastd 16(%r11),%ymm2
	vpbroadcastd 16(%r10),%ymm4
	vmovdqa 256(%rdi),%ymm3
	vmovdqa 288(%rdi),%ymm15
	vpmaddubsw %ymm4,%ymm3,%ymm0
	vpmaddubsw %ymm4,%ymm15,%ymm1
	vpaddw %ymm1,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 16(%rax),%ymm2
	vpaddw %ymm1,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm7,%ymm7
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 16(%rcx),%ymm2
	vpaddw %ymm0,%ymm9,%ymm9
	vpaddw %ymm1,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm11,%ymm11
	vpaddw %ymm1,%ymm12,%ymm12
	vpbroadcastd 20(%r11),%ymm2
	vpbroadcastd 20(%r10),%ymm4
	vmovdqa 320(%rdi),%ymm3
	vmovdqa 352(%rdi),%ymm15
	vpmaddubsw %ymm4,%ymm3,%ymm0
	vpmaddubsw %ymm4,%ymm15,%ymm1
	vpaddw %ymm1,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 20(%rax),%ymm2
	vpaddw %ymm1,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm7,%ymm7
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 20(%rcx),%ymm2
	vpaddw %ymm0,%ymm9,%ymm9
	vpaddw %ymm1,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm11,%ymm11
	vpaddw %ymm1,%ymm12,%ymm12
	vpbroadcastd 24(%r11),%ymm2
	vpbroadcastd 24(%r10),%ymm4
	vmovdqa 384(%rdi),%ymm3
	vmovdqa 416(%rdi),%ymm15
	vpmaddubsw %ymm4,%ymm3,%ymm0
	vpmaddubsw %ymm4,%ymm15,%ymm1
	vpaddw %ymm1,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 24(%rax),%ymm2
	vpaddw %ymm1,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm7,%ymm7
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 24(%rcx),%ymm2
	vpaddw %ymm0,%ymm9,%ymm9
	vpaddw %ymm1,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm11,%ymm11
	vpaddw %ymm1,%ymm12,%ymm12
	vpbroadcastd 28(%r11),%ymm2
	vpbroadcastd 28(%r10),%ymm4
	vmovdqa 448(%rdi),%ymm3
	vmovdqa 480(%rdi),%ymm15
	vpmaddubsw %ymm4,%ymm3,%ymm0
	vpmaddubsw %ymm4,%ymm15,%ymm1
	vpaddw %ymm1,%ymm6,%ymm6
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm5,%ymm5
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 28(%rax),%ymm2
	vpaddw %ymm1,%ymm8,%ymm8
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm7,%ymm7
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpbroadcastd 28(%rcx),%ymm2
	vpaddw %ymm0,%ymm9,%ymm9
	vpaddw %ymm1,%ymm10,%ymm10
	vpmaddubsw %ymm2,%ymm3,%ymm0
	vpmaddubsw %ymm2,%ymm15,%ymm1
	vpaddw %ymm0,%ymm11,%ymm11
	vpaddw %ymm1,%ymm12,%ymm12
	vmovdqa .Lhand_M_ones(%rip),%ymm0
	vmovaps .Lhand_M_bias(%rip),%ymm1
	vpbroadcastd 32(%r10),%ymm2
	vbroadcastss 60(%r10),%ymm3
	vpmaddwd %ymm0,%ymm5,%ymm5
	vpaddd %ymm2,%ymm5,%ymm5
	vsubps %ymm1,%ymm5,%ymm5
	vfmadd213ps 0(%rsp),%ymm3,%ymm5
	vmovaps %ymm5,0(%rsp)
	vpmaddwd %ymm0,%ymm6,%ymm6
	vpaddd %ymm2,%ymm6,%ymm6
	vsubps %ymm1,%ymm6,%ymm6
	vfmadd213ps 32(%rsp),%ymm3,%ymm6
	vmovaps %ymm6,32(%rsp)
	vpbroadcastd 32(%r11),%ymm2
	vbroadcastss 60(%r11),%ymm3
	vpmaddwd %ymm0,%ymm7,%ymm7
	vpaddd %ymm2,%ymm7,%ymm7
	vsubps %ymm1,%ymm7,%ymm7
	vfmadd213ps 64(%rsp),%ymm3,%ymm7
	vmovaps %ymm7,64(%rsp)
	vpmaddwd %ymm0,%ymm8,%ymm8
	vpaddd %ymm2,%ymm8,%ymm8
	vsubps %ymm1,%ymm8,%ymm8
	vfmadd213ps 96(%rsp),%ymm3,%ymm8
	vmovaps %ymm8,96(%rsp)
	vpbroadcastd 32(%rax),%ymm2
	vbroadcastss 60(%rax),%ymm3
	vpmaddwd %ymm0,%ymm9,%ymm9
	vpaddd %ymm2,%ymm9,%ymm9
	vsubps %ymm1,%ymm9,%ymm9
	vfmadd213ps 128(%rsp),%ymm3,%ymm9
	vmovaps %ymm9,128(%rsp)
	vpmaddwd %ymm0,%ymm10,%ymm10
	vpaddd %ymm2,%ymm10,%ymm10
	vsubps %ymm1,%ymm10,%ymm10
	vfmadd213ps 160(%rsp),%ymm3,%ymm10
	vmovaps %ymm10,160(%rsp)
	vpbroadcastd 32(%rcx),%ymm2
	vbroadcastss 60(%rcx),%ymm3
	vpmaddwd %ymm0,%ymm11,%ymm11
	vpaddd %ymm2,%ymm11,%ymm11
	vsubps %ymm1,%ymm11,%ymm11
	vfmadd213ps 192(%rsp),%ymm3,%ymm11
	vmovaps %ymm11,192(%rsp)
	vpmaddwd %ymm0,%ymm12,%ymm12
	vpaddd %ymm2,%ymm12,%ymm12
	vsubps %ymm1,%ymm12,%ymm12
	vfmadd213ps 224(%rsp),%ymm3,%ymm12
	vmovaps %ymm12,224(%rsp)
	addq $64,%r10
	addq $64,%r11
	addq $64,%rax
	addq $64,%rcx
	addq $512,%rdi
	decl %r8d
	jnz .Lhand_M_1
	vmovaps 0(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 0(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,0(%rbp)
	vmovaps 32(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 32(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,32(%rbp)
	vmovaps 64(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 64(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,64(%rbp)
	vmovaps 96(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 96(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,96(%rbp)
	vmovaps 128(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 128(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,128(%rbp)
	vmovaps 160(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 160(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,160(%rbp)
	vmovaps 192(%rsp),%ymm0
	vmovaps 0(%r9),%ymm1
	vfmadd213ps 192(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,192(%rbp)
	vmovaps 224(%rsp),%ymm0
	vmovaps 32(%r9),%ymm1
	vfmadd213ps 224(%rbp),%ymm1,%ymm0
	vmovaps %ymm0,224(%rbp)
	vzeroupper
	movq 288(%rsp),%rax
	leaq -16(%rax),%rsp
	popq %rbp
	popq %rbx
	retq
	.p2align 5
.Lhand_M_ones:
	.long 0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001,0x00010001
.Lhand_M_bias:
	.long 0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000,0x4B400000
	.p2align 6
	.globl win_base
win_base:
.Lwin_base_func_begin72:
	pushq	%rbp
	pushq	%rsi
	pushq	%rdi
	subq	$448, %rsp
	leaq	128(%rsp), %rbp
	vmovaps	%xmm15, 304(%rbp)
	vmovdqa	%xmm14, 288(%rbp)
	vmovaps	%xmm13, 272(%rbp)
	vmovdqa	%xmm12, 256(%rbp)
	vmovdqa	%xmm11, 240(%rbp)
	vmovaps	%xmm10, 224(%rbp)
	vmovaps	%xmm9, 208(%rbp)
	vmovaps	%xmm8, 192(%rbp)
	vmovaps	%xmm7, 176(%rbp)
	vmovaps	%xmm6, 160(%rbp)
	andq	$-32, %rsp
.Lwin_base_tmp5973:
	movq	400(%rbp), %rax
	movq	392(%rbp), %r10
	movl	384(%rbp), %r11d
.Lwin_base_tmp5974:
	vxorps	%xmm1, %xmm1, %xmm1
.Lwin_base_tmp5975:
	vxorps	%xmm15, %xmm15, %xmm15
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm6, %xmm6, %xmm6
	vxorps	%xmm7, %xmm7, %xmm7
	vxorps	%xmm13, %xmm13, %xmm13
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
.Lwin_base_tmp5976:
	subl	%r9d, %r11d
	jle	.Lwin_base_BB72_3
.Lwin_base_tmp5977:
	shlq	$8, %r8
.Lwin_base_tmp5978:
	movslq	%r9d, %r9
.Lwin_base_tmp5979:
	movq	%r9, %rsi
	shlq	$9, %rsi
	addq	%rsi, %rcx
.Lwin_base_tmp5980:
	addq	$480, %rcx
	shlq	$6, %r9
	addq	%r8, %r9
	movq	(%rdx), %r8
	addq	%r9, %r8
	movq	8(%rdx), %rsi
	addq	%r9, %rsi
	movq	16(%rdx), %rdi
	addq	%r9, %rdi
	addq	24(%rdx), %r9
	xorl	%edx, %edx
.Lwin_base_tmp5981:
	.p2align	4
.Lwin_base_BB72_2:
	vmovaps	%ymm7, 64(%rsp)
.Lwin_base_tmp5982:
	vmovaps	%ymm9, 96(%rsp)
.Lwin_base_tmp5983:
	vmovaps	%ymm8, 128(%rsp)
.Lwin_base_tmp5984:
	vmovaps	%ymm13, 160(%rsp)
.Lwin_base_tmp5985:
	vmovaps	%ymm4, 192(%rsp)
.Lwin_base_tmp5986:
	vmovaps	%ymm15, 224(%rsp)
.Lwin_base_tmp5987:
	vmovaps	%ymm1, 256(%rsp)
.Lwin_base_tmp5988:
	vpbroadcastd	(%r8,%rdx), %ymm0
.Lwin_base_tmp5989:
	vmovdqa	-480(%rcx,%rdx,8), %ymm1
.Lwin_base_tmp5990:
	vmovdqa	-448(%rcx,%rdx,8), %ymm2
.Lwin_base_tmp5991:
	vmovdqa	-416(%rcx,%rdx,8), %ymm10
	vmovdqa	-384(%rcx,%rdx,8), %ymm11
.Lwin_base_tmp5992:
	vpmaddubsw	%ymm0, %ymm2, %ymm8
.Lwin_base_tmp5993:
	vpmaddubsw	%ymm0, %ymm1, %ymm0
.Lwin_base_tmp5994:
.Lwin_base_tmp5995:
.Lwin_base_tmp5996:
	vpbroadcastd	(%rsi,%rdx), %ymm3
.Lwin_base_tmp5997:
	vpmaddubsw	%ymm3, %ymm2, %ymm9
.Lwin_base_tmp5998:
	vpmaddubsw	%ymm3, %ymm1, %ymm13
.Lwin_base_tmp5999:
.Lwin_base_tmp6000:
.Lwin_base_tmp6001:
	vpbroadcastd	(%rdi,%rdx), %ymm3
.Lwin_base_tmp6002:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6003:
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6004:
.Lwin_base_tmp6005:
.Lwin_base_tmp6006:
	vpbroadcastd	(%r9,%rdx), %ymm12
.Lwin_base_tmp6007:
	vpmaddubsw	%ymm12, %ymm2, %ymm2
.Lwin_base_tmp6008:
	vpmaddubsw	%ymm12, %ymm1, %ymm1
.Lwin_base_tmp6009:
.Lwin_base_tmp6010:
.Lwin_base_tmp6011:
	vpbroadcastd	4(%r8,%rdx), %ymm12
.Lwin_base_tmp6012:
	vpmaddubsw	%ymm12, %ymm11, %ymm14
.Lwin_base_tmp6013:
	vpaddw	%ymm8, %ymm14, %ymm8
	vpmaddubsw	%ymm12, %ymm10, %ymm12
.Lwin_base_tmp6014:
	vpaddw	%ymm0, %ymm12, %ymm0
.Lwin_base_tmp6015:
.Lwin_base_tmp6016:
.Lwin_base_tmp6017:
	vpbroadcastd	4(%rsi,%rdx), %ymm14
.Lwin_base_tmp6018:
	vpmaddubsw	%ymm14, %ymm11, %ymm12
.Lwin_base_tmp6019:
	vpaddw	%ymm9, %ymm12, %ymm12
.Lwin_base_tmp6020:
	vpmaddubsw	%ymm14, %ymm10, %ymm9
.Lwin_base_tmp6021:
	vpaddw	%ymm13, %ymm9, %ymm9
.Lwin_base_tmp6022:
.Lwin_base_tmp6023:
.Lwin_base_tmp6024:
	vpbroadcastd	4(%rdi,%rdx), %ymm13
.Lwin_base_tmp6025:
	vpmaddubsw	%ymm13, %ymm11, %ymm14
.Lwin_base_tmp6026:
	vpaddw	%ymm4, %ymm14, %ymm14
.Lwin_base_tmp6027:
	vpmaddubsw	%ymm13, %ymm10, %ymm4
.Lwin_base_tmp6028:
	vpaddw	%ymm3, %ymm4, %ymm13
.Lwin_base_tmp6029:
.Lwin_base_tmp6030:
.Lwin_base_tmp6031:
	vpbroadcastd	4(%r9,%rdx), %ymm3
.Lwin_base_tmp6032:
	vpmaddubsw	%ymm3, %ymm11, %ymm4
.Lwin_base_tmp6033:
	vpaddw	%ymm2, %ymm4, %ymm11
	vpmaddubsw	%ymm3, %ymm10, %ymm2
.Lwin_base_tmp6034:
	vpaddw	%ymm1, %ymm2, %ymm10
.Lwin_base_tmp6035:
.Lwin_base_tmp6036:
.Lwin_base_tmp6037:
	vmovdqa	-352(%rcx,%rdx,8), %ymm1
	vmovdqa	-320(%rcx,%rdx,8), %ymm2
.Lwin_base_tmp6038:
	vpbroadcastd	8(%r8,%rdx), %ymm3
.Lwin_base_tmp6039:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6040:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6041:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lwin_base_tmp6042:
.Lwin_base_tmp6043:
.Lwin_base_tmp6044:
	vpbroadcastd	8(%rsi,%rdx), %ymm3
.Lwin_base_tmp6045:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6046:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6047:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_base_tmp6048:
.Lwin_base_tmp6049:
.Lwin_base_tmp6050:
	vpbroadcastd	8(%rdi,%rdx), %ymm3
.Lwin_base_tmp6051:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6052:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6053:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_base_tmp6054:
.Lwin_base_tmp6055:
.Lwin_base_tmp6056:
	vpbroadcastd	8(%r9,%rdx), %ymm3
.Lwin_base_tmp6057:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lwin_base_tmp6058:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lwin_base_tmp6059:
	vpaddw	%ymm1, %ymm10, %ymm10
.Lwin_base_tmp6060:
.Lwin_base_tmp6061:
.Lwin_base_tmp6062:
	vmovdqa	-288(%rcx,%rdx,8), %ymm1
.Lwin_base_tmp6063:
	vmovdqa	-256(%rcx,%rdx,8), %ymm2
.Lwin_base_tmp6064:
	vpbroadcastd	12(%r8,%rdx), %ymm3
.Lwin_base_tmp6065:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6066:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6067:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lwin_base_tmp6068:
.Lwin_base_tmp6069:
.Lwin_base_tmp6070:
	vpbroadcastd	12(%rsi,%rdx), %ymm3
.Lwin_base_tmp6071:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6072:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6073:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_base_tmp6074:
.Lwin_base_tmp6075:
.Lwin_base_tmp6076:
	vpbroadcastd	12(%rdi,%rdx), %ymm3
.Lwin_base_tmp6077:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6078:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6079:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_base_tmp6080:
.Lwin_base_tmp6081:
.Lwin_base_tmp6082:
	vpbroadcastd	12(%r9,%rdx), %ymm3
.Lwin_base_tmp6083:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lwin_base_tmp6084:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lwin_base_tmp6085:
	vpaddw	%ymm1, %ymm10, %ymm10
.Lwin_base_tmp6086:
.Lwin_base_tmp6087:
.Lwin_base_tmp6088:
	vmovdqa	-224(%rcx,%rdx,8), %ymm1
.Lwin_base_tmp6089:
	vmovdqa	-192(%rcx,%rdx,8), %ymm2
.Lwin_base_tmp6090:
	vpbroadcastd	16(%r8,%rdx), %ymm3
.Lwin_base_tmp6091:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6092:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6093:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lwin_base_tmp6094:
.Lwin_base_tmp6095:
.Lwin_base_tmp6096:
	vpbroadcastd	16(%rsi,%rdx), %ymm3
.Lwin_base_tmp6097:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6098:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6099:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_base_tmp6100:
.Lwin_base_tmp6101:
.Lwin_base_tmp6102:
	vpbroadcastd	16(%rdi,%rdx), %ymm3
.Lwin_base_tmp6103:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6104:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6105:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_base_tmp6106:
.Lwin_base_tmp6107:
.Lwin_base_tmp6108:
	vpbroadcastd	16(%r9,%rdx), %ymm3
.Lwin_base_tmp6109:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lwin_base_tmp6110:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lwin_base_tmp6111:
	vpaddw	%ymm1, %ymm10, %ymm10
.Lwin_base_tmp6112:
.Lwin_base_tmp6113:
.Lwin_base_tmp6114:
	vmovdqa	-160(%rcx,%rdx,8), %ymm1
.Lwin_base_tmp6115:
	vmovdqa	-128(%rcx,%rdx,8), %ymm2
.Lwin_base_tmp6116:
	vpbroadcastd	20(%r8,%rdx), %ymm3
.Lwin_base_tmp6117:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6118:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6119:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lwin_base_tmp6120:
.Lwin_base_tmp6121:
.Lwin_base_tmp6122:
	vpbroadcastd	20(%rsi,%rdx), %ymm3
.Lwin_base_tmp6123:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6124:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6125:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_base_tmp6126:
.Lwin_base_tmp6127:
.Lwin_base_tmp6128:
	vpbroadcastd	20(%rdi,%rdx), %ymm3
.Lwin_base_tmp6129:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_base_tmp6130:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_base_tmp6131:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_base_tmp6132:
.Lwin_base_tmp6133:
.Lwin_base_tmp6134:
	vpbroadcastd	20(%r9,%rdx), %ymm3
.Lwin_base_tmp6135:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lwin_base_tmp6136:
	vpaddw	%ymm2, %ymm11, %ymm15
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lwin_base_tmp6137:
	vpaddw	%ymm1, %ymm10, %ymm11
.Lwin_base_tmp6138:
.Lwin_base_tmp6139:
.Lwin_base_tmp6140:
	vmovdqa	-96(%rcx,%rdx,8), %ymm4
	vmovaps	%ymm6, %ymm7
.Lwin_base_tmp6141:
	vmovdqa	-64(%rcx,%rdx,8), %ymm5
.Lwin_base_tmp6142:
	vpbroadcastd	24(%r8,%rdx), %ymm1
.Lwin_base_tmp6143:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Lwin_base_tmp6144:
	vpaddw	%ymm2, %ymm8, %ymm8
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lwin_base_tmp6145:
	vpaddw	%ymm0, %ymm1, %ymm1
.Lwin_base_tmp6146:
.Lwin_base_tmp6147:
.Lwin_base_tmp6148:
	vpbroadcastd	24(%rsi,%rdx), %ymm0
.Lwin_base_tmp6149:
	vpmaddubsw	%ymm0, %ymm5, %ymm2
.Lwin_base_tmp6150:
	vpaddw	%ymm2, %ymm12, %ymm3
	vpmaddubsw	%ymm0, %ymm4, %ymm0
.Lwin_base_tmp6151:
	vpaddw	%ymm0, %ymm9, %ymm2
.Lwin_base_tmp6152:
.Lwin_base_tmp6153:
.Lwin_base_tmp6154:
	vpbroadcastd	24(%rdi,%rdx), %ymm0
.Lwin_base_tmp6155:
	vpmaddubsw	%ymm0, %ymm5, %ymm9
.Lwin_base_tmp6156:
	vpaddw	%ymm14, %ymm9, %ymm14
	vpmaddubsw	%ymm0, %ymm4, %ymm0
.Lwin_base_tmp6157:
	vpaddw	%ymm0, %ymm13, %ymm10
.Lwin_base_tmp6158:
.Lwin_base_tmp6159:
.Lwin_base_tmp6160:
	vpbroadcastd	24(%r9,%rdx), %ymm9
.Lwin_base_tmp6161:
	vpmaddubsw	%ymm9, %ymm5, %ymm0
.Lwin_base_tmp6162:
	vpaddw	%ymm0, %ymm15, %ymm0
.Lwin_base_tmp6163:
	vpmaddubsw	%ymm9, %ymm4, %ymm4
.Lwin_base_tmp6164:
	vpaddw	%ymm4, %ymm11, %ymm12
.Lwin_base_tmp6165:
	vmovdqa	-32(%rcx,%rdx,8), %ymm4
.Lwin_base_tmp6166:
	vmovdqa	(%rcx,%rdx,8), %ymm5
.Lwin_base_tmp6167:
	vpbroadcastd	28(%r8,%rdx), %ymm9
.Lwin_base_tmp6168:
	vpmaddubsw	%ymm9, %ymm5, %ymm11
.Lwin_base_tmp6169:
	vpaddw	%ymm8, %ymm11, %ymm8
	vpmaddubsw	%ymm9, %ymm4, %ymm9
.Lwin_base_tmp6170:
	vpaddw	%ymm1, %ymm9, %ymm9
.Lwin_base_tmp6171:
	vpbroadcastd	28(%rsi,%rdx), %ymm1
.Lwin_base_tmp6172:
	vpmaddubsw	%ymm1, %ymm5, %ymm11
.Lwin_base_tmp6173:
	vpaddw	%ymm3, %ymm11, %ymm11
.Lwin_base_tmp6174:
	vmovaps	224(%rsp), %ymm15
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lwin_base_tmp6175:
	vpaddw	%ymm2, %ymm1, %ymm6
.Lwin_base_tmp6176:
	vpbroadcastd	28(%rdi,%rdx), %ymm1
.Lwin_base_tmp6177:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Lwin_base_tmp6178:
	vpaddw	%ymm2, %ymm14, %ymm3
.Lwin_base_tmp6179:
.Lwin_base_tmp6180:
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lwin_base_tmp6181:
	vpaddw	%ymm1, %ymm10, %ymm14
.Lwin_base_tmp6182:
	vpbroadcastd	28(%r9,%rdx), %ymm1
.Lwin_base_tmp6183:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Lwin_base_tmp6184:
	vmovaps	%ymm7, %ymm10
.Lwin_base_tmp6185:
	vmovaps	64(%rsp), %ymm7
	vmovaps	160(%rsp), %ymm13
	vpaddw	%ymm0, %ymm2, %ymm2
.Lwin_base_tmp6186:
	vpmaddubsw	%ymm1, %ymm4, %ymm0
.Lwin_base_tmp6187:
	vmovaps	192(%rsp), %ymm4
	vpaddw	%ymm0, %ymm12, %ymm12
.Lwin_base_tmp6188:
	vpbroadcastd	32(%r8,%rdx), %ymm0
.Lwin_base_tmp6189:
.Lwin_base_tmp6190:
.Lwin_base_tmp6191:
.Lwin_base_tmp6192:
	vmovaps	%ymm11, (%rsp)
.Lwin_base_tmp6193:
	vmovaps	%ymm3, 32(%rsp)
.Lwin_base_tmp6194:
	vmovdqa	%ymm2, %ymm11
	vpbroadcastw	.Lwin_base_CPI72_2(%rip), %ymm3
.Lwin_base_tmp6195:
	vpmaddwd	%ymm3, %ymm9, %ymm1
.Lwin_base_tmp6196:
	vmovaps	96(%rsp), %ymm9
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_base_tmp6197:
	vpmaddwd	%ymm3, %ymm8, %ymm2
	vmovaps	128(%rsp), %ymm8
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_base_tmp6198:
.Lwin_base_tmp6199:
	vbroadcastss	60(%r8,%rdx), %ymm2
.Lwin_base_tmp6200:
	vbroadcastss	.Lwin_base_CPI72_1(%rip), %ymm5
.Lwin_base_tmp6201:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_base_tmp6202:
	vfmadd231ps	%ymm1, %ymm2, %ymm9
.Lwin_base_tmp6203:
.Lwin_base_tmp6204:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_base_tmp6205:
	vfmadd231ps	%ymm0, %ymm2, %ymm8
.Lwin_base_tmp6206:
	vpbroadcastd	32(%rsi,%rdx), %ymm0
.Lwin_base_tmp6207:
	vpmaddwd	%ymm3, %ymm6, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_base_tmp6208:
	vpmaddwd	(%rsp), %ymm3, %ymm2
.Lwin_base_tmp6209:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_base_tmp6210:
	vbroadcastss	60(%rsi,%rdx), %ymm2
.Lwin_base_tmp6211:
.Lwin_base_tmp6212:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_base_tmp6213:
	vfmadd231ps	%ymm1, %ymm2, %ymm13
.Lwin_base_tmp6214:
.Lwin_base_tmp6215:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_base_tmp6216:
	vfmadd231ps	%ymm0, %ymm2, %ymm7
.Lwin_base_tmp6217:
	vpbroadcastd	32(%rdi,%rdx), %ymm0
.Lwin_base_tmp6218:
	vpmaddwd	%ymm3, %ymm14, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_base_tmp6219:
	vpmaddwd	32(%rsp), %ymm3, %ymm2
.Lwin_base_tmp6220:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_base_tmp6221:
.Lwin_base_tmp6222:
	vbroadcastss	60(%rdi,%rdx), %ymm2
.Lwin_base_tmp6223:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_base_tmp6224:
	vfmadd231ps	%ymm1, %ymm2, %ymm10
.Lwin_base_tmp6225:
	vmovaps	%ymm10, %ymm6
.Lwin_base_tmp6226:
.Lwin_base_tmp6227:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_base_tmp6228:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Lwin_base_tmp6229:
	vpbroadcastd	32(%r9,%rdx), %ymm0
.Lwin_base_tmp6230:
	vpmaddwd	%ymm3, %ymm12, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_base_tmp6231:
	vpmaddwd	%ymm3, %ymm11, %ymm2
.Lwin_base_tmp6232:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_base_tmp6233:
	vbroadcastss	60(%r9,%rdx), %ymm2
.Lwin_base_tmp6234:
.Lwin_base_tmp6235:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_base_tmp6236:
	vfmadd231ps	%ymm1, %ymm2, %ymm15
.Lwin_base_tmp6237:
	vmovaps	256(%rsp), %ymm1
.Lwin_base_tmp6238:
.Lwin_base_tmp6239:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_base_tmp6240:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Lwin_base_tmp6241:
	addq	$64, %rdx
	addl	$-1, %r11d
	jne	.Lwin_base_BB72_2
.Lwin_base_tmp6242:
.Lwin_base_BB72_3:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, (%rax)
.Lwin_base_tmp6243:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	32(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Lwin_base_tmp6244:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	64(%rax), %ymm13, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Lwin_base_tmp6245:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	96(%rax), %ymm7, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Lwin_base_tmp6246:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	128(%rax), %ymm6, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Lwin_base_tmp6247:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Lwin_base_tmp6248:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	192(%rax), %ymm15, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Lwin_base_tmp6249:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Lwin_base_tmp6250:
	vmovaps	160(%rbp), %xmm6
.Lwin_base_tmp6251:
	vmovaps	176(%rbp), %xmm7
.Lwin_base_tmp6252:
	vmovaps	192(%rbp), %xmm8
.Lwin_base_tmp6253:
	vmovaps	208(%rbp), %xmm9
.Lwin_base_tmp6254:
	vmovaps	224(%rbp), %xmm10
	vmovaps	240(%rbp), %xmm11
	vmovaps	256(%rbp), %xmm12
	vmovaps	272(%rbp), %xmm13
.Lwin_base_tmp6255:
	vmovaps	288(%rbp), %xmm14
	vmovaps	304(%rbp), %xmm15
.Lwin_base_tmp6256:
	leaq	320(%rbp), %rsp
	popq	%rdi
	popq	%rsi
	popq	%rbp
	vzeroupper
.Lwin_base_tmp6257:
	retq
.Lwin_base_tmp6258:
.Lwin_base_func_end72:
	.p2align 5
.Lwin_base_CPI72_1:
	.long	0xcb400000
	.p2align 5
.Lwin_base_CPI72_2:
	.short	1
	.p2align 6
	.globl win_each
win_each:
.Lwin_each_func_begin72:
	pushq	%rbp
	pushq	%rsi
	pushq	%rdi
	subq	$416, %rsp
	leaq	128(%rsp), %rbp
	vmovdqa	%xmm15, 272(%rbp)
	vmovaps	%xmm14, 256(%rbp)
	vmovdqa	%xmm13, 240(%rbp)
	vmovaps	%xmm12, 224(%rbp)
	vmovdqa	%xmm11, 208(%rbp)
	vmovdqa	%xmm10, 192(%rbp)
	vmovaps	%xmm9, 176(%rbp)
	vmovaps	%xmm8, 160(%rbp)
	vmovaps	%xmm7, 144(%rbp)
	vmovaps	%xmm6, 128(%rbp)
	andq	$-32, %rsp
.Lwin_each_tmp5879:
	movq	368(%rbp), %rax
	movq	360(%rbp), %r10
	movl	352(%rbp), %r11d
.Lwin_each_tmp5880:
	vxorps	%xmm1, %xmm1, %xmm1
.Lwin_each_tmp5881:
	vxorps	%xmm7, %xmm7, %xmm7
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, (%rsp)
	vxorps	%xmm14, %xmm14, %xmm14
	vxorps	%xmm6, %xmm6, %xmm6
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
.Lwin_each_tmp5882:
	subl	%r9d, %r11d
	jle	.Lwin_each_BB72_3
.Lwin_each_tmp5883:
	shlq	$8, %r8
.Lwin_each_tmp5884:
	movslq	%r9d, %r9
.Lwin_each_tmp5885:
	movq	%r9, %rsi
	shlq	$9, %rsi
	addq	%rsi, %rcx
.Lwin_each_tmp5886:
	addq	$480, %rcx
	shlq	$6, %r9
	addq	%r8, %r9
	movq	(%rdx), %r8
	addq	%r9, %r8
	movq	8(%rdx), %rsi
	addq	%r9, %rsi
	movq	16(%rdx), %rdi
	addq	%r9, %rdi
	addq	24(%rdx), %r9
	xorl	%edx, %edx
.Lwin_each_tmp5887:
	vmovaps	%ymm0, (%rsp)
.Lwin_each_tmp5888:
	.p2align	4
.Lwin_each_BB72_2:
	vmovaps	%ymm6, 32(%rsp)
.Lwin_each_tmp5889:
	vmovaps	%ymm9, 64(%rsp)
.Lwin_each_tmp5890:
	vmovaps	%ymm8, 96(%rsp)
.Lwin_each_tmp5891:
	vmovaps	%ymm4, 128(%rsp)
.Lwin_each_tmp5892:
	vmovaps	%ymm14, 160(%rsp)
.Lwin_each_tmp5893:
	vmovaps	%ymm7, 192(%rsp)
.Lwin_each_tmp5894:
	vmovaps	%ymm1, 224(%rsp)
.Lwin_each_tmp5895:
	vpbroadcastd	(%r8,%rdx), %ymm0
.Lwin_each_tmp5896:
	vmovdqa	-480(%rcx,%rdx,8), %ymm1
	vmovdqa	-448(%rcx,%rdx,8), %ymm8
.Lwin_each_tmp5897:
	vmovdqa	-416(%rcx,%rdx,8), %ymm11
.Lwin_each_tmp5898:
	vmovdqa	-384(%rcx,%rdx,8), %ymm10
.Lwin_each_tmp5899:
	vpmaddubsw	%ymm0, %ymm1, %ymm9
.Lwin_each_tmp5900:
	vpmaddubsw	%ymm0, %ymm8, %ymm12
.Lwin_each_tmp5901:
.Lwin_each_tmp5902:
.Lwin_each_tmp5903:
	vpbroadcastd	(%rsi,%rdx), %ymm0
.Lwin_each_tmp5904:
	vpmaddubsw	%ymm0, %ymm1, %ymm14
.Lwin_each_tmp5905:
	vpmaddubsw	%ymm0, %ymm8, %ymm15
.Lwin_each_tmp5906:
.Lwin_each_tmp5907:
.Lwin_each_tmp5908:
	vpbroadcastd	(%rdi,%rdx), %ymm0
.Lwin_each_tmp5909:
	vpmaddubsw	%ymm0, %ymm1, %ymm13
.Lwin_each_tmp5910:
	vpmaddubsw	%ymm0, %ymm8, %ymm3
.Lwin_each_tmp5911:
.Lwin_each_tmp5912:
.Lwin_each_tmp5913:
	vpbroadcastd	(%r9,%rdx), %ymm0
.Lwin_each_tmp5914:
	vpmaddubsw	%ymm0, %ymm1, %ymm2
.Lwin_each_tmp5915:
	vpmaddubsw	%ymm0, %ymm8, %ymm1
.Lwin_each_tmp5916:
.Lwin_each_tmp5917:
.Lwin_each_tmp5918:
	vpbroadcastd	4(%r8,%rdx), %ymm8
.Lwin_each_tmp5919:
	vpmaddubsw	%ymm8, %ymm11, %ymm0
.Lwin_each_tmp5920:
	vpaddw	%ymm0, %ymm9, %ymm0
.Lwin_each_tmp5921:
	vpmaddubsw	%ymm8, %ymm10, %ymm8
.Lwin_each_tmp5922:
	vpaddw	%ymm12, %ymm8, %ymm8
.Lwin_each_tmp5923:
.Lwin_each_tmp5924:
.Lwin_each_tmp5925:
	vpbroadcastd	4(%rsi,%rdx), %ymm12
.Lwin_each_tmp5926:
	vpmaddubsw	%ymm12, %ymm11, %ymm9
	vpaddw	%ymm14, %ymm9, %ymm9
.Lwin_each_tmp5927:
	vpmaddubsw	%ymm12, %ymm10, %ymm12
.Lwin_each_tmp5928:
	vpaddw	%ymm15, %ymm12, %ymm12
.Lwin_each_tmp5929:
.Lwin_each_tmp5930:
.Lwin_each_tmp5931:
	vpbroadcastd	4(%rdi,%rdx), %ymm14
.Lwin_each_tmp5932:
	vpmaddubsw	%ymm14, %ymm11, %ymm15
	vpaddw	%ymm13, %ymm15, %ymm13
.Lwin_each_tmp5933:
	vpmaddubsw	%ymm14, %ymm10, %ymm14
.Lwin_each_tmp5934:
	vpaddw	%ymm3, %ymm14, %ymm14
.Lwin_each_tmp5935:
.Lwin_each_tmp5936:
.Lwin_each_tmp5937:
	vpbroadcastd	4(%r9,%rdx), %ymm3
.Lwin_each_tmp5938:
	vpmaddubsw	%ymm3, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm11, %ymm11
.Lwin_each_tmp5939:
	vpmaddubsw	%ymm3, %ymm10, %ymm2
	vpaddw	%ymm1, %ymm2, %ymm10
.Lwin_each_tmp5940:
.Lwin_each_tmp5941:
.Lwin_each_tmp5942:
	vmovdqa	-352(%rcx,%rdx,8), %ymm1
	vmovdqa	-320(%rcx,%rdx,8), %ymm2
.Lwin_each_tmp5943:
	vpbroadcastd	8(%r8,%rdx), %ymm3
.Lwin_each_tmp5944:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm0, %ymm15, %ymm0
.Lwin_each_tmp5945:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp5946:
	vpaddw	%ymm3, %ymm8, %ymm8
.Lwin_each_tmp5947:
.Lwin_each_tmp5948:
.Lwin_each_tmp5949:
	vpbroadcastd	8(%rsi,%rdx), %ymm3
.Lwin_each_tmp5950:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm9, %ymm15, %ymm9
.Lwin_each_tmp5951:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp5952:
	vpaddw	%ymm3, %ymm12, %ymm12
.Lwin_each_tmp5953:
.Lwin_each_tmp5954:
.Lwin_each_tmp5955:
	vpbroadcastd	8(%rdi,%rdx), %ymm3
.Lwin_each_tmp5956:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm13, %ymm15, %ymm13
.Lwin_each_tmp5957:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp5958:
	vpaddw	%ymm3, %ymm14, %ymm14
.Lwin_each_tmp5959:
.Lwin_each_tmp5960:
.Lwin_each_tmp5961:
	vpbroadcastd	8(%r9,%rdx), %ymm3
.Lwin_each_tmp5962:
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm1, %ymm11, %ymm11
.Lwin_each_tmp5963:
	vpmaddubsw	%ymm3, %ymm2, %ymm1
	vpaddw	%ymm1, %ymm10, %ymm10
.Lwin_each_tmp5964:
.Lwin_each_tmp5965:
.Lwin_each_tmp5966:
	vmovdqa	-288(%rcx,%rdx,8), %ymm1
	vmovdqa	-256(%rcx,%rdx,8), %ymm2
.Lwin_each_tmp5967:
	vpbroadcastd	12(%r8,%rdx), %ymm3
.Lwin_each_tmp5968:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm0, %ymm15, %ymm0
.Lwin_each_tmp5969:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp5970:
	vpaddw	%ymm3, %ymm8, %ymm8
.Lwin_each_tmp5971:
.Lwin_each_tmp5972:
.Lwin_each_tmp5973:
	vpbroadcastd	12(%rsi,%rdx), %ymm3
.Lwin_each_tmp5974:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm9, %ymm15, %ymm9
.Lwin_each_tmp5975:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp5976:
	vpaddw	%ymm3, %ymm12, %ymm12
.Lwin_each_tmp5977:
.Lwin_each_tmp5978:
.Lwin_each_tmp5979:
	vpbroadcastd	12(%rdi,%rdx), %ymm3
.Lwin_each_tmp5980:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm13, %ymm15, %ymm13
.Lwin_each_tmp5981:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp5982:
	vpaddw	%ymm3, %ymm14, %ymm14
.Lwin_each_tmp5983:
.Lwin_each_tmp5984:
.Lwin_each_tmp5985:
	vpbroadcastd	12(%r9,%rdx), %ymm3
.Lwin_each_tmp5986:
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm1, %ymm11, %ymm11
.Lwin_each_tmp5987:
	vpmaddubsw	%ymm3, %ymm2, %ymm1
	vpaddw	%ymm1, %ymm10, %ymm10
.Lwin_each_tmp5988:
.Lwin_each_tmp5989:
.Lwin_each_tmp5990:
	vmovdqa	-224(%rcx,%rdx,8), %ymm1
	vmovdqa	-192(%rcx,%rdx,8), %ymm2
.Lwin_each_tmp5991:
	vpbroadcastd	16(%r8,%rdx), %ymm3
.Lwin_each_tmp5992:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm0, %ymm15, %ymm0
.Lwin_each_tmp5993:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp5994:
	vpaddw	%ymm3, %ymm8, %ymm8
.Lwin_each_tmp5995:
.Lwin_each_tmp5996:
.Lwin_each_tmp5997:
	vpbroadcastd	16(%rsi,%rdx), %ymm3
.Lwin_each_tmp5998:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm9, %ymm15, %ymm9
.Lwin_each_tmp5999:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp6000:
	vpaddw	%ymm3, %ymm12, %ymm12
.Lwin_each_tmp6001:
.Lwin_each_tmp6002:
.Lwin_each_tmp6003:
	vpbroadcastd	16(%rdi,%rdx), %ymm3
.Lwin_each_tmp6004:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm13, %ymm15, %ymm13
.Lwin_each_tmp6005:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp6006:
	vpaddw	%ymm3, %ymm14, %ymm14
.Lwin_each_tmp6007:
.Lwin_each_tmp6008:
.Lwin_each_tmp6009:
	vpbroadcastd	16(%r9,%rdx), %ymm3
.Lwin_each_tmp6010:
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm1, %ymm11, %ymm11
.Lwin_each_tmp6011:
	vpmaddubsw	%ymm3, %ymm2, %ymm1
	vpaddw	%ymm1, %ymm10, %ymm10
.Lwin_each_tmp6012:
.Lwin_each_tmp6013:
.Lwin_each_tmp6014:
	vmovdqa	-160(%rcx,%rdx,8), %ymm4
	vmovdqa	-128(%rcx,%rdx,8), %ymm5
.Lwin_each_tmp6015:
	vpbroadcastd	20(%r8,%rdx), %ymm1
.Lwin_each_tmp6016:
	vpmaddubsw	%ymm1, %ymm4, %ymm2
	vpaddw	%ymm0, %ymm2, %ymm15
.Lwin_each_tmp6017:
	vpmaddubsw	%ymm1, %ymm5, %ymm0
	vpaddw	%ymm0, %ymm8, %ymm1
.Lwin_each_tmp6018:
.Lwin_each_tmp6019:
.Lwin_each_tmp6020:
	vpbroadcastd	20(%rsi,%rdx), %ymm0
.Lwin_each_tmp6021:
	vpmaddubsw	%ymm0, %ymm4, %ymm2
	vpaddw	%ymm2, %ymm9, %ymm2
.Lwin_each_tmp6022:
	vpmaddubsw	%ymm0, %ymm5, %ymm0
.Lwin_each_tmp6023:
	vpaddw	%ymm0, %ymm12, %ymm12
.Lwin_each_tmp6024:
.Lwin_each_tmp6025:
.Lwin_each_tmp6026:
	vpbroadcastd	20(%rdi,%rdx), %ymm0
.Lwin_each_tmp6027:
	vpmaddubsw	%ymm0, %ymm4, %ymm3
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_each_tmp6028:
	vpmaddubsw	%ymm0, %ymm5, %ymm0
.Lwin_each_tmp6029:
	vpaddw	%ymm0, %ymm14, %ymm3
.Lwin_each_tmp6030:
.Lwin_each_tmp6031:
.Lwin_each_tmp6032:
	vpbroadcastd	20(%r9,%rdx), %ymm8
.Lwin_each_tmp6033:
	vpmaddubsw	%ymm8, %ymm4, %ymm0
	vpaddw	%ymm0, %ymm11, %ymm0
.Lwin_each_tmp6034:
	vpmaddubsw	%ymm8, %ymm5, %ymm4
	vpaddw	%ymm4, %ymm10, %ymm11
.Lwin_each_tmp6035:
.Lwin_each_tmp6036:
.Lwin_each_tmp6037:
	vmovdqa	-96(%rcx,%rdx,8), %ymm4
	vmovdqa	-64(%rcx,%rdx,8), %ymm5
.Lwin_each_tmp6038:
	vpbroadcastd	24(%r8,%rdx), %ymm9
.Lwin_each_tmp6039:
	vpmaddubsw	%ymm9, %ymm4, %ymm8
	vpaddw	%ymm15, %ymm8, %ymm8
.Lwin_each_tmp6040:
	vpmaddubsw	%ymm9, %ymm5, %ymm9
.Lwin_each_tmp6041:
	vpaddw	%ymm1, %ymm9, %ymm9
.Lwin_each_tmp6042:
.Lwin_each_tmp6043:
.Lwin_each_tmp6044:
	vpbroadcastd	24(%rsi,%rdx), %ymm1
.Lwin_each_tmp6045:
	vpmaddubsw	%ymm1, %ymm4, %ymm10
	vpaddw	%ymm2, %ymm10, %ymm14
.Lwin_each_tmp6046:
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Lwin_each_tmp6047:
	vpaddw	%ymm1, %ymm12, %ymm10
.Lwin_each_tmp6048:
.Lwin_each_tmp6049:
.Lwin_each_tmp6050:
	vpbroadcastd	24(%rdi,%rdx), %ymm1
.Lwin_each_tmp6051:
	vpmaddubsw	%ymm1, %ymm4, %ymm2
	vpaddw	%ymm2, %ymm13, %ymm12
.Lwin_each_tmp6052:
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Lwin_each_tmp6053:
	vpaddw	%ymm3, %ymm1, %ymm13
.Lwin_each_tmp6054:
	vpbroadcastd	24(%r9,%rdx), %ymm1
.Lwin_each_tmp6055:
.Lwin_each_tmp6056:
	vpmaddubsw	%ymm1, %ymm4, %ymm2
	vpaddw	%ymm0, %ymm2, %ymm0
.Lwin_each_tmp6057:
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Lwin_each_tmp6058:
	vpaddw	%ymm1, %ymm11, %ymm11
.Lwin_each_tmp6059:
	vmovdqa	-32(%rcx,%rdx,8), %ymm1
.Lwin_each_tmp6060:
	vpbroadcastd	28(%r8,%rdx), %ymm3
.Lwin_each_tmp6061:
	vmovdqa	(%rcx,%rdx,8), %ymm2
.Lwin_each_tmp6062:
	vpmaddubsw	%ymm3, %ymm1, %ymm4
	vpaddw	%ymm4, %ymm8, %ymm8
.Lwin_each_tmp6063:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp6064:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_each_tmp6065:
	vpbroadcastd	28(%rsi,%rdx), %ymm3
.Lwin_each_tmp6066:
	vpmaddubsw	%ymm3, %ymm1, %ymm4
	vpaddw	%ymm4, %ymm14, %ymm6
.Lwin_each_tmp6067:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lwin_each_tmp6068:
	vpbroadcastd	28(%rdi,%rdx), %ymm4
.Lwin_each_tmp6069:
	vpaddw	%ymm3, %ymm10, %ymm15
.Lwin_each_tmp6070:
	vpmaddubsw	%ymm4, %ymm1, %ymm3
	vpaddw	%ymm3, %ymm12, %ymm12
.Lwin_each_tmp6071:
.Lwin_each_tmp6072:
	vpmaddubsw	%ymm4, %ymm2, %ymm3
	vmovaps	128(%rsp), %ymm4
.Lwin_each_tmp6073:
	vmovaps	160(%rsp), %ymm14
	vpaddw	%ymm3, %ymm13, %ymm13
	vpbroadcastd	28(%r9,%rdx), %ymm3
.Lwin_each_tmp6074:
.Lwin_each_tmp6075:
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm0, %ymm1, %ymm10
	vpmaddubsw	%ymm3, %ymm2, %ymm0
	vmovaps	192(%rsp), %ymm7
.Lwin_each_tmp6076:
	vpaddw	%ymm0, %ymm11, %ymm11
.Lwin_each_tmp6077:
	vpbroadcastd	32(%r8,%rdx), %ymm0
.Lwin_each_tmp6078:
.Lwin_each_tmp6079:
.Lwin_each_tmp6080:
.Lwin_each_tmp6081:
.Lwin_each_tmp6082:
.Lwin_each_tmp6083:
.Lwin_each_tmp6084:
.Lwin_each_tmp6085:
.Lwin_each_tmp6086:
	vpbroadcastw	.Lwin_each_CPI72_2(%rip), %ymm3
.Lwin_each_tmp6087:
	vpmaddwd	%ymm3, %ymm8, %ymm1
	vmovaps	96(%rsp), %ymm8
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_each_tmp6088:
	vpmaddwd	%ymm3, %ymm9, %ymm2
	vmovaps	64(%rsp), %ymm9
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_each_tmp6089:
.Lwin_each_tmp6090:
	vbroadcastss	60(%r8,%rdx), %ymm2
.Lwin_each_tmp6091:
	vbroadcastss	.Lwin_each_CPI72_1(%rip), %ymm5
.Lwin_each_tmp6092:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_each_tmp6093:
	vfmadd231ps	%ymm1, %ymm2, %ymm9
.Lwin_each_tmp6094:
.Lwin_each_tmp6095:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_each_tmp6096:
	vfmadd231ps	%ymm0, %ymm2, %ymm8
.Lwin_each_tmp6097:
	vpbroadcastd	32(%rsi,%rdx), %ymm0
.Lwin_each_tmp6098:
	vpmaddwd	%ymm3, %ymm6, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_each_tmp6099:
	vpmaddwd	%ymm3, %ymm15, %ymm2
.Lwin_each_tmp6100:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_each_tmp6101:
	vbroadcastss	60(%rsi,%rdx), %ymm2
.Lwin_each_tmp6102:
.Lwin_each_tmp6103:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_each_tmp6104:
	vmovaps	32(%rsp), %ymm6
	vfmadd231ps	%ymm1, %ymm2, %ymm6
.Lwin_each_tmp6105:
.Lwin_each_tmp6106:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_each_tmp6107:
	vfmadd231ps	%ymm0, %ymm2, %ymm14
.Lwin_each_tmp6108:
	vpbroadcastd	32(%rdi,%rdx), %ymm0
.Lwin_each_tmp6109:
	vpmaddwd	%ymm3, %ymm12, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_each_tmp6110:
	vpmaddwd	%ymm3, %ymm13, %ymm2
.Lwin_each_tmp6111:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_each_tmp6112:
.Lwin_each_tmp6113:
	vbroadcastss	60(%rdi,%rdx), %ymm2
.Lwin_each_tmp6114:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_each_tmp6115:
	vmovaps	(%rsp), %ymm12
	vfmadd231ps	%ymm1, %ymm2, %ymm12
.Lwin_each_tmp6116:
	vmovaps	%ymm12, (%rsp)
.Lwin_each_tmp6117:
.Lwin_each_tmp6118:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_each_tmp6119:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Lwin_each_tmp6120:
	vpbroadcastd	32(%r9,%rdx), %ymm0
.Lwin_each_tmp6121:
	vpmaddwd	%ymm3, %ymm10, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_each_tmp6122:
	vpmaddwd	%ymm3, %ymm11, %ymm2
.Lwin_each_tmp6123:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_each_tmp6124:
	vbroadcastss	60(%r9,%rdx), %ymm2
.Lwin_each_tmp6125:
.Lwin_each_tmp6126:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_each_tmp6127:
	vfmadd231ps	%ymm1, %ymm2, %ymm7
.Lwin_each_tmp6128:
	vmovaps	224(%rsp), %ymm1
.Lwin_each_tmp6129:
.Lwin_each_tmp6130:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_each_tmp6131:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Lwin_each_tmp6132:
	addq	$64, %rdx
	addl	$-1, %r11d
	jne	.Lwin_each_BB72_2
.Lwin_each_tmp6133:
.Lwin_each_BB72_3:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, (%rax)
.Lwin_each_tmp6134:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	32(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Lwin_each_tmp6135:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	64(%rax), %ymm6, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Lwin_each_tmp6136:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	96(%rax), %ymm14, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Lwin_each_tmp6137:
	vmovaps	(%r10), %ymm0
	vmovaps	(%rsp), %ymm2
	vfmadd213ps	128(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Lwin_each_tmp6138:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Lwin_each_tmp6139:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	192(%rax), %ymm7, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Lwin_each_tmp6140:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Lwin_each_tmp6141:
	vmovaps	128(%rbp), %xmm6
.Lwin_each_tmp6142:
	vmovaps	144(%rbp), %xmm7
.Lwin_each_tmp6143:
	vmovaps	160(%rbp), %xmm8
.Lwin_each_tmp6144:
	vmovaps	176(%rbp), %xmm9
.Lwin_each_tmp6145:
	vmovaps	192(%rbp), %xmm10
	vmovaps	208(%rbp), %xmm11
	vmovaps	224(%rbp), %xmm12
	vmovaps	240(%rbp), %xmm13
	vmovaps	256(%rbp), %xmm14
.Lwin_each_tmp6146:
	vmovaps	272(%rbp), %xmm15
.Lwin_each_tmp6147:
	leaq	288(%rbp), %rsp
.Lwin_each_tmp6148:
	popq	%rdi
	popq	%rsi
	popq	%rbp
	vzeroupper
.Lwin_each_tmp6149:
	retq
.Lwin_each_tmp6150:
.Lwin_each_func_end72:
	.p2align 5
.Lwin_each_CPI72_1:
	.long	0xcb400000
	.p2align 5
.Lwin_each_CPI72_2:
	.short	1
