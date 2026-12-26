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
	.globl gcc_nopin
gcc_nopin:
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
	subq	$1920, %rsp
	movq	(%rsi), %rdi
	movq	16(%rbp), %r10
	movq	8(%rsi), %rsi
	movq	16(%rax), %rcx
	movq	24(%rax), %r13
	cmpl	%r8d, %ebx
	jge	.Lgcc_nopin_262
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm6, %xmm6, %xmm6
	vbroadcastss	.Lgcc_nopin_C16(%rip), %ymm15
	vmovaps	%ymm6, 1664(%rsp)
	leaq	(%r12,%rdx,4), %rax
	addq	%r12, %r8
	salq	$6, %rax
	salq	$9, %r8
	vmovaps	%ymm6, 1696(%rsp)
	addq	%rax, %rdi
	addq	%rax, %rsi
	addq	%rax, %rcx
	addq	%r11, %r8
	vmovaps	%ymm6, 1728(%rsp)
	leaq	0(%r13,%rax), %rdx
	movq	%r12, %rax
	vmovaps	%ymm6, 1760(%rsp)
	salq	$9, %rax
	vmovaps	%ymm6, 1792(%rsp)
	addq	%r11, %rax
	movl	$1, %r11d
	vmovaps	%ymm6, 1824(%rsp)
	vmovd	%r11d, %xmm14
	vmovaps	%ymm6, 1856(%rsp)
	vpbroadcastw	%xmm14, %ymm14
	vmovaps	%ymm6, 1888(%rsp)
	.p2align 4,,10
	.p2align 3
.Lgcc_nopin_261:
	vmovdqa	(%rax), %ymm2
	vmovdqa	32(%rax), %ymm1
	addq	$64, %rdi
	addq	$512, %rax
	vpbroadcastd	(%rsi), %ymm3
	addq	$64, %rcx
	addq	$64, %rsi
	addq	$64, %rdx
	vpbroadcastd	-64(%rdi), %ymm0
	vpmaddubsw	%ymm3, %ymm2, %ymm4
	vpmaddubsw	%ymm3, %ymm1, %ymm3
	vmovdqa	%ymm3, %ymm10
	vpbroadcastd	-64(%rcx), %ymm3
	vmovdqa	%ymm4, %ymm6
	vpmaddubsw	%ymm0, %ymm2, %ymm7
	vpmaddubsw	%ymm0, %ymm1, %ymm0
	vpmaddubsw	%ymm3, %ymm2, %ymm4
	vpmaddubsw	%ymm3, %ymm1, %ymm3
	vmovdqa	%ymm3, %ymm13
	vpbroadcastd	-64(%rdx), %ymm3
	vpmaddubsw	%ymm3, %ymm2, %ymm2
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vmovdqa	%ymm6, 1632(%rsp)
	vpbroadcastd	-60(%rdi), %ymm3
	vmovdqa	%ymm4, %ymm6
	vmovdqa	%ymm2, %ymm12
	vmovdqa	-448(%rax), %ymm2
	vmovdqa	%ymm6, 1600(%rsp)
	vmovdqa	%ymm1, %ymm6
	vmovdqa	-416(%rax), %ymm1
	vpmaddubsw	%ymm3, %ymm2, %ymm5
	vmovdqa	%ymm6, 1568(%rsp)
	vpmaddubsw	%ymm3, %ymm1, %ymm4
	vpbroadcastd	-60(%rsi), %ymm3
	vmovdqa	%ymm5, 1536(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm6
	vpbroadcastd	-60(%rcx), %ymm3
	vmovdqa	%ymm4, 1504(%rsp)
	vmovdqa	%ymm8, 1472(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm5
	vpmaddubsw	%ymm3, %ymm1, %ymm4
	vpbroadcastd	-60(%rdx), %ymm3
	vmovdqa	%ymm6, 1440(%rsp)
	vmovdqa	%ymm4, 1376(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm2
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpbroadcastd	-56(%rdi), %ymm3
	vmovdqa	%ymm5, 1408(%rsp)
	vmovdqa	%ymm2, 1344(%rsp)
	vmovdqa	-384(%rax), %ymm2
	vmovdqa	%ymm1, 1312(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm1
	vmovdqa	%ymm1, 1280(%rsp)
	vmovdqa	-352(%rax), %ymm1
	vpmaddubsw	%ymm3, %ymm1, %ymm3
	vmovdqa	%ymm3, 1248(%rsp)
	vpbroadcastd	-56(%rsi), %ymm3
	vpmaddubsw	%ymm3, %ymm2, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm4
	vpbroadcastd	-56(%rcx), %ymm3
	vmovdqa	%ymm8, 1216(%rsp)
	vmovdqa	%ymm4, 1184(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
	vmovdqa	%ymm8, 1152(%rsp)
	vmovdqa	%ymm3, 1120(%rsp)
	vpbroadcastd	-56(%rdx), %ymm3
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpmaddubsw	%ymm3, %ymm2, %ymm5
	vpbroadcastd	-52(%rdi), %ymm3
	vmovdqa	-320(%rax), %ymm2
	vmovdqa	%ymm1, 1056(%rsp)
	vmovdqa	-288(%rax), %ymm1
	vmovdqa	%ymm5, 1088(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm4
	vmovdqa	%ymm4, 1024(%rsp)
	vpmaddubsw	%ymm3, %ymm1, %ymm9
	vpbroadcastd	-52(%rsi), %ymm3
	vmovdqa	%ymm9, 992(%rsp)
	vpmaddubsw	%ymm3, %ymm1, %ymm8
	vpmaddubsw	%ymm3, %ymm2, %ymm9
	vpbroadcastd	-52(%rcx), %ymm3
	vmovdqa	%ymm9, 960(%rsp)
	vmovdqa	%ymm8, 928(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm4
	vpmaddubsw	%ymm3, %ymm1, %ymm3
	vmovdqa	%ymm3, 864(%rsp)
	vpbroadcastd	-52(%rdx), %ymm3
	vmovdqa	%ymm4, 896(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm2
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpbroadcastd	-48(%rdi), %ymm3
	vmovdqa	%ymm2, 832(%rsp)
	vmovdqa	-256(%rax), %ymm2
	vmovdqa	%ymm1, 800(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm1
	vmovdqa	%ymm1, %ymm9
	vmovdqa	-224(%rax), %ymm1
	vpmaddubsw	%ymm3, %ymm1, %ymm8
	vpbroadcastd	-48(%rsi), %ymm3
	vmovdqa	%ymm8, 768(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm6
	vpmaddubsw	%ymm3, %ymm1, %ymm5
	vpbroadcastd	-48(%rcx), %ymm3
	vmovdqa	%ymm6, 736(%rsp)
	vpbroadcastd	-44(%rdi), %ymm6
	vmovdqa	%ymm5, 704(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm4
	vpmaddubsw	%ymm3, %ymm1, %ymm3
	vmovdqa	%ymm3, 640(%rsp)
	vpbroadcastd	-48(%rdx), %ymm3
	vmovdqa	%ymm4, 672(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm2
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vmovdqa	%ymm1, 576(%rsp)
	vmovdqa	%ymm2, 608(%rsp)
	vmovdqa	-192(%rax), %ymm2
	vpbroadcastd	-44(%rsi), %ymm3
	vpmaddubsw	%ymm6, %ymm2, %ymm1
	vpmaddubsw	%ymm3, %ymm2, %ymm8
	vmovdqa	%ymm1, 544(%rsp)
	vmovdqa	-160(%rax), %ymm1
	vmovdqa	%ymm8, 512(%rsp)
	vpmaddubsw	%ymm3, %ymm1, %ymm5
	vpbroadcastd	-44(%rcx), %ymm3
	vpmaddubsw	%ymm6, %ymm1, %ymm6
	vmovdqa	%ymm5, 480(%rsp)
	vpmaddubsw	%ymm3, %ymm2, %ymm4
	vpmaddubsw	%ymm3, %ymm1, %ymm8
	vpbroadcastd	-44(%rdx), %ymm3
	vmovdqa	%ymm4, 448(%rsp)
	vpbroadcastd	-40(%rsi), %ymm4
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpmaddubsw	%ymm3, %ymm2, %ymm2
	vmovdqa	-128(%rax), %ymm3
	vmovdqa	%ymm8, 416(%rsp)
	vmovdqa	%ymm1, 352(%rsp)
	vpbroadcastd	-40(%rdi), %ymm1
	vmovdqa	%ymm2, 384(%rsp)
	vpmaddubsw	%ymm4, %ymm3, %ymm5
	vmovdqa	%ymm5, 288(%rsp)
	vpmaddubsw	%ymm1, %ymm3, %ymm2
	vmovdqa	%ymm2, 320(%rsp)
	vmovdqa	-96(%rax), %ymm2
	vpmaddubsw	%ymm4, %ymm2, %ymm4
	vpmaddubsw	%ymm1, %ymm2, %ymm1
	vmovdqa	%ymm4, 256(%rsp)
	vpbroadcastd	-40(%rcx), %ymm4
	vpmaddubsw	%ymm4, %ymm3, %ymm8
	vpmaddubsw	%ymm4, %ymm2, %ymm5
	vpbroadcastd	-40(%rdx), %ymm4
	vmovdqa	%ymm5, 192(%rsp)
	vpbroadcastd	-36(%rdi), %ymm5
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpmaddubsw	%ymm4, %ymm2, %ymm2
	vmovdqa	%ymm8, 224(%rsp)
	vmovdqa	%ymm3, 160(%rsp)
	vmovdqa	-64(%rax), %ymm3
	vmovdqa	%ymm2, 128(%rsp)
	vmovdqa	-32(%rax), %ymm2
	vpmaddubsw	%ymm5, %ymm3, %ymm4
	vmovdqa	%ymm4, 96(%rsp)
	vpbroadcastd	-36(%rsi), %ymm4
	vpmaddubsw	%ymm5, %ymm2, %ymm5
	vpaddw	%ymm5, %ymm1, %ymm1
	vpmaddubsw	%ymm4, %ymm3, %ymm8
	vpmaddubsw	%ymm4, %ymm2, %ymm4
	vmovdqa	%ymm8, 64(%rsp)
	vpbroadcastd	-36(%rcx), %ymm8
	vpmaddubsw	%ymm8, %ymm3, %ymm11
	vmovdqa	%ymm11, 32(%rsp)
	vpmaddubsw	%ymm8, %ymm2, %ymm11
	vpbroadcastd	-36(%rdx), %ymm8
	vpaddw	1504(%rsp), %ymm0, %ymm0
	vpaddw	256(%rsp), %ymm4, %ymm4
	vpbroadcastd	-32(%rsi), %ymm5
	vpmaddubsw	%ymm8, %ymm3, %ymm3
	vpmaddubsw	%ymm8, %ymm2, %ymm8
	vmovdqa	%ymm3, (%rsp)
	vmovdqa	1024(%rsp), %ymm3
	vpaddw	1280(%rsp), %ymm3, %ymm2
	vpaddw	1536(%rsp), %ymm7, %ymm3
	vmovdqa	96(%rsp), %ymm7
	vpaddw	%ymm3, %ymm2, %ymm2
	vmovdqa	544(%rsp), %ymm3
	vpaddw	%ymm9, %ymm3, %ymm3
	vmovdqa	992(%rsp), %ymm9
	vpaddw	%ymm3, %ymm2, %ymm2
	vpaddw	320(%rsp), %ymm7, %ymm3
	vpbroadcastd	-32(%rdi), %ymm7
	vpaddw	%ymm3, %ymm2, %ymm2
	vpmaddwd	%ymm14, %ymm2, %ymm3
	vpaddw	1248(%rsp), %ymm9, %ymm2
	vmovdqa	960(%rsp), %ymm9
	vpaddd	%ymm7, %ymm3, %ymm3
	vpaddw	%ymm0, %ymm2, %ymm2
	vpaddw	768(%rsp), %ymm6, %ymm0
	vpaddw	1440(%rsp), %ymm10, %ymm6
	vmovdqa	896(%rsp), %ymm10
	vpaddw	%ymm0, %ymm2, %ymm2
	vpaddw	1216(%rsp), %ymm9, %ymm0
	vmovdqa	928(%rsp), %ymm9
	vpaddw	%ymm1, %ymm2, %ymm2
	vpmaddwd	%ymm14, %ymm2, %ymm2
	vpaddd	%ymm7, %ymm2, %ymm2
	vmovdqa	1472(%rsp), %ymm7
	vpaddw	1632(%rsp), %ymm7, %ymm1
	vmovdqa	512(%rsp), %ymm7
	vpaddw	%ymm1, %ymm0, %ymm0
	vpaddw	736(%rsp), %ymm7, %ymm1
	vpaddw	%ymm1, %ymm0, %ymm0
	vmovdqa	64(%rsp), %ymm1
	vaddps	%ymm3, %ymm15, %ymm3
	vpaddw	288(%rsp), %ymm1, %ymm1
	vpaddw	%ymm1, %ymm0, %ymm0
	vaddps	%ymm2, %ymm15, %ymm2
	vpmaddwd	%ymm14, %ymm0, %ymm1
	vpaddw	1184(%rsp), %ymm9, %ymm0
	vpaddd	%ymm5, %ymm1, %ymm1
	vpaddw	%ymm6, %ymm0, %ymm0
	vmovdqa	480(%rsp), %ymm6
	vpaddw	704(%rsp), %ymm6, %ymm6
	vpaddw	%ymm6, %ymm0, %ymm0
	vaddps	%ymm1, %ymm15, %ymm1
	vpaddw	%ymm4, %ymm0, %ymm0
	vmovdqa	1600(%rsp), %ymm4
	vpaddw	1408(%rsp), %ymm4, %ymm4
	vpmaddwd	%ymm14, %ymm0, %ymm0
	vpaddd	%ymm5, %ymm0, %ymm0
	vpaddw	1152(%rsp), %ymm10, %ymm5
	vmovdqa	448(%rsp), %ymm6
	vpaddw	1376(%rsp), %ymm13, %ymm7
	vmovdqa	32(%rsp), %ymm9
	vmovdqa	864(%rsp), %ymm10
	vpaddw	%ymm5, %ymm4, %ymm4
	vpaddw	672(%rsp), %ymm6, %ymm5
	vpaddw	1120(%rsp), %ymm10, %ymm6
	vmovdqa	416(%rsp), %ymm13
	vmovdqa	832(%rsp), %ymm10
	vpaddw	%ymm5, %ymm4, %ymm4
	vpaddw	224(%rsp), %ymm9, %ymm5
	vmovdqa	384(%rsp), %ymm9
	vpaddw	%ymm7, %ymm6, %ymm6
	vpaddw	640(%rsp), %ymm13, %ymm7
	vpaddw	128(%rsp), %ymm8, %ymm8
	vpaddw	%ymm5, %ymm4, %ymm4
	vpbroadcastd	-32(%rcx), %ymm5
	vpaddw	%ymm7, %ymm6, %ymm6
	vpmaddwd	%ymm14, %ymm4, %ymm4
	vpaddw	192(%rsp), %ymm11, %ymm7
	vpaddd	%ymm5, %ymm4, %ymm4
	vpaddw	%ymm7, %ymm6, %ymm6
	vaddps	%ymm0, %ymm15, %ymm0
	vpaddw	1344(%rsp), %ymm12, %ymm7
	vpmaddwd	%ymm14, %ymm6, %ymm6
	vmovdqa	1568(%rsp), %ymm12
	vpaddd	%ymm5, %ymm6, %ymm6
	vpaddw	1088(%rsp), %ymm10, %ymm5
	vmovdqa	800(%rsp), %ymm10
	vpaddw	%ymm7, %ymm5, %ymm5
	vaddps	%ymm4, %ymm15, %ymm4
	vpaddw	608(%rsp), %ymm9, %ymm7
	vmovdqa	(%rsp), %ymm9
	vpaddw	%ymm7, %ymm5, %ymm5
	vaddps	%ymm6, %ymm15, %ymm6
	vpaddw	160(%rsp), %ymm9, %ymm7
	vpaddw	1056(%rsp), %ymm10, %ymm9
	vpaddw	1312(%rsp), %ymm12, %ymm10
	vmovdqa	352(%rsp), %ymm12
	vpaddw	%ymm7, %ymm5, %ymm5
	vpbroadcastd	-32(%rdx), %ymm7
	vpaddw	%ymm10, %ymm9, %ymm9
	vpmaddwd	%ymm14, %ymm5, %ymm5
	vpaddw	576(%rsp), %ymm12, %ymm10
	vpaddd	%ymm7, %ymm5, %ymm5
	vpaddw	%ymm10, %ymm9, %ymm9
	vaddps	%ymm5, %ymm15, %ymm5
	vpaddw	%ymm8, %ymm9, %ymm9
	vpmaddwd	%ymm14, %ymm9, %ymm9
	vpaddd	%ymm7, %ymm9, %ymm9
	vbroadcastss	-4(%rdi), %ymm7
	vfmadd213ps	1856(%rsp), %ymm7, %ymm2
	vfmadd213ps	1888(%rsp), %ymm7, %ymm3
	vaddps	%ymm9, %ymm15, %ymm9
	vmovaps	%ymm2, 1856(%rsp)
	vbroadcastss	-4(%rsi), %ymm2
	vmovaps	%ymm3, 1888(%rsp)
	vfmadd213ps	1824(%rsp), %ymm2, %ymm1
	vfmadd213ps	1792(%rsp), %ymm2, %ymm0
	vmovaps	%ymm0, 1792(%rsp)
	vbroadcastss	-4(%rcx), %ymm0
	vfmadd213ps	1760(%rsp), %ymm0, %ymm4
	vfmadd213ps	1728(%rsp), %ymm0, %ymm6
	vbroadcastss	-4(%rdx), %ymm0
	vmovaps	%ymm1, 1824(%rsp)
	vfmadd213ps	1696(%rsp), %ymm0, %ymm5
	vfmadd213ps	1664(%rsp), %ymm0, %ymm9
	vmovaps	%ymm4, 1760(%rsp)
	vmovaps	%ymm6, 1728(%rsp)
	vmovaps	%ymm5, 1696(%rsp)
	vmovaps	%ymm9, 1664(%rsp)
	cmpq	%rax, %r8
	jne	.Lgcc_nopin_261
	vmovaps	%ymm3, %ymm0
.Lgcc_nopin_260:
	vmovaps	(%r10), %ymm6
	vfmadd132ps	(%r9), %ymm6, %ymm0
	vmovaps	32(%r10), %ymm7
	vmovaps	64(%r10), %ymm5
	vmovaps	96(%r10), %ymm6
	vmovaps	%ymm0, (%r10)
	vmovaps	1856(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm7, %ymm0
	vmovaps	128(%r10), %ymm7
	vmovaps	%ymm0, 32(%r10)
	vmovaps	1824(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm5, %ymm0
	vmovaps	160(%r10), %ymm5
	vmovaps	%ymm0, 64(%r10)
	vmovaps	1792(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm6, %ymm0
	vmovaps	192(%r10), %ymm6
	vmovaps	%ymm0, 96(%r10)
	vmovaps	1760(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm7, %ymm0
	vmovaps	224(%r10), %ymm7
	vmovaps	%ymm0, 128(%r10)
	vmovaps	1728(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm5, %ymm0
	vmovaps	%ymm0, 160(%r10)
	vmovaps	1696(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm6, %ymm0
	vmovaps	%ymm0, 192(%r10)
	vmovaps	1664(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm7, %ymm0
	vmovaps	%ymm0, 224(%r10)
	vzeroupper
	leaq	-24(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%rbp
	ret
.Lgcc_nopin_262:
	vxorps	%xmm5, %xmm5, %xmm5
	vmovaps	%ymm5, 1664(%rsp)
	vmovaps	%ymm5, %ymm0
	vmovaps	%ymm5, 1696(%rsp)
	vmovaps	%ymm5, 1728(%rsp)
	vmovaps	%ymm5, 1760(%rsp)
	vmovaps	%ymm5, 1792(%rsp)
	vmovaps	%ymm5, 1824(%rsp)
	vmovaps	%ymm5, 1856(%rsp)
	vmovaps	%ymm5, 1888(%rsp)
	jmp	.Lgcc_nopin_260
	.p2align 5
.Lgcc_nopin_C16:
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
	.globl clang_each
clang_each:
.Lclang_each_func_begin63:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$288, %rsp
.Lclang_each_tmp6367:
	movq	16(%rbp), %rax
.Lclang_each_tmp6368:
	vxorps	%xmm1, %xmm1, %xmm1
.Lclang_each_tmp6369:
	vxorps	%xmm7, %xmm7, %xmm7
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, (%rsp)
	vxorps	%xmm14, %xmm14, %xmm14
	vxorps	%xmm6, %xmm6, %xmm6
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
.Lclang_each_tmp6370:
	subl	%ecx, %r8d
.Lclang_each_tmp6371:
	jle	.Lclang_each_BB63_3
.Lclang_each_tmp6372:
	shlq	$8, %rdx
.Lclang_each_tmp6373:
	movslq	%ecx, %rcx
.Lclang_each_tmp6374:
	movq	%rcx, %r10
	shlq	$9, %r10
	addq	%r10, %rdi
.Lclang_each_tmp6375:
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
.Lclang_each_tmp6376:
	vmovaps	%ymm0, (%rsp)
.Lclang_each_tmp6377:
	.p2align	4
.Lclang_each_BB63_2:
	vmovaps	%ymm6, 32(%rsp)
.Lclang_each_tmp6378:
	vmovaps	%ymm9, 64(%rsp)
.Lclang_each_tmp6379:
	vmovaps	%ymm8, 96(%rsp)
.Lclang_each_tmp6380:
	vmovaps	%ymm4, 128(%rsp)
.Lclang_each_tmp6381:
	vmovaps	%ymm14, 160(%rsp)
.Lclang_each_tmp6382:
	vmovaps	%ymm7, 192(%rsp)
.Lclang_each_tmp6383:
	vmovaps	%ymm1, 224(%rsp)
.Lclang_each_tmp6384:
	vpbroadcastd	(%rdx,%rsi), %ymm0
.Lclang_each_tmp6385:
	vmovdqa	-480(%rdi,%rsi,8), %ymm1
	vmovdqa	-448(%rdi,%rsi,8), %ymm8
.Lclang_each_tmp6386:
	vmovdqa	-416(%rdi,%rsi,8), %ymm11
.Lclang_each_tmp6387:
	vmovdqa	-384(%rdi,%rsi,8), %ymm10
.Lclang_each_tmp6388:
	vpmaddubsw	%ymm0, %ymm1, %ymm9
.Lclang_each_tmp6389:
	vpmaddubsw	%ymm0, %ymm8, %ymm12
.Lclang_each_tmp6390:
.Lclang_each_tmp6391:
.Lclang_each_tmp6392:
	vpbroadcastd	(%r10,%rsi), %ymm0
.Lclang_each_tmp6393:
	vpmaddubsw	%ymm0, %ymm1, %ymm14
.Lclang_each_tmp6394:
	vpmaddubsw	%ymm0, %ymm8, %ymm15
.Lclang_each_tmp6395:
.Lclang_each_tmp6396:
.Lclang_each_tmp6397:
	vpbroadcastd	(%r11,%rsi), %ymm0
.Lclang_each_tmp6398:
	vpmaddubsw	%ymm0, %ymm1, %ymm13
.Lclang_each_tmp6399:
	vpmaddubsw	%ymm0, %ymm8, %ymm3
.Lclang_each_tmp6400:
.Lclang_each_tmp6401:
.Lclang_each_tmp6402:
	vpbroadcastd	(%rcx,%rsi), %ymm0
.Lclang_each_tmp6403:
	vpmaddubsw	%ymm0, %ymm1, %ymm2
.Lclang_each_tmp6404:
	vpmaddubsw	%ymm0, %ymm8, %ymm1
.Lclang_each_tmp6405:
.Lclang_each_tmp6406:
.Lclang_each_tmp6407:
	vpbroadcastd	4(%rdx,%rsi), %ymm8
.Lclang_each_tmp6408:
	vpmaddubsw	%ymm8, %ymm11, %ymm0
.Lclang_each_tmp6409:
	vpaddw	%ymm0, %ymm9, %ymm0
.Lclang_each_tmp6410:
	vpmaddubsw	%ymm8, %ymm10, %ymm8
.Lclang_each_tmp6411:
	vpaddw	%ymm12, %ymm8, %ymm8
.Lclang_each_tmp6412:
.Lclang_each_tmp6413:
.Lclang_each_tmp6414:
	vpbroadcastd	4(%r10,%rsi), %ymm12
.Lclang_each_tmp6415:
	vpmaddubsw	%ymm12, %ymm11, %ymm9
	vpaddw	%ymm14, %ymm9, %ymm9
.Lclang_each_tmp6416:
	vpmaddubsw	%ymm12, %ymm10, %ymm12
.Lclang_each_tmp6417:
	vpaddw	%ymm15, %ymm12, %ymm12
.Lclang_each_tmp6418:
.Lclang_each_tmp6419:
.Lclang_each_tmp6420:
	vpbroadcastd	4(%r11,%rsi), %ymm14
.Lclang_each_tmp6421:
	vpmaddubsw	%ymm14, %ymm11, %ymm15
	vpaddw	%ymm13, %ymm15, %ymm13
.Lclang_each_tmp6422:
	vpmaddubsw	%ymm14, %ymm10, %ymm14
.Lclang_each_tmp6423:
	vpaddw	%ymm3, %ymm14, %ymm14
.Lclang_each_tmp6424:
.Lclang_each_tmp6425:
.Lclang_each_tmp6426:
	vpbroadcastd	4(%rcx,%rsi), %ymm3
.Lclang_each_tmp6427:
	vpmaddubsw	%ymm3, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm11, %ymm11
.Lclang_each_tmp6428:
	vpmaddubsw	%ymm3, %ymm10, %ymm2
	vpaddw	%ymm1, %ymm2, %ymm10
.Lclang_each_tmp6429:
.Lclang_each_tmp6430:
.Lclang_each_tmp6431:
	vmovdqa	-352(%rdi,%rsi,8), %ymm1
	vmovdqa	-320(%rdi,%rsi,8), %ymm2
.Lclang_each_tmp6432:
	vpbroadcastd	8(%rdx,%rsi), %ymm3
.Lclang_each_tmp6433:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm0, %ymm15, %ymm0
.Lclang_each_tmp6434:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6435:
	vpaddw	%ymm3, %ymm8, %ymm8
.Lclang_each_tmp6436:
.Lclang_each_tmp6437:
.Lclang_each_tmp6438:
	vpbroadcastd	8(%r10,%rsi), %ymm3
.Lclang_each_tmp6439:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm9, %ymm15, %ymm9
.Lclang_each_tmp6440:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6441:
	vpaddw	%ymm3, %ymm12, %ymm12
.Lclang_each_tmp6442:
.Lclang_each_tmp6443:
.Lclang_each_tmp6444:
	vpbroadcastd	8(%r11,%rsi), %ymm3
.Lclang_each_tmp6445:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm13, %ymm15, %ymm13
.Lclang_each_tmp6446:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6447:
	vpaddw	%ymm3, %ymm14, %ymm14
.Lclang_each_tmp6448:
.Lclang_each_tmp6449:
.Lclang_each_tmp6450:
	vpbroadcastd	8(%rcx,%rsi), %ymm3
.Lclang_each_tmp6451:
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm1, %ymm11, %ymm11
.Lclang_each_tmp6452:
	vpmaddubsw	%ymm3, %ymm2, %ymm1
	vpaddw	%ymm1, %ymm10, %ymm10
.Lclang_each_tmp6453:
.Lclang_each_tmp6454:
.Lclang_each_tmp6455:
	vmovdqa	-288(%rdi,%rsi,8), %ymm1
	vmovdqa	-256(%rdi,%rsi,8), %ymm2
.Lclang_each_tmp6456:
	vpbroadcastd	12(%rdx,%rsi), %ymm3
.Lclang_each_tmp6457:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm0, %ymm15, %ymm0
.Lclang_each_tmp6458:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6459:
	vpaddw	%ymm3, %ymm8, %ymm8
.Lclang_each_tmp6460:
.Lclang_each_tmp6461:
.Lclang_each_tmp6462:
	vpbroadcastd	12(%r10,%rsi), %ymm3
.Lclang_each_tmp6463:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm9, %ymm15, %ymm9
.Lclang_each_tmp6464:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6465:
	vpaddw	%ymm3, %ymm12, %ymm12
.Lclang_each_tmp6466:
.Lclang_each_tmp6467:
.Lclang_each_tmp6468:
	vpbroadcastd	12(%r11,%rsi), %ymm3
.Lclang_each_tmp6469:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm13, %ymm15, %ymm13
.Lclang_each_tmp6470:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6471:
	vpaddw	%ymm3, %ymm14, %ymm14
.Lclang_each_tmp6472:
.Lclang_each_tmp6473:
.Lclang_each_tmp6474:
	vpbroadcastd	12(%rcx,%rsi), %ymm3
.Lclang_each_tmp6475:
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm1, %ymm11, %ymm11
.Lclang_each_tmp6476:
	vpmaddubsw	%ymm3, %ymm2, %ymm1
	vpaddw	%ymm1, %ymm10, %ymm10
.Lclang_each_tmp6477:
.Lclang_each_tmp6478:
.Lclang_each_tmp6479:
	vmovdqa	-224(%rdi,%rsi,8), %ymm1
	vmovdqa	-192(%rdi,%rsi,8), %ymm2
.Lclang_each_tmp6480:
	vpbroadcastd	16(%rdx,%rsi), %ymm3
.Lclang_each_tmp6481:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm0, %ymm15, %ymm0
.Lclang_each_tmp6482:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6483:
	vpaddw	%ymm3, %ymm8, %ymm8
.Lclang_each_tmp6484:
.Lclang_each_tmp6485:
.Lclang_each_tmp6486:
	vpbroadcastd	16(%r10,%rsi), %ymm3
.Lclang_each_tmp6487:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm9, %ymm15, %ymm9
.Lclang_each_tmp6488:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6489:
	vpaddw	%ymm3, %ymm12, %ymm12
.Lclang_each_tmp6490:
.Lclang_each_tmp6491:
.Lclang_each_tmp6492:
	vpbroadcastd	16(%r11,%rsi), %ymm3
.Lclang_each_tmp6493:
	vpmaddubsw	%ymm3, %ymm1, %ymm15
	vpaddw	%ymm13, %ymm15, %ymm13
.Lclang_each_tmp6494:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6495:
	vpaddw	%ymm3, %ymm14, %ymm14
.Lclang_each_tmp6496:
.Lclang_each_tmp6497:
.Lclang_each_tmp6498:
	vpbroadcastd	16(%rcx,%rsi), %ymm3
.Lclang_each_tmp6499:
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm1, %ymm11, %ymm11
.Lclang_each_tmp6500:
	vpmaddubsw	%ymm3, %ymm2, %ymm1
	vpaddw	%ymm1, %ymm10, %ymm10
.Lclang_each_tmp6501:
.Lclang_each_tmp6502:
.Lclang_each_tmp6503:
	vmovdqa	-160(%rdi,%rsi,8), %ymm4
	vmovdqa	-128(%rdi,%rsi,8), %ymm5
.Lclang_each_tmp6504:
	vpbroadcastd	20(%rdx,%rsi), %ymm1
.Lclang_each_tmp6505:
	vpmaddubsw	%ymm1, %ymm4, %ymm2
	vpaddw	%ymm0, %ymm2, %ymm15
.Lclang_each_tmp6506:
	vpmaddubsw	%ymm1, %ymm5, %ymm0
	vpaddw	%ymm0, %ymm8, %ymm1
.Lclang_each_tmp6507:
.Lclang_each_tmp6508:
.Lclang_each_tmp6509:
	vpbroadcastd	20(%r10,%rsi), %ymm0
.Lclang_each_tmp6510:
	vpmaddubsw	%ymm0, %ymm4, %ymm2
	vpaddw	%ymm2, %ymm9, %ymm2
.Lclang_each_tmp6511:
	vpmaddubsw	%ymm0, %ymm5, %ymm0
.Lclang_each_tmp6512:
	vpaddw	%ymm0, %ymm12, %ymm12
.Lclang_each_tmp6513:
.Lclang_each_tmp6514:
.Lclang_each_tmp6515:
	vpbroadcastd	20(%r11,%rsi), %ymm0
.Lclang_each_tmp6516:
	vpmaddubsw	%ymm0, %ymm4, %ymm3
	vpaddw	%ymm3, %ymm13, %ymm13
.Lclang_each_tmp6517:
	vpmaddubsw	%ymm0, %ymm5, %ymm0
.Lclang_each_tmp6518:
	vpaddw	%ymm0, %ymm14, %ymm3
.Lclang_each_tmp6519:
.Lclang_each_tmp6520:
.Lclang_each_tmp6521:
	vpbroadcastd	20(%rcx,%rsi), %ymm8
.Lclang_each_tmp6522:
	vpmaddubsw	%ymm8, %ymm4, %ymm0
	vpaddw	%ymm0, %ymm11, %ymm0
.Lclang_each_tmp6523:
	vpmaddubsw	%ymm8, %ymm5, %ymm4
	vpaddw	%ymm4, %ymm10, %ymm11
.Lclang_each_tmp6524:
.Lclang_each_tmp6525:
.Lclang_each_tmp6526:
	vmovdqa	-96(%rdi,%rsi,8), %ymm4
	vmovdqa	-64(%rdi,%rsi,8), %ymm5
.Lclang_each_tmp6527:
	vpbroadcastd	24(%rdx,%rsi), %ymm9
.Lclang_each_tmp6528:
	vpmaddubsw	%ymm9, %ymm4, %ymm8
	vpaddw	%ymm15, %ymm8, %ymm8
.Lclang_each_tmp6529:
	vpmaddubsw	%ymm9, %ymm5, %ymm9
.Lclang_each_tmp6530:
	vpaddw	%ymm1, %ymm9, %ymm9
.Lclang_each_tmp6531:
.Lclang_each_tmp6532:
.Lclang_each_tmp6533:
	vpbroadcastd	24(%r10,%rsi), %ymm1
.Lclang_each_tmp6534:
	vpmaddubsw	%ymm1, %ymm4, %ymm10
	vpaddw	%ymm2, %ymm10, %ymm14
.Lclang_each_tmp6535:
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Lclang_each_tmp6536:
	vpaddw	%ymm1, %ymm12, %ymm10
.Lclang_each_tmp6537:
.Lclang_each_tmp6538:
.Lclang_each_tmp6539:
	vpbroadcastd	24(%r11,%rsi), %ymm1
.Lclang_each_tmp6540:
	vpmaddubsw	%ymm1, %ymm4, %ymm2
	vpaddw	%ymm2, %ymm13, %ymm12
.Lclang_each_tmp6541:
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Lclang_each_tmp6542:
	vpaddw	%ymm3, %ymm1, %ymm13
.Lclang_each_tmp6543:
	vpbroadcastd	24(%rcx,%rsi), %ymm1
.Lclang_each_tmp6544:
.Lclang_each_tmp6545:
	vpmaddubsw	%ymm1, %ymm4, %ymm2
	vpaddw	%ymm0, %ymm2, %ymm0
.Lclang_each_tmp6546:
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Lclang_each_tmp6547:
	vpaddw	%ymm1, %ymm11, %ymm11
.Lclang_each_tmp6548:
	vmovdqa	-32(%rdi,%rsi,8), %ymm1
.Lclang_each_tmp6549:
	vpbroadcastd	28(%rdx,%rsi), %ymm3
.Lclang_each_tmp6550:
	vmovdqa	(%rdi,%rsi,8), %ymm2
.Lclang_each_tmp6551:
	vpmaddubsw	%ymm3, %ymm1, %ymm4
	vpaddw	%ymm4, %ymm8, %ymm8
.Lclang_each_tmp6552:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6553:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lclang_each_tmp6554:
	vpbroadcastd	28(%r10,%rsi), %ymm3
.Lclang_each_tmp6555:
	vpmaddubsw	%ymm3, %ymm1, %ymm4
	vpaddw	%ymm4, %ymm14, %ymm6
.Lclang_each_tmp6556:
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lclang_each_tmp6557:
	vpbroadcastd	28(%r11,%rsi), %ymm4
.Lclang_each_tmp6558:
	vpaddw	%ymm3, %ymm10, %ymm15
.Lclang_each_tmp6559:
	vpmaddubsw	%ymm4, %ymm1, %ymm3
	vpaddw	%ymm3, %ymm12, %ymm12
.Lclang_each_tmp6560:
.Lclang_each_tmp6561:
	vpmaddubsw	%ymm4, %ymm2, %ymm3
	vmovaps	128(%rsp), %ymm4
.Lclang_each_tmp6562:
	vmovaps	160(%rsp), %ymm14
	vpaddw	%ymm3, %ymm13, %ymm13
	vpbroadcastd	28(%rcx,%rsi), %ymm3
.Lclang_each_tmp6563:
.Lclang_each_tmp6564:
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm0, %ymm1, %ymm10
	vpmaddubsw	%ymm3, %ymm2, %ymm0
	vmovaps	192(%rsp), %ymm7
.Lclang_each_tmp6565:
	vpaddw	%ymm0, %ymm11, %ymm11
.Lclang_each_tmp6566:
	vpbroadcastd	32(%rdx,%rsi), %ymm0
.Lclang_each_tmp6567:
.Lclang_each_tmp6568:
.Lclang_each_tmp6569:
.Lclang_each_tmp6570:
.Lclang_each_tmp6571:
.Lclang_each_tmp6572:
.Lclang_each_tmp6573:
.Lclang_each_tmp6574:
.Lclang_each_tmp6575:
	vpbroadcastw	.Lclang_each_CPI63_2(%rip), %ymm3
.Lclang_each_tmp6576:
	vpmaddwd	%ymm3, %ymm8, %ymm1
	vmovaps	96(%rsp), %ymm8
	vpaddd	%ymm0, %ymm1, %ymm1
.Lclang_each_tmp6577:
	vpmaddwd	%ymm3, %ymm9, %ymm2
	vmovaps	64(%rsp), %ymm9
	vpaddd	%ymm0, %ymm2, %ymm0
.Lclang_each_tmp6578:
.Lclang_each_tmp6579:
	vbroadcastss	60(%rdx,%rsi), %ymm2
.Lclang_each_tmp6580:
	vbroadcastss	.Lclang_each_CPI63_1(%rip), %ymm5
.Lclang_each_tmp6581:
	vaddps	%ymm5, %ymm1, %ymm1
.Lclang_each_tmp6582:
	vfmadd231ps	%ymm1, %ymm2, %ymm9
.Lclang_each_tmp6583:
.Lclang_each_tmp6584:
	vaddps	%ymm5, %ymm0, %ymm0
.Lclang_each_tmp6585:
	vfmadd231ps	%ymm0, %ymm2, %ymm8
.Lclang_each_tmp6586:
	vpbroadcastd	32(%r10,%rsi), %ymm0
.Lclang_each_tmp6587:
	vpmaddwd	%ymm3, %ymm6, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lclang_each_tmp6588:
	vpmaddwd	%ymm3, %ymm15, %ymm2
.Lclang_each_tmp6589:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lclang_each_tmp6590:
	vbroadcastss	60(%r10,%rsi), %ymm2
.Lclang_each_tmp6591:
.Lclang_each_tmp6592:
	vaddps	%ymm5, %ymm1, %ymm1
.Lclang_each_tmp6593:
	vmovaps	32(%rsp), %ymm6
	vfmadd231ps	%ymm1, %ymm2, %ymm6
.Lclang_each_tmp6594:
.Lclang_each_tmp6595:
	vaddps	%ymm5, %ymm0, %ymm0
.Lclang_each_tmp6596:
	vfmadd231ps	%ymm0, %ymm2, %ymm14
.Lclang_each_tmp6597:
	vpbroadcastd	32(%r11,%rsi), %ymm0
.Lclang_each_tmp6598:
	vpmaddwd	%ymm3, %ymm12, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lclang_each_tmp6599:
	vpmaddwd	%ymm3, %ymm13, %ymm2
.Lclang_each_tmp6600:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lclang_each_tmp6601:
.Lclang_each_tmp6602:
	vbroadcastss	60(%r11,%rsi), %ymm2
.Lclang_each_tmp6603:
	vaddps	%ymm5, %ymm1, %ymm1
.Lclang_each_tmp6604:
	vmovaps	(%rsp), %ymm12
	vfmadd231ps	%ymm1, %ymm2, %ymm12
.Lclang_each_tmp6605:
	vmovaps	%ymm12, (%rsp)
.Lclang_each_tmp6606:
.Lclang_each_tmp6607:
	vaddps	%ymm5, %ymm0, %ymm0
.Lclang_each_tmp6608:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Lclang_each_tmp6609:
	vpbroadcastd	32(%rcx,%rsi), %ymm0
.Lclang_each_tmp6610:
	vpmaddwd	%ymm3, %ymm10, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lclang_each_tmp6611:
	vpmaddwd	%ymm3, %ymm11, %ymm2
.Lclang_each_tmp6612:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lclang_each_tmp6613:
	vbroadcastss	60(%rcx,%rsi), %ymm2
.Lclang_each_tmp6614:
.Lclang_each_tmp6615:
	vaddps	%ymm5, %ymm1, %ymm1
.Lclang_each_tmp6616:
	vfmadd231ps	%ymm1, %ymm2, %ymm7
.Lclang_each_tmp6617:
	vmovaps	224(%rsp), %ymm1
.Lclang_each_tmp6618:
.Lclang_each_tmp6619:
	vaddps	%ymm5, %ymm0, %ymm0
.Lclang_each_tmp6620:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Lclang_each_tmp6621:
	addq	$64, %rsi
	addl	$-1, %r8d
.Lclang_each_tmp6622:
	jne	.Lclang_each_BB63_2
.Lclang_each_tmp6623:
.Lclang_each_BB63_3:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, (%rax)
.Lclang_each_tmp6624:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	32(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Lclang_each_tmp6625:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	64(%rax), %ymm6, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Lclang_each_tmp6626:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	96(%rax), %ymm14, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Lclang_each_tmp6627:
	vmovaps	(%r9), %ymm0
	vmovaps	(%rsp), %ymm2
	vfmadd213ps	128(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Lclang_each_tmp6628:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Lclang_each_tmp6629:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	192(%rax), %ymm7, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Lclang_each_tmp6630:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Lclang_each_tmp6631:
	movq	%rbp, %rsp
.Lclang_each_tmp6632:
	popq	%rbp
	vzeroupper
.Lclang_each_tmp6633:
	retq
.Lclang_each_tmp6634:
.Lclang_each_func_end63:
	.p2align 5
.Lclang_each_CPI63_1:
	.long	0xcb400000
	.p2align 5
.Lclang_each_CPI63_2:
	.short	1
	.p2align 6
	.globl clang_nopin
clang_nopin:
.Lclang_nopin_func_begin63:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$864, %rsp
.Lclang_nopin_tmp6240:
	movq	16(%rbp), %rax
.Lclang_nopin_tmp6241:
	vxorps	%xmm1, %xmm1, %xmm1
.Lclang_nopin_tmp6242:
	vxorps	%xmm3, %xmm3, %xmm3
	vxorps	%xmm12, %xmm12, %xmm12
	vxorps	%xmm7, %xmm7, %xmm7
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, 96(%rsp)
	vmovaps	%ymm0, 64(%rsp)
	vmovaps	%ymm0, 32(%rsp)
	vmovaps	%ymm0, (%rsp)
.Lclang_nopin_tmp6243:
	subl	%ecx, %r8d
.Lclang_nopin_tmp6244:
	jle	.Lclang_nopin_BB63_3
.Lclang_nopin_tmp6245:
	shlq	$8, %rdx
.Lclang_nopin_tmp6246:
	movslq	%ecx, %rcx
.Lclang_nopin_tmp6247:
	movq	%rcx, %r10
	shlq	$9, %r10
	addq	%r10, %rdi
.Lclang_nopin_tmp6248:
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
.Lclang_nopin_tmp6249:
	vmovaps	%ymm0, 96(%rsp)
	vmovaps	%ymm0, 64(%rsp)
	vmovaps	%ymm0, 32(%rsp)
	vmovaps	%ymm0, (%rsp)
.Lclang_nopin_tmp6250:
	.p2align	4
.Lclang_nopin_BB63_2:
	vmovaps	%ymm7, 704(%rsp)
.Lclang_nopin_tmp6251:
	vmovaps	%ymm12, 736(%rsp)
.Lclang_nopin_tmp6252:
	vmovaps	%ymm3, 768(%rsp)
.Lclang_nopin_tmp6253:
	vmovaps	%ymm1, 800(%rsp)
.Lclang_nopin_tmp6254:
	vpbroadcastd	(%rdx,%rsi), %ymm0
.Lclang_nopin_tmp6255:
	vmovdqa	-480(%rdi,%rsi,8), %ymm2
	vmovdqa	-448(%rdi,%rsi,8), %ymm3
.Lclang_nopin_tmp6256:
	vmovdqa	-416(%rdi,%rsi,8), %ymm5
.Lclang_nopin_tmp6257:
	vmovdqa	%ymm5, 352(%rsp)
	vmovdqa	-384(%rdi,%rsi,8), %ymm6
	vmovdqa	%ymm6, 672(%rsp)
.Lclang_nopin_tmp6258:
	vpmaddubsw	%ymm0, %ymm2, %ymm1
.Lclang_nopin_tmp6259:
	vpmaddubsw	%ymm0, %ymm3, %ymm0
.Lclang_nopin_tmp6260:
.Lclang_nopin_tmp6261:
.Lclang_nopin_tmp6262:
	vpbroadcastd	(%r10,%rsi), %ymm4
.Lclang_nopin_tmp6263:
	vpmaddubsw	%ymm4, %ymm2, %ymm11
.Lclang_nopin_tmp6264:
	vpmaddubsw	%ymm4, %ymm3, %ymm15
.Lclang_nopin_tmp6265:
	vpbroadcastd	(%r11,%rsi), %ymm4
.Lclang_nopin_tmp6266:
	vpmaddubsw	%ymm4, %ymm2, %ymm9
.Lclang_nopin_tmp6267:
	vpmaddubsw	%ymm4, %ymm3, %ymm10
.Lclang_nopin_tmp6268:
	vpbroadcastd	(%rcx,%rsi), %ymm4
.Lclang_nopin_tmp6269:
	vpmaddubsw	%ymm4, %ymm2, %ymm2
.Lclang_nopin_tmp6270:
	vmovdqa	%ymm2, 128(%rsp)
	vpmaddubsw	%ymm4, %ymm3, %ymm7
.Lclang_nopin_tmp6271:
	vpbroadcastd	4(%rdx,%rsi), %ymm2
.Lclang_nopin_tmp6272:
	vpmaddubsw	%ymm2, %ymm5, %ymm3
.Lclang_nopin_tmp6273:
	vpmaddubsw	%ymm2, %ymm6, %ymm2
.Lclang_nopin_tmp6274:
	vmovdqa	-352(%rdi,%rsi,8), %ymm8
	vmovdqa	-320(%rdi,%rsi,8), %ymm6
.Lclang_nopin_tmp6275:
	vmovdqa	%ymm6, 640(%rsp)
.Lclang_nopin_tmp6276:
	vpbroadcastd	8(%rdx,%rsi), %ymm4
.Lclang_nopin_tmp6277:
	vpmaddubsw	%ymm4, %ymm8, %ymm5
	vpaddw	%ymm3, %ymm5, %ymm3
	vpaddw	%ymm1, %ymm3, %ymm1
.Lclang_nopin_tmp6278:
	vpmaddubsw	%ymm4, %ymm6, %ymm3
	vpaddw	%ymm2, %ymm3, %ymm2
	vpaddw	%ymm0, %ymm2, %ymm0
.Lclang_nopin_tmp6279:
	vpbroadcastd	12(%rdx,%rsi), %ymm2
.Lclang_nopin_tmp6280:
	vmovdqa	-288(%rdi,%rsi,8), %ymm3
	vmovdqa	%ymm3, 608(%rsp)
.Lclang_nopin_tmp6281:
	vpmaddubsw	%ymm2, %ymm3, %ymm3
.Lclang_nopin_tmp6282:
	vpbroadcastd	16(%rdx,%rsi), %ymm4
.Lclang_nopin_tmp6283:
	vmovdqa	-224(%rdi,%rsi,8), %ymm5
	vmovdqa	%ymm5, 288(%rsp)
.Lclang_nopin_tmp6284:
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpaddw	%ymm3, %ymm5, %ymm3
.Lclang_nopin_tmp6285:
	vmovdqa	-256(%rdi,%rsi,8), %ymm5
.Lclang_nopin_tmp6286:
	vmovdqa	%ymm5, 576(%rsp)
.Lclang_nopin_tmp6287:
	vpmaddubsw	%ymm2, %ymm5, %ymm2
.Lclang_nopin_tmp6288:
	vmovdqa	-192(%rdi,%rsi,8), %ymm5
	vmovdqa	%ymm5, 256(%rsp)
.Lclang_nopin_tmp6289:
	vpmaddubsw	%ymm4, %ymm5, %ymm4
.Lclang_nopin_tmp6290:
	vpaddw	%ymm2, %ymm4, %ymm2
.Lclang_nopin_tmp6291:
	vmovdqa	-160(%rdi,%rsi,8), %ymm12
.Lclang_nopin_tmp6292:
	vpbroadcastd	20(%rdx,%rsi), %ymm6
.Lclang_nopin_tmp6293:
	vpmaddubsw	%ymm6, %ymm12, %ymm4
	vpaddw	%ymm3, %ymm4, %ymm3
	vpaddw	%ymm1, %ymm3, %ymm1
.Lclang_nopin_tmp6294:
	vmovdqa	-128(%rdi,%rsi,8), %ymm3
.Lclang_nopin_tmp6295:
	vmovdqa	%ymm3, 512(%rsp)
.Lclang_nopin_tmp6296:
	vpmaddubsw	%ymm6, %ymm3, %ymm3
	vpaddw	%ymm2, %ymm3, %ymm2
	vpaddw	%ymm0, %ymm2, %ymm4
.Lclang_nopin_tmp6297:
	vpbroadcastd	24(%rdx,%rsi), %ymm3
.Lclang_nopin_tmp6298:
	vmovdqa	-96(%rdi,%rsi,8), %ymm0
	vmovdqa	%ymm0, 320(%rsp)
.Lclang_nopin_tmp6299:
	vpmaddubsw	%ymm3, %ymm0, %ymm2
.Lclang_nopin_tmp6300:
	vpbroadcastd	28(%rdx,%rsi), %ymm0
.Lclang_nopin_tmp6301:
	vmovdqa	-32(%rdi,%rsi,8), %ymm5
	vmovdqa	%ymm5, 224(%rsp)
.Lclang_nopin_tmp6302:
	vpmaddubsw	%ymm0, %ymm5, %ymm14
	vpaddw	%ymm2, %ymm14, %ymm2
	vpaddw	%ymm1, %ymm2, %ymm1
.Lclang_nopin_tmp6303:
	vmovdqa	-64(%rdi,%rsi,8), %ymm2
.Lclang_nopin_tmp6304:
	vmovdqa	%ymm2, 192(%rsp)
.Lclang_nopin_tmp6305:
	vpmaddubsw	%ymm3, %ymm2, %ymm14
.Lclang_nopin_tmp6306:
	vmovdqa	(%rdi,%rsi,8), %ymm2
	vmovdqa	%ymm2, 160(%rsp)
.Lclang_nopin_tmp6307:
	vpmaddubsw	%ymm0, %ymm2, %ymm0
.Lclang_nopin_tmp6308:
	vpaddw	%ymm0, %ymm14, %ymm0
	vpaddw	%ymm4, %ymm0, %ymm4
.Lclang_nopin_tmp6309:
	vpbroadcastd	32(%rdx,%rsi), %ymm14
.Lclang_nopin_tmp6310:
	vpbroadcastw	.Lclang_nopin_CPI63_2(%rip), %ymm13
.Lclang_nopin_tmp6311:
	vpmaddwd	%ymm1, %ymm13, %ymm0
	vpaddd	%ymm0, %ymm14, %ymm0
.Lclang_nopin_tmp6312:
	vpmaddwd	%ymm4, %ymm13, %ymm1
.Lclang_nopin_tmp6313:
	vpaddd	%ymm1, %ymm14, %ymm1
.Lclang_nopin_tmp6314:
.Lclang_nopin_tmp6315:
.Lclang_nopin_tmp6316:
.Lclang_nopin_tmp6317:
	vmovaps	%ymm9, 448(%rsp)
.Lclang_nopin_tmp6318:
	vmovaps	%ymm10, 480(%rsp)
	vmovaps	128(%rsp), %ymm2
.Lclang_nopin_tmp6319:
	vmovaps	%ymm2, 128(%rsp)
.Lclang_nopin_tmp6320:
	vmovaps	%ymm7, 544(%rsp)
.Lclang_nopin_tmp6321:
.Lclang_nopin_tmp6322:
	vbroadcastss	.Lclang_nopin_CPI63_1(%rip), %ymm7
.Lclang_nopin_tmp6323:
	vaddps	%ymm7, %ymm0, %ymm0
.Lclang_nopin_tmp6324:
	vbroadcastss	60(%rdx,%rsi), %ymm4
.Lclang_nopin_tmp6325:
	vmovaps	(%rsp), %ymm3
.Lclang_nopin_tmp6326:
	vfmadd231ps	%ymm0, %ymm4, %ymm3
.Lclang_nopin_tmp6327:
	vmovaps	%ymm3, (%rsp)
.Lclang_nopin_tmp6328:
.Lclang_nopin_tmp6329:
	vaddps	%ymm7, %ymm1, %ymm0
.Lclang_nopin_tmp6330:
	vmovaps	32(%rsp), %ymm1
	vfmadd231ps	%ymm0, %ymm4, %ymm1
.Lclang_nopin_tmp6331:
	vmovaps	%ymm1, 32(%rsp)
.Lclang_nopin_tmp6332:
	vpbroadcastd	4(%r10,%rsi), %ymm0
.Lclang_nopin_tmp6333:
	vmovdqa	352(%rsp), %ymm6
	vpmaddubsw	%ymm0, %ymm6, %ymm1
	vpbroadcastd	8(%r10,%rsi), %ymm4
.Lclang_nopin_tmp6334:
	vmovdqa	%ymm8, %ymm9
	vmovdqa	%ymm8, 416(%rsp)
	vpmaddubsw	%ymm4, %ymm8, %ymm14
	vpaddw	%ymm1, %ymm14, %ymm1
	vpaddw	%ymm1, %ymm11, %ymm1
	vmovdqa	672(%rsp), %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm0
	vmovdqa	640(%rsp), %ymm8
	vpmaddubsw	%ymm4, %ymm8, %ymm4
.Lclang_nopin_tmp6335:
	vpaddw	%ymm0, %ymm4, %ymm0
	vpaddw	%ymm0, %ymm15, %ymm0
	vpbroadcastd	12(%r10,%rsi), %ymm4
.Lclang_nopin_tmp6336:
	vmovdqa	608(%rsp), %ymm5
	vpmaddubsw	%ymm4, %ymm5, %ymm11
	vpbroadcastd	16(%r10,%rsi), %ymm14
.Lclang_nopin_tmp6337:
	vmovdqa	288(%rsp), %ymm2
	vpmaddubsw	%ymm14, %ymm2, %ymm15
	vpaddw	%ymm11, %ymm15, %ymm11
	vmovdqa	576(%rsp), %ymm10
	vpmaddubsw	%ymm4, %ymm10, %ymm4
	vmovdqa	256(%rsp), %ymm7
	vpmaddubsw	%ymm14, %ymm7, %ymm14
.Lclang_nopin_tmp6338:
	vpaddw	%ymm4, %ymm14, %ymm4
	vpbroadcastd	20(%r10,%rsi), %ymm14
.Lclang_nopin_tmp6339:
	vmovdqa	%ymm12, 384(%rsp)
	vpmaddubsw	%ymm14, %ymm12, %ymm15
	vpaddw	%ymm11, %ymm15, %ymm11
	vpaddw	%ymm1, %ymm11, %ymm1
	vmovdqa	512(%rsp), %ymm13
	vpmaddubsw	%ymm14, %ymm13, %ymm11
	vpaddw	%ymm4, %ymm11, %ymm4
	vpaddw	%ymm0, %ymm4, %ymm0
	vpbroadcastd	24(%r10,%rsi), %ymm4
.Lclang_nopin_tmp6340:
	vpbroadcastd	28(%r10,%rsi), %ymm11
.Lclang_nopin_tmp6341:
	vmovdqa	320(%rsp), %ymm14
	vpmaddubsw	%ymm4, %ymm14, %ymm14
	vmovdqa	224(%rsp), %ymm15
	vpmaddubsw	%ymm11, %ymm15, %ymm15
	vpaddw	%ymm14, %ymm15, %ymm14
	vpaddw	%ymm1, %ymm14, %ymm1
	vmovdqa	192(%rsp), %ymm14
	vpmaddubsw	%ymm4, %ymm14, %ymm4
	vmovdqa	160(%rsp), %ymm14
	vpmaddubsw	%ymm11, %ymm14, %ymm11
.Lclang_nopin_tmp6342:
	vpaddw	%ymm4, %ymm11, %ymm4
	vpaddw	%ymm0, %ymm4, %ymm0
	vpbroadcastw	.Lclang_nopin_CPI63_2(%rip), %ymm11
.Lclang_nopin_tmp6343:
	vpmaddwd	%ymm1, %ymm11, %ymm1
.Lclang_nopin_tmp6344:
	vpbroadcastd	32(%r10,%rsi), %ymm4
.Lclang_nopin_tmp6345:
	vpaddd	%ymm4, %ymm1, %ymm1
.Lclang_nopin_tmp6346:
	vpmaddwd	%ymm0, %ymm11, %ymm0
	vpaddd	%ymm4, %ymm0, %ymm0
.Lclang_nopin_tmp6347:
.Lclang_nopin_tmp6348:
	vbroadcastss	.Lclang_nopin_CPI63_1(%rip), %ymm14
.Lclang_nopin_tmp6349:
	vaddps	%ymm1, %ymm14, %ymm1
.Lclang_nopin_tmp6350:
	vbroadcastss	60(%r10,%rsi), %ymm4
.Lclang_nopin_tmp6351:
	vmovaps	64(%rsp), %ymm11
.Lclang_nopin_tmp6352:
	vfmadd231ps	%ymm1, %ymm4, %ymm11
.Lclang_nopin_tmp6353:
	vmovaps	%ymm11, 64(%rsp)
.Lclang_nopin_tmp6354:
.Lclang_nopin_tmp6355:
	vaddps	%ymm0, %ymm14, %ymm0
.Lclang_nopin_tmp6356:
	vmovaps	96(%rsp), %ymm1
	vfmadd231ps	%ymm0, %ymm4, %ymm1
.Lclang_nopin_tmp6357:
	vmovaps	%ymm1, 96(%rsp)
.Lclang_nopin_tmp6358:
	vpbroadcastd	4(%r11,%rsi), %ymm0
.Lclang_nopin_tmp6359:
	vpmaddubsw	%ymm0, %ymm6, %ymm1
	vpbroadcastd	8(%r11,%rsi), %ymm4
.Lclang_nopin_tmp6360:
	vpmaddubsw	%ymm4, %ymm9, %ymm11
	vpaddw	%ymm1, %ymm11, %ymm1
	vpaddw	448(%rsp), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm3, %ymm0
	vmovdqa	%ymm3, %ymm6
	vpmaddubsw	%ymm4, %ymm8, %ymm4
.Lclang_nopin_tmp6361:
	vpaddw	%ymm0, %ymm4, %ymm0
	vpaddw	480(%rsp), %ymm0, %ymm0
	vpbroadcastd	12(%r11,%rsi), %ymm4
.Lclang_nopin_tmp6362:
	vpmaddubsw	%ymm4, %ymm5, %ymm11
	vmovdqa	%ymm5, %ymm9
	vpbroadcastd	16(%r11,%rsi), %ymm14
.Lclang_nopin_tmp6363:
	vpmaddubsw	%ymm14, %ymm2, %ymm15
	vpaddw	%ymm11, %ymm15, %ymm11
	vpmaddubsw	%ymm4, %ymm10, %ymm4
	vmovdqa	%ymm10, %ymm5
	vpmaddubsw	%ymm14, %ymm7, %ymm14
.Lclang_nopin_tmp6364:
	vpaddw	%ymm4, %ymm14, %ymm4
	vpbroadcastd	20(%r11,%rsi), %ymm14
.Lclang_nopin_tmp6365:
	vpmaddubsw	%ymm14, %ymm12, %ymm15
	vpaddw	%ymm11, %ymm15, %ymm11
	vpaddw	%ymm1, %ymm11, %ymm1
	vpmaddubsw	%ymm14, %ymm13, %ymm11
	vpaddw	%ymm4, %ymm11, %ymm4
	vpaddw	%ymm0, %ymm4, %ymm0
	vpbroadcastd	24(%r11,%rsi), %ymm4
.Lclang_nopin_tmp6366:
	vpbroadcastd	28(%r11,%rsi), %ymm11
.Lclang_nopin_tmp6367:
	vmovdqa	320(%rsp), %ymm2
	vpmaddubsw	%ymm4, %ymm2, %ymm14
	vmovdqa	224(%rsp), %ymm3
	vpmaddubsw	%ymm11, %ymm3, %ymm15
	vpaddw	%ymm14, %ymm15, %ymm14
	vmovaps	704(%rsp), %ymm7
	vpaddw	%ymm1, %ymm14, %ymm1
	vmovaps	736(%rsp), %ymm12
	vmovdqa	192(%rsp), %ymm14
	vpmaddubsw	%ymm4, %ymm14, %ymm4
	vmovdqa	160(%rsp), %ymm15
	vpmaddubsw	%ymm11, %ymm15, %ymm11
.Lclang_nopin_tmp6368:
	vpaddw	%ymm4, %ymm11, %ymm4
	vpaddw	%ymm0, %ymm4, %ymm0
	vpbroadcastw	.Lclang_nopin_CPI63_2(%rip), %ymm10
.Lclang_nopin_tmp6369:
	vpmaddwd	%ymm1, %ymm10, %ymm1
.Lclang_nopin_tmp6370:
	vpbroadcastd	32(%r11,%rsi), %ymm4
.Lclang_nopin_tmp6371:
	vpaddd	%ymm4, %ymm1, %ymm1
.Lclang_nopin_tmp6372:
	vpmaddwd	%ymm0, %ymm10, %ymm0
	vpaddd	%ymm4, %ymm0, %ymm0
.Lclang_nopin_tmp6373:
.Lclang_nopin_tmp6374:
	vbroadcastss	.Lclang_nopin_CPI63_1(%rip), %ymm10
.Lclang_nopin_tmp6375:
	vaddps	%ymm1, %ymm10, %ymm1
.Lclang_nopin_tmp6376:
	vbroadcastss	60(%r11,%rsi), %ymm4
.Lclang_nopin_tmp6377:
	vfmadd231ps	%ymm1, %ymm4, %ymm7
.Lclang_nopin_tmp6378:
.Lclang_nopin_tmp6379:
	vaddps	%ymm0, %ymm10, %ymm0
.Lclang_nopin_tmp6380:
	vfmadd231ps	%ymm0, %ymm4, %ymm12
.Lclang_nopin_tmp6381:
	vpbroadcastd	4(%rcx,%rsi), %ymm0
.Lclang_nopin_tmp6382:
	vmovdqa	352(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm6, %ymm0
.Lclang_nopin_tmp6383:
	vpbroadcastd	8(%rcx,%rsi), %ymm4
.Lclang_nopin_tmp6384:
	vmovdqa	416(%rsp), %ymm6
	vpmaddubsw	%ymm4, %ymm6, %ymm11
	vpaddw	%ymm1, %ymm11, %ymm1
	vpaddw	128(%rsp), %ymm1, %ymm1
	vpmaddubsw	%ymm4, %ymm8, %ymm4
.Lclang_nopin_tmp6385:
	vpaddw	%ymm0, %ymm4, %ymm0
	vpaddw	544(%rsp), %ymm0, %ymm0
.Lclang_nopin_tmp6386:
	vpbroadcastd	12(%rcx,%rsi), %ymm4
.Lclang_nopin_tmp6387:
	vpmaddubsw	%ymm4, %ymm9, %ymm10
	vpmaddubsw	%ymm4, %ymm5, %ymm4
.Lclang_nopin_tmp6388:
	vpbroadcastd	16(%rcx,%rsi), %ymm9
.Lclang_nopin_tmp6389:
	vmovdqa	288(%rsp), %ymm5
	vpmaddubsw	%ymm9, %ymm5, %ymm11
	vpaddw	%ymm10, %ymm11, %ymm10
	vmovdqa	256(%rsp), %ymm5
	vpmaddubsw	%ymm9, %ymm5, %ymm9
.Lclang_nopin_tmp6390:
	vpaddw	%ymm4, %ymm9, %ymm4
	vpbroadcastd	20(%rcx,%rsi), %ymm9
.Lclang_nopin_tmp6391:
	vmovdqa	384(%rsp), %ymm5
	vpmaddubsw	%ymm9, %ymm5, %ymm8
	vpaddw	%ymm10, %ymm8, %ymm8
	vpaddw	%ymm1, %ymm8, %ymm1
	vpmaddubsw	%ymm9, %ymm13, %ymm5
	vpaddw	%ymm4, %ymm5, %ymm4
	vpaddw	%ymm0, %ymm4, %ymm0
.Lclang_nopin_tmp6392:
	vpbroadcastd	24(%rcx,%rsi), %ymm4
.Lclang_nopin_tmp6393:
	vpmaddubsw	%ymm4, %ymm2, %ymm5
	vpmaddubsw	%ymm4, %ymm14, %ymm2
	vpbroadcastd	28(%rcx,%rsi), %ymm4
.Lclang_nopin_tmp6394:
	vpmaddubsw	%ymm4, %ymm3, %ymm6
	vpaddw	%ymm5, %ymm6, %ymm5
	vpaddw	%ymm1, %ymm5, %ymm1
	vpmaddubsw	%ymm4, %ymm15, %ymm3
	vpaddw	%ymm2, %ymm3, %ymm2
	vmovaps	768(%rsp), %ymm3
	vpaddw	%ymm0, %ymm2, %ymm0
.Lclang_nopin_tmp6395:
	vpbroadcastd	32(%rcx,%rsi), %ymm2
.Lclang_nopin_tmp6396:
	vpbroadcastw	.Lclang_nopin_CPI63_2(%rip), %ymm4
.Lclang_nopin_tmp6397:
	vpmaddwd	%ymm4, %ymm1, %ymm1
	vpaddd	%ymm2, %ymm1, %ymm1
.Lclang_nopin_tmp6398:
	vpmaddwd	%ymm4, %ymm0, %ymm0
.Lclang_nopin_tmp6399:
	vpaddd	%ymm2, %ymm0, %ymm0
.Lclang_nopin_tmp6400:
	vbroadcastss	60(%rcx,%rsi), %ymm2
.Lclang_nopin_tmp6401:
.Lclang_nopin_tmp6402:
	vbroadcastss	.Lclang_nopin_CPI63_1(%rip), %ymm4
.Lclang_nopin_tmp6403:
	vaddps	%ymm4, %ymm1, %ymm1
.Lclang_nopin_tmp6404:
	vfmadd231ps	%ymm1, %ymm2, %ymm3
.Lclang_nopin_tmp6405:
	vmovaps	800(%rsp), %ymm1
.Lclang_nopin_tmp6406:
.Lclang_nopin_tmp6407:
	vaddps	%ymm4, %ymm0, %ymm0
.Lclang_nopin_tmp6408:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Lclang_nopin_tmp6409:
	addq	$64, %rsi
	addl	$-1, %r8d
.Lclang_nopin_tmp6410:
	jne	.Lclang_nopin_BB63_2
.Lclang_nopin_tmp6411:
.Lclang_nopin_BB63_3:
	vmovaps	(%r9), %ymm0
	vmovaps	(%rsp), %ymm2
	vfmadd213ps	(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, (%rax)
.Lclang_nopin_tmp6412:
	vmovaps	32(%r9), %ymm0
	vmovaps	32(%rsp), %ymm2
	vfmadd213ps	32(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Lclang_nopin_tmp6413:
	vmovaps	(%r9), %ymm0
	vmovaps	64(%rsp), %ymm2
	vfmadd213ps	64(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Lclang_nopin_tmp6414:
	vmovaps	32(%r9), %ymm0
	vmovaps	96(%rsp), %ymm2
	vfmadd213ps	96(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Lclang_nopin_tmp6415:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	128(%rax), %ymm7, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Lclang_nopin_tmp6416:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	160(%rax), %ymm12, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Lclang_nopin_tmp6417:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	192(%rax), %ymm3, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Lclang_nopin_tmp6418:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Lclang_nopin_tmp6419:
	movq	%rbp, %rsp
.Lclang_nopin_tmp6420:
	popq	%rbp
	vzeroupper
.Lclang_nopin_tmp6421:
	retq
.Lclang_nopin_tmp6422:
.Lclang_nopin_func_end63:
	.p2align 5
.Lclang_nopin_CPI63_1:
	.long	0xcb400000
	.p2align 5
.Lclang_nopin_CPI63_2:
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
