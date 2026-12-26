	.p2align 6
	.globl gcc_n1
gcc_n1:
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
	jge	.Lgcc_n1_93
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm1, %xmm1, %xmm1
	vbroadcastss	.Lgcc_n1_C3(%rip), %ymm12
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
.Lgcc_n1_92:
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
	jne	.Lgcc_n1_92
	vmovaps	%ymm6, %ymm0
.Lgcc_n1_91:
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
.Lgcc_n1_93:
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
	jmp	.Lgcc_n1_91
	.p2align 5
.Lgcc_n1_C3:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.p2align 6
	.globl gcc_two
gcc_two:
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
	subq	$256, %rsp
	movq	(%rsi), %rdi
	movq	16(%rbp), %r10
	movq	8(%rsi), %rsi
	movq	16(%rax), %rcx
	movq	24(%rax), %r13
	cmpl	%r8d, %ebx
	jge	.Lgcc_two_101
	movslq	%ebx, %r12
	subl	%ebx, %r8d
	vxorps	%xmm2, %xmm2, %xmm2
	vbroadcastss	.Lgcc_two_C3(%rip), %ymm10
	leaq	(%r12,%rdx,4), %rax
	addq	%r12, %r8
	vmovaps	%ymm2, (%rsp)
	salq	$6, %rax
	salq	$9, %r8
	vmovaps	%ymm2, 32(%rsp)
	addq	%rax, %rdi
	addq	%rax, %rsi
	addq	%rax, %rcx
	addq	%r11, %r8
	leaq	0(%r13,%rax), %rdx
	movq	%r12, %rax
	vmovaps	%ymm2, 64(%rsp)
	salq	$9, %rax
	vmovaps	%ymm2, 96(%rsp)
	vmovaps	%ymm2, 128(%rsp)
	addq	%r11, %rax
	movl	$1, %r11d
	vmovaps	%ymm2, 160(%rsp)
	vmovd	%r11d, %xmm9
	vmovaps	%ymm2, 192(%rsp)
	vpbroadcastw	%xmm9, %ymm9
	vmovaps	%ymm2, 224(%rsp)
	.p2align 4,,10
	.p2align 3
.Lgcc_two_100:
	vmovdqa	(%rax), %ymm2
	vmovdqa	32(%rax), %ymm1
	vpbroadcastd	(%rdx), %ymm3
	vpbroadcastd	(%rdi), %ymm4
	vpbroadcastd	(%rsi), %ymm0
	vpbroadcastd	(%rcx), %ymm6
	vmovdqa	96(%rax), %ymm14
	vpbroadcastd	4(%rdi), %ymm5
	vpmaddubsw	%ymm4, %ymm2, %ymm15
	vpmaddubsw	%ymm4, %ymm1, %ymm4
	vpbroadcastd	4(%rsi), %ymm7
	vpmaddubsw	%ymm0, %ymm2, %ymm8
	vpmaddubsw	%ymm6, %ymm2, %ymm13
	vpmaddubsw	%ymm0, %ymm1, %ymm0
	vpmaddubsw	%ymm6, %ymm1, %ymm6
	vpmaddubsw	%ymm3, %ymm2, %ymm2
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vmovdqa	64(%rax), %ymm3
	vpmaddubsw	%ymm5, %ymm3, %ymm12
	vpmaddubsw	%ymm7, %ymm3, %ymm11
	vpmaddubsw	%ymm5, %ymm14, %ymm5
	vpmaddubsw	%ymm7, %ymm14, %ymm7
	vpaddw	%ymm5, %ymm4, %ymm5
	vpaddw	%ymm7, %ymm0, %ymm0
	vpbroadcastd	4(%rcx), %ymm4
	vpbroadcastd	4(%rdx), %ymm7
	vpaddw	%ymm12, %ymm15, %ymm12
	vpaddw	%ymm11, %ymm8, %ymm11
	vpbroadcastd	8(%rsi), %ymm15
	vpmaddubsw	%ymm4, %ymm3, %ymm8
	vpmaddubsw	%ymm4, %ymm14, %ymm4
	vpmaddubsw	%ymm7, %ymm3, %ymm3
	vpmaddubsw	%ymm7, %ymm14, %ymm7
	vmovdqa	160(%rax), %ymm14
	vpaddw	%ymm4, %ymm6, %ymm4
	vpaddw	%ymm3, %ymm2, %ymm2
	vpbroadcastd	8(%rdi), %ymm6
	vmovdqa	128(%rax), %ymm3
	vpaddw	%ymm8, %ymm13, %ymm8
	vpmaddubsw	%ymm6, %ymm3, %ymm13
	vpmaddubsw	%ymm6, %ymm14, %ymm6
	vpaddw	%ymm7, %ymm1, %ymm1
	vpmaddubsw	%ymm15, %ymm3, %ymm7
	vpmaddubsw	%ymm15, %ymm14, %ymm15
	vpaddw	%ymm6, %ymm5, %ymm6
	vpaddw	%ymm7, %ymm11, %ymm7
	vpbroadcastd	8(%rcx), %ymm5
	vpbroadcastd	8(%rdx), %ymm11
	vpaddw	%ymm13, %ymm12, %ymm13
	vpmaddubsw	%ymm5, %ymm3, %ymm12
	vpmaddubsw	%ymm5, %ymm14, %ymm5
	vpaddw	%ymm15, %ymm0, %ymm0
	vpbroadcastd	12(%rsi), %ymm15
	vpmaddubsw	%ymm11, %ymm3, %ymm3
	vpmaddubsw	%ymm11, %ymm14, %ymm11
	vmovdqa	224(%rax), %ymm14
	vpaddw	%ymm5, %ymm4, %ymm5
	vpaddw	%ymm3, %ymm2, %ymm2
	vpbroadcastd	12(%rdi), %ymm4
	vmovdqa	192(%rax), %ymm3
	vpaddw	%ymm12, %ymm8, %ymm12
	vpmaddubsw	%ymm15, %ymm3, %ymm8
	vpmaddubsw	%ymm15, %ymm14, %ymm15
	vpaddw	%ymm11, %ymm1, %ymm1
	vpmaddubsw	%ymm4, %ymm3, %ymm11
	vpmaddubsw	%ymm4, %ymm14, %ymm4
	vpaddw	%ymm11, %ymm13, %ymm11
	vpaddw	%ymm4, %ymm6, %ymm4
	vpbroadcastd	12(%rdx), %ymm13
	vpbroadcastd	12(%rcx), %ymm6
	vpaddw	%ymm8, %ymm7, %ymm8
	vpmaddubsw	%ymm6, %ymm3, %ymm7
	vpmaddubsw	%ymm6, %ymm14, %ymm6
	vpaddw	%ymm15, %ymm0, %ymm0
	vpbroadcastd	16(%rsi), %ymm15
	vpmaddubsw	%ymm13, %ymm3, %ymm3
	vpmaddubsw	%ymm13, %ymm14, %ymm13
	vmovdqa	288(%rax), %ymm14
	vpaddw	%ymm6, %ymm5, %ymm6
	vpaddw	%ymm3, %ymm2, %ymm2
	vpbroadcastd	16(%rdi), %ymm5
	vmovdqa	256(%rax), %ymm3
	vpaddw	%ymm7, %ymm12, %ymm7
	vpaddw	%ymm13, %ymm1, %ymm1
	vpmaddubsw	%ymm15, %ymm3, %ymm12
	vpmaddubsw	%ymm5, %ymm3, %ymm13
	vpmaddubsw	%ymm15, %ymm14, %ymm15
	vpmaddubsw	%ymm5, %ymm14, %ymm5
	vpaddw	%ymm5, %ymm4, %ymm5
	vpaddw	%ymm12, %ymm8, %ymm12
	vpbroadcastd	16(%rcx), %ymm4
	vpbroadcastd	16(%rdx), %ymm8
	vpaddw	%ymm13, %ymm11, %ymm13
	vpmaddubsw	%ymm4, %ymm3, %ymm11
	vpmaddubsw	%ymm4, %ymm14, %ymm4
	vpmaddubsw	%ymm8, %ymm3, %ymm3
	vpmaddubsw	%ymm8, %ymm14, %ymm8
	vpaddw	%ymm11, %ymm7, %ymm11
	vpaddw	%ymm4, %ymm6, %ymm4
	vpbroadcastd	20(%rdi), %ymm7
	vpaddw	%ymm3, %ymm2, %ymm2
	vmovdqa	320(%rax), %ymm3
	vmovdqa	352(%rax), %ymm6
	vpbroadcastd	20(%rsi), %ymm14
	vpaddw	%ymm15, %ymm0, %ymm0
	vpaddw	%ymm8, %ymm1, %ymm1
	vpmaddubsw	%ymm7, %ymm3, %ymm15
	vpmaddubsw	%ymm14, %ymm3, %ymm8
	vpmaddubsw	%ymm7, %ymm6, %ymm7
	vpmaddubsw	%ymm14, %ymm6, %ymm14
	vpaddw	%ymm15, %ymm13, %ymm15
	vpaddw	%ymm8, %ymm12, %ymm8
	vpbroadcastd	20(%rdx), %ymm13
	vpbroadcastd	20(%rcx), %ymm12
	vpaddw	%ymm7, %ymm5, %ymm7
	vpaddw	%ymm14, %ymm0, %ymm0
	vpmaddubsw	%ymm12, %ymm3, %ymm14
	vpmaddubsw	%ymm12, %ymm6, %ymm12
	vpmaddubsw	%ymm13, %ymm3, %ymm3
	vpmaddubsw	%ymm13, %ymm6, %ymm13
	vpaddw	%ymm12, %ymm4, %ymm6
	vpaddw	%ymm3, %ymm2, %ymm5
	vpbroadcastd	24(%rsi), %ymm4
	vmovdqa	416(%rax), %ymm2
	vmovdqa	384(%rax), %ymm3
	vpaddw	%ymm14, %ymm11, %ymm14
	vpbroadcastd	24(%rdi), %ymm11
	vpmaddubsw	%ymm4, %ymm3, %ymm12
	vpmaddubsw	%ymm4, %ymm2, %ymm4
	vpaddw	%ymm13, %ymm1, %ymm1
	vpmaddubsw	%ymm11, %ymm3, %ymm13
	vpmaddubsw	%ymm11, %ymm2, %ymm11
	vpaddw	%ymm13, %ymm15, %ymm13
	vpaddw	%ymm11, %ymm7, %ymm11
	vpbroadcastd	24(%rdx), %ymm15
	vpbroadcastd	24(%rcx), %ymm7
	vpaddw	%ymm12, %ymm8, %ymm12
	vpaddw	%ymm4, %ymm0, %ymm0
	vpmaddubsw	%ymm7, %ymm3, %ymm4
	vpmaddubsw	%ymm7, %ymm2, %ymm7
	vpmaddubsw	%ymm15, %ymm3, %ymm3
	addq	$64, %rdi
	addq	$64, %rsi
	addq	$64, %rcx
	addq	$64, %rdx
	vpmaddubsw	%ymm15, %ymm2, %ymm15
	addq	$512, %rax
	vpaddw	%ymm3, %ymm5, %ymm8
	vpaddw	%ymm4, %ymm14, %ymm4
	vmovdqa	-64(%rax), %ymm3
	vpbroadcastd	-36(%rdi), %ymm5
	vpbroadcastd	-36(%rsi), %ymm14
	vpaddw	%ymm15, %ymm1, %ymm1
	vmovdqa	-32(%rax), %ymm15
	vpaddw	%ymm7, %ymm6, %ymm2
	vpmaddubsw	%ymm5, %ymm3, %ymm7
	vpmaddubsw	%ymm14, %ymm3, %ymm6
	vpmaddubsw	%ymm5, %ymm15, %ymm5
	vpmaddubsw	%ymm14, %ymm15, %ymm14
	vpaddw	%ymm5, %ymm11, %ymm5
	vpaddw	%ymm6, %ymm12, %ymm6
	vpbroadcastd	-36(%rdx), %ymm11
	vpbroadcastd	-36(%rcx), %ymm12
	vpaddw	%ymm7, %ymm13, %ymm7
	vpaddw	%ymm14, %ymm0, %ymm0
	vpmaddubsw	%ymm12, %ymm3, %ymm13
	vpmaddubsw	%ymm11, %ymm3, %ymm3
	vpmaddubsw	%ymm12, %ymm15, %ymm12
	vpmaddubsw	%ymm11, %ymm15, %ymm11
	vpaddw	%ymm11, %ymm1, %ymm11
	vpbroadcastd	-32(%rdi), %ymm1
	vpmaddwd	%ymm9, %ymm7, %ymm7
	vpmaddwd	%ymm9, %ymm5, %ymm5
	vpaddd	%ymm1, %ymm7, %ymm7
	vpaddd	%ymm1, %ymm5, %ymm5
	vpbroadcastd	-32(%rsi), %ymm1
	vpmaddwd	%ymm9, %ymm6, %ymm6
	vpmaddwd	%ymm9, %ymm0, %ymm0
	vpaddd	%ymm1, %ymm6, %ymm6
	vpaddd	%ymm1, %ymm0, %ymm0
	vpbroadcastd	-32(%rcx), %ymm1
	vpaddw	%ymm13, %ymm4, %ymm4
	vpaddw	%ymm12, %ymm2, %ymm2
	vpmaddwd	%ymm9, %ymm4, %ymm4
	vpmaddwd	%ymm9, %ymm2, %ymm2
	vpaddd	%ymm1, %ymm4, %ymm4
	vpaddd	%ymm1, %ymm2, %ymm2
	vpbroadcastd	-32(%rdx), %ymm1
	vpaddw	%ymm3, %ymm8, %ymm3
	vpmaddwd	%ymm9, %ymm11, %ymm11
	vpmaddwd	%ymm9, %ymm3, %ymm3
	vpaddd	%ymm1, %ymm11, %ymm11
	vpaddd	%ymm1, %ymm3, %ymm3
	vbroadcastss	-4(%rdi), %ymm1
	vaddps	%ymm7, %ymm10, %ymm7
	vaddps	%ymm5, %ymm10, %ymm5
	vfmadd213ps	96(%rsp), %ymm1, %ymm5
	vfmadd213ps	224(%rsp), %ymm1, %ymm7
	vbroadcastss	-4(%rsi), %ymm1
	vaddps	%ymm0, %ymm10, %ymm0
	vfmadd213ps	192(%rsp), %ymm1, %ymm0
	vaddps	%ymm6, %ymm10, %ymm6
	vaddps	%ymm4, %ymm10, %ymm4
	vfmadd213ps	(%rsp), %ymm1, %ymm6
	vmovaps	%ymm7, 224(%rsp)
	vmovaps	%ymm5, 96(%rsp)
	vmovaps	%ymm0, 192(%rsp)
	vbroadcastss	-4(%rcx), %ymm0
	vfmadd213ps	160(%rsp), %ymm0, %ymm4
	vaddps	%ymm2, %ymm10, %ymm2
	vaddps	%ymm3, %ymm10, %ymm3
	vmovaps	%ymm6, (%rsp)
	vmovaps	%ymm4, 160(%rsp)
	vaddps	%ymm11, %ymm10, %ymm11
	vfmadd213ps	128(%rsp), %ymm0, %ymm2
	vbroadcastss	-4(%rdx), %ymm0
	vfmadd213ps	64(%rsp), %ymm0, %ymm3
	vfmadd213ps	32(%rsp), %ymm0, %ymm11
	vmovaps	%ymm2, 128(%rsp)
	vmovaps	%ymm3, 64(%rsp)
	vmovaps	%ymm11, 32(%rsp)
	cmpq	%rax, %r8
	jne	.Lgcc_two_100
	vmovaps	%ymm7, %ymm0
.Lgcc_two_99:
	vmovaps	160(%r10), %ymm1
	vmovaps	(%r10), %ymm2
	vfmadd132ps	(%r9), %ymm2, %ymm0
	vmovaps	32(%r10), %ymm2
	vmovaps	%ymm0, (%r10)
	vmovaps	96(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm2, %ymm0
	vmovaps	64(%r10), %ymm2
	vmovaps	%ymm0, 32(%r10)
	vmovaps	(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm2, %ymm0
	vmovaps	96(%r10), %ymm2
	vmovaps	%ymm0, 64(%r10)
	vmovaps	192(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm2, %ymm0
	vmovaps	128(%r10), %ymm2
	vmovaps	%ymm0, 96(%r10)
	vmovaps	160(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm2, %ymm0
	vmovaps	192(%r10), %ymm2
	vmovaps	%ymm0, 128(%r10)
	vmovaps	128(%rsp), %ymm0
	vfmadd132ps	32(%r9), %ymm1, %ymm0
	vmovaps	224(%r10), %ymm1
	vmovaps	%ymm0, 160(%r10)
	vmovaps	64(%rsp), %ymm0
	vfmadd132ps	(%r9), %ymm2, %ymm0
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
.Lgcc_two_101:
	vxorps	%xmm2, %xmm2, %xmm2
	vmovaps	%ymm2, 32(%rsp)
	vmovaps	%ymm2, %ymm0
	vmovaps	%ymm2, 64(%rsp)
	vmovaps	%ymm2, 128(%rsp)
	vmovaps	%ymm2, 160(%rsp)
	vmovaps	%ymm2, 192(%rsp)
	vmovaps	%ymm2, (%rsp)
	vmovaps	%ymm2, 96(%rsp)
	vmovaps	%ymm2, 224(%rsp)
	jmp	.Lgcc_two_99
	.p2align 5
.Lgcc_two_C3:
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.long	-884998144
	.p2align 6
	.globl lin_n1
lin_n1:
.Llin_n1_func_begin20:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$320, %rsp
.Llin_n1_tmp1689:
	movq	16(%rbp), %rax
.Llin_n1_tmp1690:
	vxorps	%xmm1, %xmm1, %xmm1
.Llin_n1_tmp1691:
	vxorps	%xmm13, %xmm13, %xmm13
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm6, %xmm6, %xmm6
	vxorps	%xmm7, %xmm7, %xmm7
	vxorps	%xmm12, %xmm12, %xmm12
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
.Llin_n1_tmp1692:
	subl	%ecx, %r8d
.Llin_n1_tmp1693:
	jle	.Llin_n1_BB20_3
.Llin_n1_tmp1694:
	shlq	$8, %rdx
.Llin_n1_tmp1695:
	movslq	%ecx, %rcx
.Llin_n1_tmp1696:
	movq	%rcx, %r10
	shlq	$9, %r10
	addq	%r10, %rdi
.Llin_n1_tmp1697:
	addq	$480, %rdi
	shlq	$6, %rcx
	addq	%rdx, %rcx
	movq	24(%rsi), %rdx
	addq	%rcx, %rdx
	movq	16(%rsi), %r10
	addq	%rcx, %r10
	movq	8(%rsi), %r11
	addq	%rcx, %r11
	addq	(%rsi), %rcx
	xorl	%esi, %esi
.Llin_n1_tmp1698:
.Llin_n1_tmp1699:
	.p2align	4
.Llin_n1_BB20_2:
	vmovaps	%ymm7, 64(%rsp)
	vmovaps	%ymm9, 96(%rsp)
	vmovaps	%ymm8, 128(%rsp)
	vmovaps	%ymm12, 160(%rsp)
	vmovaps	%ymm4, 192(%rsp)
	vmovaps	%ymm13, 224(%rsp)
	vmovaps	%ymm1, 256(%rsp)
.Llin_n1_tmp1700:
	vpbroadcastd	(%rcx,%rsi), %ymm0
.Llin_n1_tmp1701:
	vmovdqa	-480(%rdi,%rsi,8), %ymm1
.Llin_n1_tmp1702:
	vmovdqa	-448(%rdi,%rsi,8), %ymm2
.Llin_n1_tmp1703:
	vmovdqa	-416(%rdi,%rsi,8), %ymm10
	vmovdqa	-384(%rdi,%rsi,8), %ymm11
.Llin_n1_tmp1704:
	vpmaddubsw	%ymm0, %ymm2, %ymm8
.Llin_n1_tmp1705:
	vpmaddubsw	%ymm0, %ymm1, %ymm0
.Llin_n1_tmp1706:
.Llin_n1_tmp1707:
.Llin_n1_tmp1708:
	vpbroadcastd	(%r11,%rsi), %ymm3
.Llin_n1_tmp1709:
	vpmaddubsw	%ymm3, %ymm2, %ymm9
.Llin_n1_tmp1710:
	vpmaddubsw	%ymm3, %ymm1, %ymm13
.Llin_n1_tmp1711:
.Llin_n1_tmp1712:
.Llin_n1_tmp1713:
	vpbroadcastd	(%r10,%rsi), %ymm3
.Llin_n1_tmp1714:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1715:
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1716:
.Llin_n1_tmp1717:
.Llin_n1_tmp1718:
	vpbroadcastd	(%rdx,%rsi), %ymm12
.Llin_n1_tmp1719:
	vpmaddubsw	%ymm12, %ymm2, %ymm2
.Llin_n1_tmp1720:
	vpmaddubsw	%ymm12, %ymm1, %ymm1
.Llin_n1_tmp1721:
.Llin_n1_tmp1722:
.Llin_n1_tmp1723:
	vpbroadcastd	4(%rcx,%rsi), %ymm12
.Llin_n1_tmp1724:
	vpmaddubsw	%ymm12, %ymm11, %ymm14
.Llin_n1_tmp1725:
	vpaddw	%ymm8, %ymm14, %ymm8
	vpmaddubsw	%ymm12, %ymm10, %ymm12
.Llin_n1_tmp1726:
	vpaddw	%ymm0, %ymm12, %ymm0
.Llin_n1_tmp1727:
.Llin_n1_tmp1728:
.Llin_n1_tmp1729:
	vpbroadcastd	4(%r11,%rsi), %ymm14
.Llin_n1_tmp1730:
	vpmaddubsw	%ymm14, %ymm11, %ymm12
.Llin_n1_tmp1731:
	vpaddw	%ymm9, %ymm12, %ymm12
.Llin_n1_tmp1732:
	vpmaddubsw	%ymm14, %ymm10, %ymm9
.Llin_n1_tmp1733:
	vpaddw	%ymm13, %ymm9, %ymm9
.Llin_n1_tmp1734:
.Llin_n1_tmp1735:
.Llin_n1_tmp1736:
	vpbroadcastd	4(%r10,%rsi), %ymm13
.Llin_n1_tmp1737:
	vpmaddubsw	%ymm13, %ymm11, %ymm14
.Llin_n1_tmp1738:
	vpaddw	%ymm4, %ymm14, %ymm14
.Llin_n1_tmp1739:
	vpmaddubsw	%ymm13, %ymm10, %ymm4
.Llin_n1_tmp1740:
	vpaddw	%ymm3, %ymm4, %ymm13
.Llin_n1_tmp1741:
.Llin_n1_tmp1742:
.Llin_n1_tmp1743:
	vpbroadcastd	4(%rdx,%rsi), %ymm3
.Llin_n1_tmp1744:
	vpmaddubsw	%ymm3, %ymm11, %ymm4
.Llin_n1_tmp1745:
	vpaddw	%ymm2, %ymm4, %ymm11
	vpmaddubsw	%ymm3, %ymm10, %ymm2
.Llin_n1_tmp1746:
	vpaddw	%ymm1, %ymm2, %ymm10
.Llin_n1_tmp1747:
.Llin_n1_tmp1748:
.Llin_n1_tmp1749:
	vmovdqa	-352(%rdi,%rsi,8), %ymm1
	vmovdqa	-320(%rdi,%rsi,8), %ymm2
.Llin_n1_tmp1750:
	vpbroadcastd	8(%rcx,%rsi), %ymm3
.Llin_n1_tmp1751:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1752:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1753:
	vpaddw	%ymm0, %ymm3, %ymm0
.Llin_n1_tmp1754:
.Llin_n1_tmp1755:
.Llin_n1_tmp1756:
	vpbroadcastd	8(%r11,%rsi), %ymm3
.Llin_n1_tmp1757:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1758:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1759:
	vpaddw	%ymm3, %ymm9, %ymm9
.Llin_n1_tmp1760:
.Llin_n1_tmp1761:
.Llin_n1_tmp1762:
	vpbroadcastd	8(%r10,%rsi), %ymm3
.Llin_n1_tmp1763:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1764:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1765:
	vpaddw	%ymm3, %ymm13, %ymm13
.Llin_n1_tmp1766:
.Llin_n1_tmp1767:
.Llin_n1_tmp1768:
	vpbroadcastd	8(%rdx,%rsi), %ymm3
.Llin_n1_tmp1769:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Llin_n1_tmp1770:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Llin_n1_tmp1771:
	vpaddw	%ymm1, %ymm10, %ymm10
.Llin_n1_tmp1772:
.Llin_n1_tmp1773:
.Llin_n1_tmp1774:
	vmovdqa	-288(%rdi,%rsi,8), %ymm1
.Llin_n1_tmp1775:
	vmovdqa	-256(%rdi,%rsi,8), %ymm2
.Llin_n1_tmp1776:
	vpbroadcastd	12(%rcx,%rsi), %ymm3
.Llin_n1_tmp1777:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1778:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1779:
	vpaddw	%ymm0, %ymm3, %ymm0
.Llin_n1_tmp1780:
.Llin_n1_tmp1781:
.Llin_n1_tmp1782:
	vpbroadcastd	12(%r11,%rsi), %ymm3
.Llin_n1_tmp1783:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1784:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1785:
	vpaddw	%ymm3, %ymm9, %ymm9
.Llin_n1_tmp1786:
.Llin_n1_tmp1787:
.Llin_n1_tmp1788:
	vpbroadcastd	12(%r10,%rsi), %ymm3
.Llin_n1_tmp1789:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1790:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1791:
	vpaddw	%ymm3, %ymm13, %ymm13
.Llin_n1_tmp1792:
.Llin_n1_tmp1793:
.Llin_n1_tmp1794:
	vpbroadcastd	12(%rdx,%rsi), %ymm3
.Llin_n1_tmp1795:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Llin_n1_tmp1796:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Llin_n1_tmp1797:
	vpaddw	%ymm1, %ymm10, %ymm10
.Llin_n1_tmp1798:
.Llin_n1_tmp1799:
.Llin_n1_tmp1800:
	vmovdqa	-224(%rdi,%rsi,8), %ymm1
.Llin_n1_tmp1801:
	vmovdqa	-192(%rdi,%rsi,8), %ymm2
.Llin_n1_tmp1802:
	vpbroadcastd	16(%rcx,%rsi), %ymm3
.Llin_n1_tmp1803:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1804:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1805:
	vpaddw	%ymm0, %ymm3, %ymm0
.Llin_n1_tmp1806:
.Llin_n1_tmp1807:
.Llin_n1_tmp1808:
	vpbroadcastd	16(%r11,%rsi), %ymm3
.Llin_n1_tmp1809:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1810:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1811:
	vpaddw	%ymm3, %ymm9, %ymm9
.Llin_n1_tmp1812:
.Llin_n1_tmp1813:
.Llin_n1_tmp1814:
	vpbroadcastd	16(%r10,%rsi), %ymm3
.Llin_n1_tmp1815:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1816:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1817:
	vpaddw	%ymm3, %ymm13, %ymm13
.Llin_n1_tmp1818:
.Llin_n1_tmp1819:
.Llin_n1_tmp1820:
	vpbroadcastd	16(%rdx,%rsi), %ymm3
.Llin_n1_tmp1821:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Llin_n1_tmp1822:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Llin_n1_tmp1823:
	vpaddw	%ymm1, %ymm10, %ymm10
.Llin_n1_tmp1824:
.Llin_n1_tmp1825:
.Llin_n1_tmp1826:
	vmovdqa	-160(%rdi,%rsi,8), %ymm1
.Llin_n1_tmp1827:
	vmovdqa	-128(%rdi,%rsi,8), %ymm2
.Llin_n1_tmp1828:
	vpbroadcastd	20(%rcx,%rsi), %ymm3
.Llin_n1_tmp1829:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1830:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1831:
	vpaddw	%ymm0, %ymm3, %ymm0
.Llin_n1_tmp1832:
.Llin_n1_tmp1833:
.Llin_n1_tmp1834:
	vpbroadcastd	20(%r11,%rsi), %ymm3
.Llin_n1_tmp1835:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1836:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1837:
	vpaddw	%ymm3, %ymm9, %ymm9
.Llin_n1_tmp1838:
.Llin_n1_tmp1839:
.Llin_n1_tmp1840:
	vpbroadcastd	20(%r10,%rsi), %ymm3
.Llin_n1_tmp1841:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Llin_n1_tmp1842:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Llin_n1_tmp1843:
	vpaddw	%ymm3, %ymm13, %ymm13
.Llin_n1_tmp1844:
.Llin_n1_tmp1845:
.Llin_n1_tmp1846:
	vpbroadcastd	20(%rdx,%rsi), %ymm3
.Llin_n1_tmp1847:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Llin_n1_tmp1848:
	vpaddw	%ymm2, %ymm11, %ymm15
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Llin_n1_tmp1849:
	vpaddw	%ymm1, %ymm10, %ymm11
.Llin_n1_tmp1850:
.Llin_n1_tmp1851:
.Llin_n1_tmp1852:
	vmovdqa	-96(%rdi,%rsi,8), %ymm4
	vmovaps	%ymm6, %ymm7
	vmovdqa	-64(%rdi,%rsi,8), %ymm5
.Llin_n1_tmp1853:
	vpbroadcastd	24(%rcx,%rsi), %ymm1
.Llin_n1_tmp1854:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Llin_n1_tmp1855:
	vpaddw	%ymm2, %ymm8, %ymm8
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Llin_n1_tmp1856:
	vpaddw	%ymm0, %ymm1, %ymm1
.Llin_n1_tmp1857:
.Llin_n1_tmp1858:
.Llin_n1_tmp1859:
	vpbroadcastd	24(%r11,%rsi), %ymm0
.Llin_n1_tmp1860:
	vpmaddubsw	%ymm0, %ymm5, %ymm2
.Llin_n1_tmp1861:
	vpaddw	%ymm2, %ymm12, %ymm12
	vpmaddubsw	%ymm0, %ymm4, %ymm0
.Llin_n1_tmp1862:
	vpaddw	%ymm0, %ymm9, %ymm2
.Llin_n1_tmp1863:
.Llin_n1_tmp1864:
.Llin_n1_tmp1865:
	vpbroadcastd	24(%r10,%rsi), %ymm0
.Llin_n1_tmp1866:
	vpmaddubsw	%ymm0, %ymm5, %ymm3
.Llin_n1_tmp1867:
	vpaddw	%ymm3, %ymm14, %ymm3
.Llin_n1_tmp1868:
	vpmaddubsw	%ymm0, %ymm4, %ymm0
.Llin_n1_tmp1869:
	vpaddw	%ymm0, %ymm13, %ymm10
.Llin_n1_tmp1870:
.Llin_n1_tmp1871:
.Llin_n1_tmp1872:
	vpbroadcastd	24(%rdx,%rsi), %ymm9
.Llin_n1_tmp1873:
	vpmaddubsw	%ymm9, %ymm5, %ymm0
.Llin_n1_tmp1874:
	vpaddw	%ymm0, %ymm15, %ymm0
.Llin_n1_tmp1875:
	vpmaddubsw	%ymm9, %ymm4, %ymm4
.Llin_n1_tmp1876:
	vpaddw	%ymm4, %ymm11, %ymm14
.Llin_n1_tmp1877:
	vmovdqa	-32(%rdi,%rsi,8), %ymm4
.Llin_n1_tmp1878:
	vmovdqa	(%rdi,%rsi,8), %ymm5
.Llin_n1_tmp1879:
	vpbroadcastd	28(%rcx,%rsi), %ymm9
.Llin_n1_tmp1880:
	vpmaddubsw	%ymm9, %ymm5, %ymm11
.Llin_n1_tmp1881:
	vpaddw	%ymm8, %ymm11, %ymm8
	vpmaddubsw	%ymm9, %ymm4, %ymm9
.Llin_n1_tmp1882:
	vpaddw	%ymm1, %ymm9, %ymm9
.Llin_n1_tmp1883:
	vpbroadcastd	28(%r11,%rsi), %ymm1
.Llin_n1_tmp1884:
	vpmaddubsw	%ymm1, %ymm5, %ymm11
.Llin_n1_tmp1885:
	vpaddw	%ymm12, %ymm11, %ymm11
.Llin_n1_tmp1886:
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Llin_n1_tmp1887:
	vpaddw	%ymm2, %ymm1, %ymm15
.Llin_n1_tmp1888:
	vpbroadcastd	28(%r10,%rsi), %ymm1
.Llin_n1_tmp1889:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Llin_n1_tmp1890:
	vpaddw	%ymm3, %ymm2, %ymm3
	vmovaps	224(%rsp), %ymm13
.Llin_n1_tmp1891:
.Llin_n1_tmp1892:
.Llin_n1_tmp1893:
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Llin_n1_tmp1894:
	vpaddw	%ymm1, %ymm10, %ymm6
.Llin_n1_tmp1895:
	vpbroadcastd	28(%rdx,%rsi), %ymm1
.Llin_n1_tmp1896:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Llin_n1_tmp1897:
	vmovaps	%ymm7, %ymm10
	vmovaps	64(%rsp), %ymm7
	vmovaps	160(%rsp), %ymm12
	vpaddw	%ymm0, %ymm2, %ymm2
.Llin_n1_tmp1898:
	vpmaddubsw	%ymm1, %ymm4, %ymm0
.Llin_n1_tmp1899:
	vmovaps	192(%rsp), %ymm4
.Llin_n1_tmp1900:
.Llin_n1_tmp1901:
.Llin_n1_tmp1902:
.Llin_n1_tmp1903:
	vmovaps	%ymm11, (%rsp)
.Llin_n1_tmp1904:
	vmovaps	%ymm3, 32(%rsp)
.Llin_n1_tmp1905:
	vpaddw	%ymm0, %ymm14, %ymm14
.Llin_n1_tmp1906:
	vpbroadcastd	32(%rcx,%rsi), %ymm0
.Llin_n1_tmp1907:
.Llin_n1_tmp1908:
.Llin_n1_tmp1909:
	vmovdqa	%ymm2, %ymm11
	vpbroadcastw	.Llin_n1_CPI20_2(%rip), %ymm3
.Llin_n1_tmp1910:
	vpmaddwd	%ymm3, %ymm9, %ymm1
.Llin_n1_tmp1911:
	vmovaps	96(%rsp), %ymm9
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_n1_tmp1912:
	vpmaddwd	%ymm3, %ymm8, %ymm2
	vmovaps	128(%rsp), %ymm8
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_n1_tmp1913:
.Llin_n1_tmp1914:
	vbroadcastss	60(%rcx,%rsi), %ymm2
.Llin_n1_tmp1915:
	vbroadcastss	.Llin_n1_CPI20_1(%rip), %ymm5
.Llin_n1_tmp1916:
	vaddps	%ymm5, %ymm1, %ymm1
.Llin_n1_tmp1917:
	vfmadd231ps	%ymm1, %ymm2, %ymm9
.Llin_n1_tmp1918:
.Llin_n1_tmp1919:
	vaddps	%ymm5, %ymm0, %ymm0
.Llin_n1_tmp1920:
	vfmadd231ps	%ymm0, %ymm2, %ymm8
.Llin_n1_tmp1921:
	vpbroadcastd	32(%r11,%rsi), %ymm0
.Llin_n1_tmp1922:
	vpmaddwd	%ymm3, %ymm15, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_n1_tmp1923:
	vpmaddwd	(%rsp), %ymm3, %ymm2
.Llin_n1_tmp1924:
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_n1_tmp1925:
	vbroadcastss	60(%r11,%rsi), %ymm2
.Llin_n1_tmp1926:
.Llin_n1_tmp1927:
	vaddps	%ymm5, %ymm1, %ymm1
.Llin_n1_tmp1928:
	vfmadd231ps	%ymm1, %ymm2, %ymm12
.Llin_n1_tmp1929:
.Llin_n1_tmp1930:
	vaddps	%ymm5, %ymm0, %ymm0
.Llin_n1_tmp1931:
	vfmadd231ps	%ymm0, %ymm2, %ymm7
.Llin_n1_tmp1932:
	vpbroadcastd	32(%r10,%rsi), %ymm0
.Llin_n1_tmp1933:
	vpmaddwd	%ymm3, %ymm6, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_n1_tmp1934:
	vpmaddwd	32(%rsp), %ymm3, %ymm2
.Llin_n1_tmp1935:
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_n1_tmp1936:
.Llin_n1_tmp1937:
	vbroadcastss	60(%r10,%rsi), %ymm2
.Llin_n1_tmp1938:
	vaddps	%ymm5, %ymm1, %ymm1
.Llin_n1_tmp1939:
	vfmadd231ps	%ymm1, %ymm2, %ymm10
.Llin_n1_tmp1940:
	vmovaps	%ymm10, %ymm6
.Llin_n1_tmp1941:
.Llin_n1_tmp1942:
	vaddps	%ymm5, %ymm0, %ymm0
.Llin_n1_tmp1943:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Llin_n1_tmp1944:
	vpbroadcastd	32(%rdx,%rsi), %ymm0
.Llin_n1_tmp1945:
	vpmaddwd	%ymm3, %ymm14, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_n1_tmp1946:
	vpmaddwd	%ymm3, %ymm11, %ymm2
.Llin_n1_tmp1947:
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_n1_tmp1948:
	vbroadcastss	60(%rdx,%rsi), %ymm2
.Llin_n1_tmp1949:
.Llin_n1_tmp1950:
	vaddps	%ymm5, %ymm1, %ymm1
.Llin_n1_tmp1951:
	vfmadd231ps	%ymm1, %ymm2, %ymm13
.Llin_n1_tmp1952:
	vmovaps	256(%rsp), %ymm1
.Llin_n1_tmp1953:
.Llin_n1_tmp1954:
	vaddps	%ymm5, %ymm0, %ymm0
.Llin_n1_tmp1955:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Llin_n1_tmp1956:
	addq	$64, %rsi
	addl	$-1, %r8d
.Llin_n1_tmp1957:
	jne	.Llin_n1_BB20_2
.Llin_n1_tmp1958:
.Llin_n1_BB20_3:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, (%rax)
.Llin_n1_tmp1959:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	32(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Llin_n1_tmp1960:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	64(%rax), %ymm12, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Llin_n1_tmp1961:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	96(%rax), %ymm7, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Llin_n1_tmp1962:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	128(%rax), %ymm6, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Llin_n1_tmp1963:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Llin_n1_tmp1964:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	192(%rax), %ymm13, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Llin_n1_tmp1965:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Llin_n1_tmp1966:
	movq	%rbp, %rsp
	popq	%rbp
	vzeroupper
.Llin_n1_tmp1967:
	retq
.Llin_n1_tmp1968:
.Llin_n1_func_end20:
	.p2align 5
.Llin_n1_CPI20_1:
	.long	0xcb400000
	.p2align 5
.Llin_n1_CPI20_2:
	.short	1
	.p2align 6
	.globl lin_pair
lin_pair:
.Llin_pair_func_begin19:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$320, %rsp
.Llin_pair_tmp1831:
	movq	16(%rbp), %rax
.Llin_pair_tmp1832:
	vxorps	%xmm1, %xmm1, %xmm1
.Llin_pair_tmp1833:
	vxorps	%xmm3, %xmm3, %xmm3
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm5, %xmm5, %xmm5
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, 32(%rsp)
	vmovaps	%ymm0, (%rsp)
.Llin_pair_tmp1834:
	subl	%ecx, %r8d
.Llin_pair_tmp1835:
	jle	.Llin_pair_BB19_3
.Llin_pair_tmp1836:
	shlq	$8, %rdx
.Llin_pair_tmp1837:
	movslq	%ecx, %rcx
.Llin_pair_tmp1838:
	movq	%rcx, %r10
	shlq	$9, %r10
	addq	%r10, %rdi
.Llin_pair_tmp1839:
	addq	$480, %rdi
	shlq	$6, %rcx
	addq	%rdx, %rcx
	movq	24(%rsi), %rdx
	addq	%rcx, %rdx
	movq	16(%rsi), %r10
	addq	%rcx, %r10
	movq	8(%rsi), %r11
	addq	%rcx, %r11
	addq	(%rsi), %rcx
	xorl	%esi, %esi
.Llin_pair_tmp1840:
	vmovaps	%ymm0, 32(%rsp)
	vmovaps	%ymm0, (%rsp)
	vpbroadcastw	.Llin_pair_CPI19_2(%rip), %ymm7
.Llin_pair_tmp1841:
	.p2align	4
.Llin_pair_BB19_2:
	vmovaps	%ymm9, 96(%rsp)
	vmovaps	%ymm8, 128(%rsp)
	vmovaps	%ymm5, 160(%rsp)
	vmovaps	%ymm4, 192(%rsp)
	vmovaps	%ymm3, 224(%rsp)
	vmovaps	%ymm1, 256(%rsp)
.Llin_pair_tmp1842:
	vpbroadcastd	(%rcx,%rsi), %ymm1
.Llin_pair_tmp1843:
	vmovdqa	-480(%rdi,%rsi,8), %ymm0
.Llin_pair_tmp1844:
	vmovdqa	-448(%rdi,%rsi,8), %ymm4
.Llin_pair_tmp1845:
	vmovdqa	-416(%rdi,%rsi,8), %ymm11
	vmovdqa	-384(%rdi,%rsi,8), %ymm10
.Llin_pair_tmp1846:
	vpmaddubsw	%ymm1, %ymm0, %ymm2
.Llin_pair_tmp1847:
	vpmaddubsw	%ymm1, %ymm4, %ymm3
.Llin_pair_tmp1848:
.Llin_pair_tmp1849:
.Llin_pair_tmp1850:
	vpbroadcastd	(%r11,%rsi), %ymm5
.Llin_pair_tmp1851:
	vpmaddubsw	%ymm5, %ymm0, %ymm1
.Llin_pair_tmp1852:
.Llin_pair_tmp1853:
	vpmaddubsw	%ymm5, %ymm4, %ymm12
	vpbroadcastd	(%r10,%rsi), %ymm5
.Llin_pair_tmp1854:
.Llin_pair_tmp1855:
.Llin_pair_tmp1856:
	vpmaddubsw	%ymm5, %ymm0, %ymm14
	vpmaddubsw	%ymm5, %ymm4, %ymm15
.Llin_pair_tmp1857:
.Llin_pair_tmp1858:
.Llin_pair_tmp1859:
	vpbroadcastd	(%rdx,%rsi), %ymm5
.Llin_pair_tmp1860:
.Llin_pair_tmp1861:
.Llin_pair_tmp1862:
	vpmaddubsw	%ymm5, %ymm0, %ymm9
	vpmaddubsw	%ymm5, %ymm4, %ymm0
.Llin_pair_tmp1863:
.Llin_pair_tmp1864:
.Llin_pair_tmp1865:
	vpbroadcastd	4(%rcx,%rsi), %ymm4
.Llin_pair_tmp1866:
.Llin_pair_tmp1867:
	vpmaddubsw	%ymm4, %ymm11, %ymm5
	vpmaddubsw	%ymm4, %ymm10, %ymm4
.Llin_pair_tmp1868:
.Llin_pair_tmp1869:
	vpaddw	%ymm2, %ymm5, %ymm8
	vpaddw	%ymm3, %ymm4, %ymm13
.Llin_pair_tmp1870:
	vpbroadcastd	4(%r11,%rsi), %ymm2
.Llin_pair_tmp1871:
.Llin_pair_tmp1872:
.Llin_pair_tmp1873:
	vpmaddubsw	%ymm2, %ymm11, %ymm3
	vpmaddubsw	%ymm2, %ymm10, %ymm2
.Llin_pair_tmp1874:
.Llin_pair_tmp1875:
	vpaddw	%ymm1, %ymm3, %ymm1
.Llin_pair_tmp1876:
	vpbroadcastd	4(%r10,%rsi), %ymm3
.Llin_pair_tmp1877:
	vpaddw	%ymm2, %ymm12, %ymm4
.Llin_pair_tmp1878:
.Llin_pair_tmp1879:
	vpmaddubsw	%ymm3, %ymm11, %ymm2
	vpmaddubsw	%ymm3, %ymm10, %ymm3
.Llin_pair_tmp1880:
.Llin_pair_tmp1881:
.Llin_pair_tmp1882:
	vpaddw	%ymm2, %ymm14, %ymm2
.Llin_pair_tmp1883:
	vpaddw	%ymm3, %ymm15, %ymm15
.Llin_pair_tmp1884:
.Llin_pair_tmp1885:
	vpbroadcastd	4(%rdx,%rsi), %ymm3
.Llin_pair_tmp1886:
	vpmaddubsw	%ymm3, %ymm11, %ymm5
.Llin_pair_tmp1887:
.Llin_pair_tmp1888:
	vpmaddubsw	%ymm3, %ymm10, %ymm3
.Llin_pair_tmp1889:
.Llin_pair_tmp1890:
	vpaddw	%ymm5, %ymm9, %ymm9
.Llin_pair_tmp1891:
	vpaddw	%ymm0, %ymm3, %ymm12
.Llin_pair_tmp1892:
	vmovdqa	-352(%rdi,%rsi,8), %ymm0
.Llin_pair_tmp1893:
	vpbroadcastd	8(%rcx,%rsi), %ymm3
.Llin_pair_tmp1894:
.Llin_pair_tmp1895:
	vmovdqa	-320(%rdi,%rsi,8), %ymm5
.Llin_pair_tmp1896:
	vpmaddubsw	%ymm3, %ymm0, %ymm10
	vpmaddubsw	%ymm3, %ymm5, %ymm11
.Llin_pair_tmp1897:
.Llin_pair_tmp1898:
.Llin_pair_tmp1899:
	vpaddw	%ymm8, %ymm10, %ymm3
.Llin_pair_tmp1900:
	vpaddw	%ymm13, %ymm11, %ymm13
.Llin_pair_tmp1901:
.Llin_pair_tmp1902:
	vpbroadcastd	8(%r11,%rsi), %ymm8
.Llin_pair_tmp1903:
	vpmaddubsw	%ymm8, %ymm0, %ymm10
.Llin_pair_tmp1904:
.Llin_pair_tmp1905:
	vpmaddubsw	%ymm8, %ymm5, %ymm8
.Llin_pair_tmp1906:
.Llin_pair_tmp1907:
	vpaddw	%ymm1, %ymm10, %ymm14
	vpaddw	%ymm4, %ymm8, %ymm10
.Llin_pair_tmp1908:
.Llin_pair_tmp1909:
	vpbroadcastd	8(%r10,%rsi), %ymm1
.Llin_pair_tmp1910:
.Llin_pair_tmp1911:
	vpmaddubsw	%ymm1, %ymm0, %ymm4
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Llin_pair_tmp1912:
.Llin_pair_tmp1913:
	vpaddw	%ymm2, %ymm4, %ymm8
	vpaddw	%ymm1, %ymm15, %ymm11
.Llin_pair_tmp1914:
	vpbroadcastd	8(%rdx,%rsi), %ymm1
.Llin_pair_tmp1915:
.Llin_pair_tmp1916:
.Llin_pair_tmp1917:
	vpmaddubsw	%ymm1, %ymm0, %ymm0
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Llin_pair_tmp1918:
.Llin_pair_tmp1919:
	vpaddw	%ymm0, %ymm9, %ymm0
.Llin_pair_tmp1920:
	vpaddw	%ymm1, %ymm12, %ymm1
.Llin_pair_tmp1921:
	vmovdqa	-288(%rdi,%rsi,8), %ymm15
.Llin_pair_tmp1922:
.Llin_pair_tmp1923:
	vmovdqa	-256(%rdi,%rsi,8), %ymm5
.Llin_pair_tmp1924:
	vpbroadcastd	12(%rcx,%rsi), %ymm2
.Llin_pair_tmp1925:
.Llin_pair_tmp1926:
	vpmaddubsw	%ymm2, %ymm15, %ymm4
	vpmaddubsw	%ymm2, %ymm5, %ymm2
.Llin_pair_tmp1927:
.Llin_pair_tmp1928:
	vpaddw	%ymm3, %ymm4, %ymm12
	vpaddw	%ymm2, %ymm13, %ymm13
.Llin_pair_tmp1929:
	vpbroadcastd	12(%r11,%rsi), %ymm2
.Llin_pair_tmp1930:
.Llin_pair_tmp1931:
.Llin_pair_tmp1932:
	vpmaddubsw	%ymm2, %ymm15, %ymm3
	vpmaddubsw	%ymm2, %ymm5, %ymm2
.Llin_pair_tmp1933:
.Llin_pair_tmp1934:
	vpaddw	%ymm3, %ymm14, %ymm9
.Llin_pair_tmp1935:
	vpbroadcastd	12(%r10,%rsi), %ymm3
.Llin_pair_tmp1936:
	vpaddw	%ymm2, %ymm10, %ymm4
.Llin_pair_tmp1937:
.Llin_pair_tmp1938:
	vpmaddubsw	%ymm3, %ymm15, %ymm2
	vpmaddubsw	%ymm3, %ymm5, %ymm3
.Llin_pair_tmp1939:
.Llin_pair_tmp1940:
.Llin_pair_tmp1941:
	vpaddw	%ymm2, %ymm8, %ymm2
.Llin_pair_tmp1942:
	vpaddw	%ymm3, %ymm11, %ymm3
.Llin_pair_tmp1943:
.Llin_pair_tmp1944:
	vpbroadcastd	12(%rdx,%rsi), %ymm8
.Llin_pair_tmp1945:
	vpmaddubsw	%ymm8, %ymm15, %ymm10
.Llin_pair_tmp1946:
.Llin_pair_tmp1947:
	vpmaddubsw	%ymm8, %ymm5, %ymm5
.Llin_pair_tmp1948:
.Llin_pair_tmp1949:
	vpaddw	%ymm0, %ymm10, %ymm0
.Llin_pair_tmp1950:
	vpaddw	%ymm1, %ymm5, %ymm1
.Llin_pair_tmp1951:
	vmovdqa	-224(%rdi,%rsi,8), %ymm5
.Llin_pair_tmp1952:
	vpbroadcastd	16(%rcx,%rsi), %ymm8
.Llin_pair_tmp1953:
.Llin_pair_tmp1954:
	vmovdqa	-192(%rdi,%rsi,8), %ymm14
.Llin_pair_tmp1955:
	vpmaddubsw	%ymm8, %ymm5, %ymm10
	vpmaddubsw	%ymm8, %ymm14, %ymm8
.Llin_pair_tmp1956:
.Llin_pair_tmp1957:
.Llin_pair_tmp1958:
	vpaddw	%ymm12, %ymm10, %ymm12
.Llin_pair_tmp1959:
	vpaddw	%ymm13, %ymm8, %ymm13
.Llin_pair_tmp1960:
.Llin_pair_tmp1961:
	vpbroadcastd	16(%r11,%rsi), %ymm8
.Llin_pair_tmp1962:
	vpmaddubsw	%ymm8, %ymm5, %ymm10
.Llin_pair_tmp1963:
.Llin_pair_tmp1964:
	vpmaddubsw	%ymm8, %ymm14, %ymm8
.Llin_pair_tmp1965:
.Llin_pair_tmp1966:
	vpaddw	%ymm9, %ymm10, %ymm9
.Llin_pair_tmp1967:
	vpaddw	%ymm4, %ymm8, %ymm10
.Llin_pair_tmp1968:
.Llin_pair_tmp1969:
	vpbroadcastd	16(%r10,%rsi), %ymm4
.Llin_pair_tmp1970:
.Llin_pair_tmp1971:
	vpmaddubsw	%ymm4, %ymm5, %ymm8
	vpmaddubsw	%ymm4, %ymm14, %ymm4
.Llin_pair_tmp1972:
.Llin_pair_tmp1973:
	vpaddw	%ymm2, %ymm8, %ymm8
.Llin_pair_tmp1974:
	vpaddw	%ymm3, %ymm4, %ymm11
.Llin_pair_tmp1975:
	vpbroadcastd	16(%rdx,%rsi), %ymm2
.Llin_pair_tmp1976:
.Llin_pair_tmp1977:
.Llin_pair_tmp1978:
	vpmaddubsw	%ymm2, %ymm5, %ymm3
	vpmaddubsw	%ymm2, %ymm14, %ymm2
.Llin_pair_tmp1979:
.Llin_pair_tmp1980:
	vpaddw	%ymm0, %ymm3, %ymm0
.Llin_pair_tmp1981:
	vpaddw	%ymm1, %ymm2, %ymm1
.Llin_pair_tmp1982:
	vmovdqa	-160(%rdi,%rsi,8), %ymm5
.Llin_pair_tmp1983:
.Llin_pair_tmp1984:
	vmovdqa	-128(%rdi,%rsi,8), %ymm14
.Llin_pair_tmp1985:
	vpbroadcastd	20(%rcx,%rsi), %ymm2
.Llin_pair_tmp1986:
.Llin_pair_tmp1987:
	vpmaddubsw	%ymm2, %ymm5, %ymm3
	vpmaddubsw	%ymm2, %ymm14, %ymm2
.Llin_pair_tmp1988:
.Llin_pair_tmp1989:
	vpaddw	%ymm3, %ymm12, %ymm12
.Llin_pair_tmp1990:
	vpaddw	%ymm2, %ymm13, %ymm13
.Llin_pair_tmp1991:
	vpbroadcastd	20(%r11,%rsi), %ymm2
.Llin_pair_tmp1992:
.Llin_pair_tmp1993:
.Llin_pair_tmp1994:
	vpmaddubsw	%ymm2, %ymm5, %ymm3
	vpmaddubsw	%ymm2, %ymm14, %ymm2
.Llin_pair_tmp1995:
.Llin_pair_tmp1996:
	vpaddw	%ymm3, %ymm9, %ymm9
.Llin_pair_tmp1997:
	vpbroadcastd	20(%r10,%rsi), %ymm3
.Llin_pair_tmp1998:
	vpaddw	%ymm2, %ymm10, %ymm4
.Llin_pair_tmp1999:
.Llin_pair_tmp2000:
	vpmaddubsw	%ymm3, %ymm5, %ymm2
	vpmaddubsw	%ymm3, %ymm14, %ymm3
.Llin_pair_tmp2001:
.Llin_pair_tmp2002:
.Llin_pair_tmp2003:
	vpaddw	%ymm2, %ymm8, %ymm2
.Llin_pair_tmp2004:
	vpaddw	%ymm3, %ymm11, %ymm3
.Llin_pair_tmp2005:
.Llin_pair_tmp2006:
	vpbroadcastd	20(%rdx,%rsi), %ymm8
.Llin_pair_tmp2007:
	vpmaddubsw	%ymm8, %ymm5, %ymm5
.Llin_pair_tmp2008:
.Llin_pair_tmp2009:
	vpmaddubsw	%ymm8, %ymm14, %ymm8
.Llin_pair_tmp2010:
.Llin_pair_tmp2011:
	vpaddw	%ymm0, %ymm5, %ymm0
.Llin_pair_tmp2012:
	vpaddw	%ymm1, %ymm8, %ymm1
.Llin_pair_tmp2013:
	vmovdqa	-96(%rdi,%rsi,8), %ymm5
.Llin_pair_tmp2014:
	vpbroadcastd	24(%rcx,%rsi), %ymm10
.Llin_pair_tmp2015:
.Llin_pair_tmp2016:
	vmovdqa	-64(%rdi,%rsi,8), %ymm8
.Llin_pair_tmp2017:
	vpmaddubsw	%ymm10, %ymm5, %ymm11
	vpmaddubsw	%ymm10, %ymm8, %ymm14
.Llin_pair_tmp2018:
.Llin_pair_tmp2019:
.Llin_pair_tmp2020:
	vpaddw	%ymm12, %ymm11, %ymm10
.Llin_pair_tmp2021:
	vpaddw	%ymm13, %ymm14, %ymm14
.Llin_pair_tmp2022:
.Llin_pair_tmp2023:
	vpbroadcastd	24(%r11,%rsi), %ymm11
.Llin_pair_tmp2024:
	vpmaddubsw	%ymm11, %ymm5, %ymm12
.Llin_pair_tmp2025:
.Llin_pair_tmp2026:
	vpmaddubsw	%ymm11, %ymm8, %ymm11
.Llin_pair_tmp2027:
.Llin_pair_tmp2028:
	vpaddw	%ymm9, %ymm12, %ymm9
.Llin_pair_tmp2029:
	vpaddw	%ymm4, %ymm11, %ymm11
.Llin_pair_tmp2030:
.Llin_pair_tmp2031:
	vpbroadcastd	24(%r10,%rsi), %ymm4
.Llin_pair_tmp2032:
.Llin_pair_tmp2033:
	vpmaddubsw	%ymm4, %ymm5, %ymm12
	vpmaddubsw	%ymm4, %ymm8, %ymm4
.Llin_pair_tmp2034:
.Llin_pair_tmp2035:
	vpaddw	%ymm2, %ymm12, %ymm15
	vpaddw	%ymm3, %ymm4, %ymm12
.Llin_pair_tmp2036:
	vpbroadcastd	24(%rdx,%rsi), %ymm2
.Llin_pair_tmp2037:
.Llin_pair_tmp2038:
.Llin_pair_tmp2039:
	vpmaddubsw	%ymm2, %ymm5, %ymm3
	vpmaddubsw	%ymm2, %ymm8, %ymm2
.Llin_pair_tmp2040:
.Llin_pair_tmp2041:
	vpaddw	%ymm0, %ymm3, %ymm13
	vpaddw	%ymm1, %ymm2, %ymm8
.Llin_pair_tmp2042:
	vmovdqa	-32(%rdi,%rsi,8), %ymm2
.Llin_pair_tmp2043:
.Llin_pair_tmp2044:
	vmovdqa	(%rdi,%rsi,8), %ymm3
.Llin_pair_tmp2045:
	vpbroadcastd	28(%rcx,%rsi), %ymm0
.Llin_pair_tmp2046:
.Llin_pair_tmp2047:
	vpmaddubsw	%ymm0, %ymm2, %ymm1
	vpmaddubsw	%ymm0, %ymm3, %ymm0
.Llin_pair_tmp2048:
.Llin_pair_tmp2049:
	vpaddw	%ymm1, %ymm10, %ymm1
.Llin_pair_tmp2050:
	vpaddw	%ymm0, %ymm14, %ymm0
.Llin_pair_tmp2051:
	vpbroadcastd	28(%r11,%rsi), %ymm4
.Llin_pair_tmp2052:
.Llin_pair_tmp2053:
.Llin_pair_tmp2054:
	vpmaddubsw	%ymm4, %ymm2, %ymm5
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Llin_pair_tmp2055:
.Llin_pair_tmp2056:
	vpaddw	%ymm5, %ymm9, %ymm6
.Llin_pair_tmp2057:
	vmovaps	96(%rsp), %ymm9
	vpbroadcastd	28(%r10,%rsi), %ymm5
.Llin_pair_tmp2058:
	vpaddw	%ymm4, %ymm11, %ymm14
.Llin_pair_tmp2059:
.Llin_pair_tmp2060:
	vmovaps	%ymm6, 64(%rsp)
.Llin_pair_tmp2061:
	vpmaddubsw	%ymm5, %ymm2, %ymm4
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Llin_pair_tmp2062:
.Llin_pair_tmp2063:
.Llin_pair_tmp2064:
	vpaddw	%ymm4, %ymm15, %ymm11
.Llin_pair_tmp2065:
	vpbroadcastd	28(%rdx,%rsi), %ymm4
.Llin_pair_tmp2066:
	vpaddw	%ymm5, %ymm12, %ymm15
	vmovaps	160(%rsp), %ymm5
	vpmaddubsw	%ymm4, %ymm2, %ymm2
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vmovaps	192(%rsp), %ymm4
.Llin_pair_tmp2067:
.Llin_pair_tmp2068:
.Llin_pair_tmp2069:
.Llin_pair_tmp2070:
	vpaddw	%ymm2, %ymm13, %ymm13
.Llin_pair_tmp2071:
	vpaddw	%ymm3, %ymm8, %ymm12
.Llin_pair_tmp2072:
	vmovaps	128(%rsp), %ymm8
	vmovaps	224(%rsp), %ymm3
.Llin_pair_tmp2073:
	vpbroadcastd	32(%rcx,%rsi), %ymm2
.Llin_pair_tmp2074:
.Llin_pair_tmp2075:
.Llin_pair_tmp2076:
	vpmaddwd	%ymm7, %ymm1, %ymm1
	vpaddd	%ymm2, %ymm1, %ymm1
.Llin_pair_tmp2077:
	vpmaddwd	%ymm7, %ymm0, %ymm0
	vpaddd	%ymm2, %ymm0, %ymm0
.Llin_pair_tmp2078:
.Llin_pair_tmp2079:
	vbroadcastss	60(%rcx,%rsi), %ymm2
.Llin_pair_tmp2080:
	vbroadcastss	.Llin_pair_CPI19_1(%rip), %ymm6
.Llin_pair_tmp2081:
	vaddps	%ymm6, %ymm1, %ymm1
.Llin_pair_tmp2082:
	vmovaps	(%rsp), %ymm10
	vfmadd231ps	%ymm1, %ymm2, %ymm10
.Llin_pair_tmp2083:
	vmovaps	%ymm10, (%rsp)
.Llin_pair_tmp2084:
.Llin_pair_tmp2085:
	vaddps	%ymm6, %ymm0, %ymm0
.Llin_pair_tmp2086:
	vmovaps	32(%rsp), %ymm1
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Llin_pair_tmp2087:
	vmovaps	%ymm1, 32(%rsp)
.Llin_pair_tmp2088:
	vpbroadcastd	32(%r11,%rsi), %ymm0
.Llin_pair_tmp2089:
	vpmaddwd	64(%rsp), %ymm7, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_pair_tmp2090:
	vpmaddwd	%ymm7, %ymm14, %ymm2
.Llin_pair_tmp2091:
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_pair_tmp2092:
	vbroadcastss	60(%r11,%rsi), %ymm2
.Llin_pair_tmp2093:
.Llin_pair_tmp2094:
	vaddps	%ymm6, %ymm1, %ymm1
.Llin_pair_tmp2095:
	vfmadd231ps	%ymm1, %ymm2, %ymm9
.Llin_pair_tmp2096:
.Llin_pair_tmp2097:
	vaddps	%ymm6, %ymm0, %ymm0
.Llin_pair_tmp2098:
	vfmadd231ps	%ymm0, %ymm2, %ymm8
.Llin_pair_tmp2099:
	vpbroadcastd	32(%r10,%rsi), %ymm0
.Llin_pair_tmp2100:
	vpmaddwd	%ymm7, %ymm11, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_pair_tmp2101:
	vpmaddwd	%ymm7, %ymm15, %ymm2
.Llin_pair_tmp2102:
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_pair_tmp2103:
.Llin_pair_tmp2104:
	vbroadcastss	60(%r10,%rsi), %ymm2
.Llin_pair_tmp2105:
	vaddps	%ymm6, %ymm1, %ymm1
.Llin_pair_tmp2106:
	vfmadd231ps	%ymm1, %ymm2, %ymm5
.Llin_pair_tmp2107:
.Llin_pair_tmp2108:
	vaddps	%ymm6, %ymm0, %ymm0
.Llin_pair_tmp2109:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Llin_pair_tmp2110:
	vpbroadcastd	32(%rdx,%rsi), %ymm0
.Llin_pair_tmp2111:
	vpmaddwd	%ymm7, %ymm13, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_pair_tmp2112:
	vpmaddwd	%ymm7, %ymm12, %ymm2
.Llin_pair_tmp2113:
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_pair_tmp2114:
	vbroadcastss	60(%rdx,%rsi), %ymm2
.Llin_pair_tmp2115:
.Llin_pair_tmp2116:
	vaddps	%ymm6, %ymm1, %ymm1
.Llin_pair_tmp2117:
	vfmadd231ps	%ymm1, %ymm2, %ymm3
.Llin_pair_tmp2118:
	vmovaps	256(%rsp), %ymm1
.Llin_pair_tmp2119:
.Llin_pair_tmp2120:
	vaddps	%ymm6, %ymm0, %ymm0
.Llin_pair_tmp2121:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Llin_pair_tmp2122:
	addq	$64, %rsi
	addl	$-1, %r8d
.Llin_pair_tmp2123:
	jne	.Llin_pair_BB19_2
.Llin_pair_tmp2124:
.Llin_pair_BB19_3:
	vmovaps	(%r9), %ymm0
	vmovaps	(%rsp), %ymm2
	vfmadd213ps	(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, (%rax)
.Llin_pair_tmp2125:
	vmovaps	32(%r9), %ymm0
	vmovaps	32(%rsp), %ymm2
	vfmadd213ps	32(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Llin_pair_tmp2126:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	64(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Llin_pair_tmp2127:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	96(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Llin_pair_tmp2128:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	128(%rax), %ymm5, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Llin_pair_tmp2129:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Llin_pair_tmp2130:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	192(%rax), %ymm3, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Llin_pair_tmp2131:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Llin_pair_tmp2132:
	movq	%rbp, %rsp
.Llin_pair_tmp2133:
	popq	%rbp
	vzeroupper
.Llin_pair_tmp2134:
	retq
.Llin_pair_tmp2135:
.Llin_pair_func_end19:
	.p2align 5
.Llin_pair_CPI19_1:
	.long	0xcb400000
	.p2align 5
.Llin_pair_CPI19_2:
	.short	1
	.p2align 6
	.globl lin_two
lin_two:
.Llin_two_func_begin19:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$320, %rsp
.Llin_two_tmp1748:
	movq	16(%rbp), %rax
.Llin_two_tmp1749:
	vxorps	%xmm1, %xmm1, %xmm1
.Llin_two_tmp1750:
	vxorps	%xmm3, %xmm3, %xmm3
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm5, %xmm5, %xmm5
	vxorps	%xmm11, %xmm11, %xmm11
	vxorps	%xmm13, %xmm13, %xmm13
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
.Llin_two_tmp1751:
	subl	%ecx, %r8d
.Llin_two_tmp1752:
	jle	.Llin_two_BB19_3
.Llin_two_tmp1753:
	shlq	$8, %rdx
.Llin_two_tmp1754:
	movslq	%ecx, %rcx
.Llin_two_tmp1755:
	movq	%rcx, %r10
	shlq	$9, %r10
	addq	%r10, %rdi
.Llin_two_tmp1756:
	addq	$480, %rdi
	shlq	$6, %rcx
	addq	%rdx, %rcx
	movq	24(%rsi), %rdx
	addq	%rcx, %rdx
	movq	16(%rsi), %r10
	addq	%rcx, %r10
	movq	8(%rsi), %r11
	addq	%rcx, %r11
	addq	(%rsi), %rcx
	xorl	%esi, %esi
.Llin_two_tmp1757:
.Llin_two_tmp1758:
	.p2align	4
.Llin_two_BB19_2:
	vmovaps	%ymm9, 32(%rsp)
	vmovaps	%ymm8, 64(%rsp)
	vmovaps	%ymm13, 96(%rsp)
	vmovaps	%ymm11, 128(%rsp)
	vmovaps	%ymm5, 160(%rsp)
	vmovaps	%ymm4, 192(%rsp)
	vmovaps	%ymm3, 224(%rsp)
	vmovaps	%ymm1, 256(%rsp)
.Llin_two_tmp1759:
	vpbroadcastd	(%rcx,%rsi), %ymm1
.Llin_two_tmp1760:
	vpbroadcastd	(%r11,%rsi), %ymm3
.Llin_two_tmp1761:
	vmovdqa	-480(%rdi,%rsi,8), %ymm4
.Llin_two_tmp1762:
	vmovdqa	-448(%rdi,%rsi,8), %ymm8
.Llin_two_tmp1763:
	vmovdqa	-416(%rdi,%rsi,8), %ymm11
	vmovdqa	-384(%rdi,%rsi,8), %ymm10
.Llin_two_tmp1764:
	vpmaddubsw	%ymm1, %ymm4, %ymm0
.Llin_two_tmp1765:
	vpmaddubsw	%ymm1, %ymm8, %ymm1
.Llin_two_tmp1766:
	vpmaddubsw	%ymm3, %ymm4, %ymm2
.Llin_two_tmp1767:
	vpmaddubsw	%ymm3, %ymm8, %ymm3
.Llin_two_tmp1768:
.Llin_two_tmp1769:
.Llin_two_tmp1770:
.Llin_two_tmp1771:
	vpbroadcastd	(%r10,%rsi), %ymm9
.Llin_two_tmp1772:
.Llin_two_tmp1773:
	vpbroadcastd	(%rdx,%rsi), %ymm15
.Llin_two_tmp1774:
	vpmaddubsw	%ymm9, %ymm4, %ymm12
.Llin_two_tmp1775:
	vpmaddubsw	%ymm9, %ymm8, %ymm13
	vpmaddubsw	%ymm15, %ymm4, %ymm14
	vpmaddubsw	%ymm15, %ymm8, %ymm15
.Llin_two_tmp1776:
.Llin_two_tmp1777:
.Llin_two_tmp1778:
	vpbroadcastd	4(%rcx,%rsi), %ymm4
.Llin_two_tmp1779:
.Llin_two_tmp1780:
	vpbroadcastd	4(%r11,%rsi), %ymm8
.Llin_two_tmp1781:
	vpmaddubsw	%ymm4, %ymm11, %ymm9
.Llin_two_tmp1782:
	vpmaddubsw	%ymm4, %ymm10, %ymm4
.Llin_two_tmp1783:
	vpmaddubsw	%ymm8, %ymm11, %ymm5
	vpmaddubsw	%ymm8, %ymm10, %ymm6
.Llin_two_tmp1784:
.Llin_two_tmp1785:
	vpaddw	%ymm0, %ymm9, %ymm8
.Llin_two_tmp1786:
	vpaddw	%ymm1, %ymm4, %ymm9
	vpaddw	%ymm2, %ymm5, %ymm0
	vpaddw	%ymm3, %ymm6, %ymm1
.Llin_two_tmp1787:
	vpbroadcastd	4(%r10,%rsi), %ymm2
.Llin_two_tmp1788:
.Llin_two_tmp1789:
.Llin_two_tmp1790:
	vpbroadcastd	4(%rdx,%rsi), %ymm3
.Llin_two_tmp1791:
.Llin_two_tmp1792:
	vpmaddubsw	%ymm2, %ymm11, %ymm4
	vpmaddubsw	%ymm2, %ymm10, %ymm2
.Llin_two_tmp1793:
	vpmaddubsw	%ymm3, %ymm11, %ymm5
.Llin_two_tmp1794:
	vpmaddubsw	%ymm3, %ymm10, %ymm3
.Llin_two_tmp1795:
.Llin_two_tmp1796:
	vpaddw	%ymm4, %ymm12, %ymm10
	vpaddw	%ymm2, %ymm13, %ymm11
	vpaddw	%ymm5, %ymm14, %ymm12
	vpaddw	%ymm3, %ymm15, %ymm13
.Llin_two_tmp1797:
	vmovdqa	-352(%rdi,%rsi,8), %ymm2
.Llin_two_tmp1798:
.Llin_two_tmp1799:
	vmovdqa	-320(%rdi,%rsi,8), %ymm3
.Llin_two_tmp1800:
	vpbroadcastd	8(%rcx,%rsi), %ymm4
.Llin_two_tmp1801:
.Llin_two_tmp1802:
	vpbroadcastd	8(%r11,%rsi), %ymm5
.Llin_two_tmp1803:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
.Llin_two_tmp1804:
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Llin_two_tmp1805:
	vpmaddubsw	%ymm5, %ymm2, %ymm14
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Llin_two_tmp1806:
.Llin_two_tmp1807:
.Llin_two_tmp1808:
	vpaddw	%ymm6, %ymm8, %ymm8
	vpaddw	%ymm4, %ymm9, %ymm9
	vpaddw	%ymm0, %ymm14, %ymm0
	vpaddw	%ymm1, %ymm5, %ymm1
.Llin_two_tmp1809:
	vpbroadcastd	8(%r10,%rsi), %ymm4
.Llin_two_tmp1810:
.Llin_two_tmp1811:
.Llin_two_tmp1812:
	vpbroadcastd	8(%rdx,%rsi), %ymm5
.Llin_two_tmp1813:
.Llin_two_tmp1814:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Llin_two_tmp1815:
	vpmaddubsw	%ymm5, %ymm2, %ymm2
.Llin_two_tmp1816:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
.Llin_two_tmp1817:
	vpaddw	%ymm6, %ymm10, %ymm10
	vpaddw	%ymm4, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm12, %ymm12
	vpaddw	%ymm3, %ymm13, %ymm13
.Llin_two_tmp1818:
	vmovdqa	-288(%rdi,%rsi,8), %ymm2
.Llin_two_tmp1819:
.Llin_two_tmp1820:
	vmovdqa	-256(%rdi,%rsi,8), %ymm3
.Llin_two_tmp1821:
	vpbroadcastd	12(%rcx,%rsi), %ymm4
.Llin_two_tmp1822:
.Llin_two_tmp1823:
	vpbroadcastd	12(%r11,%rsi), %ymm5
.Llin_two_tmp1824:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
.Llin_two_tmp1825:
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Llin_two_tmp1826:
	vpmaddubsw	%ymm5, %ymm2, %ymm14
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Llin_two_tmp1827:
.Llin_two_tmp1828:
.Llin_two_tmp1829:
	vpaddw	%ymm6, %ymm8, %ymm8
	vpaddw	%ymm4, %ymm9, %ymm9
	vpaddw	%ymm0, %ymm14, %ymm0
	vpaddw	%ymm1, %ymm5, %ymm1
.Llin_two_tmp1830:
	vpbroadcastd	12(%r10,%rsi), %ymm4
.Llin_two_tmp1831:
.Llin_two_tmp1832:
.Llin_two_tmp1833:
	vpbroadcastd	12(%rdx,%rsi), %ymm5
.Llin_two_tmp1834:
.Llin_two_tmp1835:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Llin_two_tmp1836:
	vpmaddubsw	%ymm5, %ymm2, %ymm2
.Llin_two_tmp1837:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
.Llin_two_tmp1838:
	vpaddw	%ymm6, %ymm10, %ymm10
	vpaddw	%ymm4, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm12, %ymm12
	vpaddw	%ymm3, %ymm13, %ymm13
.Llin_two_tmp1839:
	vmovdqa	-224(%rdi,%rsi,8), %ymm2
.Llin_two_tmp1840:
.Llin_two_tmp1841:
	vmovdqa	-192(%rdi,%rsi,8), %ymm3
.Llin_two_tmp1842:
	vpbroadcastd	16(%rcx,%rsi), %ymm4
.Llin_two_tmp1843:
.Llin_two_tmp1844:
	vpbroadcastd	16(%r11,%rsi), %ymm5
.Llin_two_tmp1845:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
.Llin_two_tmp1846:
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Llin_two_tmp1847:
	vpmaddubsw	%ymm5, %ymm2, %ymm14
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Llin_two_tmp1848:
.Llin_two_tmp1849:
.Llin_two_tmp1850:
	vpaddw	%ymm6, %ymm8, %ymm8
	vpaddw	%ymm4, %ymm9, %ymm9
	vpaddw	%ymm0, %ymm14, %ymm0
	vpaddw	%ymm1, %ymm5, %ymm1
.Llin_two_tmp1851:
	vpbroadcastd	16(%r10,%rsi), %ymm4
.Llin_two_tmp1852:
.Llin_two_tmp1853:
.Llin_two_tmp1854:
	vpbroadcastd	16(%rdx,%rsi), %ymm5
.Llin_two_tmp1855:
.Llin_two_tmp1856:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Llin_two_tmp1857:
	vpmaddubsw	%ymm5, %ymm2, %ymm2
.Llin_two_tmp1858:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
.Llin_two_tmp1859:
	vpaddw	%ymm6, %ymm10, %ymm10
	vpaddw	%ymm4, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm12, %ymm12
	vpaddw	%ymm3, %ymm13, %ymm13
.Llin_two_tmp1860:
	vmovdqa	-160(%rdi,%rsi,8), %ymm2
.Llin_two_tmp1861:
.Llin_two_tmp1862:
	vmovdqa	-128(%rdi,%rsi,8), %ymm3
.Llin_two_tmp1863:
	vpbroadcastd	20(%rcx,%rsi), %ymm4
.Llin_two_tmp1864:
.Llin_two_tmp1865:
	vpbroadcastd	20(%r11,%rsi), %ymm5
.Llin_two_tmp1866:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
.Llin_two_tmp1867:
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Llin_two_tmp1868:
	vpmaddubsw	%ymm5, %ymm2, %ymm14
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Llin_two_tmp1869:
.Llin_two_tmp1870:
.Llin_two_tmp1871:
	vpaddw	%ymm6, %ymm8, %ymm8
	vpaddw	%ymm4, %ymm9, %ymm9
	vpaddw	%ymm0, %ymm14, %ymm0
	vpaddw	%ymm1, %ymm5, %ymm1
.Llin_two_tmp1872:
	vpbroadcastd	20(%r10,%rsi), %ymm4
.Llin_two_tmp1873:
.Llin_two_tmp1874:
.Llin_two_tmp1875:
	vpbroadcastd	20(%rdx,%rsi), %ymm5
.Llin_two_tmp1876:
.Llin_two_tmp1877:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Llin_two_tmp1878:
	vpmaddubsw	%ymm5, %ymm2, %ymm2
.Llin_two_tmp1879:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
.Llin_two_tmp1880:
	vpaddw	%ymm6, %ymm10, %ymm14
	vpaddw	%ymm4, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm12, %ymm15
	vpaddw	%ymm3, %ymm13, %ymm13
.Llin_two_tmp1881:
	vmovdqa	-96(%rdi,%rsi,8), %ymm12
.Llin_two_tmp1882:
.Llin_two_tmp1883:
	vmovdqa	-64(%rdi,%rsi,8), %ymm4
.Llin_two_tmp1884:
	vpbroadcastd	24(%rcx,%rsi), %ymm2
.Llin_two_tmp1885:
.Llin_two_tmp1886:
	vpbroadcastd	24(%r11,%rsi), %ymm3
.Llin_two_tmp1887:
	vpmaddubsw	%ymm2, %ymm12, %ymm5
.Llin_two_tmp1888:
	vpmaddubsw	%ymm2, %ymm4, %ymm6
	vpmaddubsw	%ymm3, %ymm12, %ymm10
	vpmaddubsw	%ymm3, %ymm4, %ymm7
.Llin_two_tmp1889:
.Llin_two_tmp1890:
	vpaddw	%ymm5, %ymm8, %ymm2
.Llin_two_tmp1891:
	vpaddw	%ymm6, %ymm9, %ymm3
.Llin_two_tmp1892:
	vpaddw	%ymm0, %ymm10, %ymm0
	vpaddw	%ymm1, %ymm7, %ymm10
.Llin_two_tmp1893:
	vpbroadcastd	24(%r10,%rsi), %ymm1
.Llin_two_tmp1894:
.Llin_two_tmp1895:
.Llin_two_tmp1896:
	vpbroadcastd	24(%rdx,%rsi), %ymm5
.Llin_two_tmp1897:
.Llin_two_tmp1898:
	vpmaddubsw	%ymm1, %ymm12, %ymm6
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Llin_two_tmp1899:
	vpmaddubsw	%ymm5, %ymm12, %ymm7
.Llin_two_tmp1900:
	vpmaddubsw	%ymm5, %ymm4, %ymm4
.Llin_two_tmp1901:
	vpaddw	%ymm6, %ymm14, %ymm12
	vpaddw	%ymm1, %ymm11, %ymm14
	vpaddw	%ymm7, %ymm15, %ymm8
	vpaddw	%ymm4, %ymm13, %ymm9
.Llin_two_tmp1902:
	vmovdqa	-32(%rdi,%rsi,8), %ymm4
.Llin_two_tmp1903:
.Llin_two_tmp1904:
	vmovdqa	(%rdi,%rsi,8), %ymm15
.Llin_two_tmp1905:
	vpbroadcastd	28(%rcx,%rsi), %ymm1
.Llin_two_tmp1906:
.Llin_two_tmp1907:
	vpbroadcastd	28(%r11,%rsi), %ymm5
.Llin_two_tmp1908:
	vpmaddubsw	%ymm1, %ymm4, %ymm6
.Llin_two_tmp1909:
	vpmaddubsw	%ymm1, %ymm15, %ymm1
.Llin_two_tmp1910:
	vpmaddubsw	%ymm5, %ymm4, %ymm7
	vpmaddubsw	%ymm5, %ymm15, %ymm5
.Llin_two_tmp1911:
.Llin_two_tmp1912:
.Llin_two_tmp1913:
	vpaddw	%ymm2, %ymm6, %ymm2
	vmovaps	128(%rsp), %ymm11
	vpaddw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm0, %ymm7, %ymm6
.Llin_two_tmp1914:
	vpbroadcastd	28(%r10,%rsi), %ymm0
.Llin_two_tmp1915:
	vpbroadcastd	28(%rdx,%rsi), %ymm3
.Llin_two_tmp1916:
	vpaddw	%ymm5, %ymm10, %ymm13
	vpmaddubsw	%ymm0, %ymm4, %ymm5
	vpmaddubsw	%ymm0, %ymm15, %ymm0
.Llin_two_tmp1917:
	vpmaddubsw	%ymm3, %ymm4, %ymm4
	vpmaddubsw	%ymm3, %ymm15, %ymm3
.Llin_two_tmp1918:
.Llin_two_tmp1919:
.Llin_two_tmp1920:
.Llin_two_tmp1921:
	vmovaps	%ymm6, (%rsp)
.Llin_two_tmp1922:
.Llin_two_tmp1923:
	vpaddw	%ymm5, %ymm12, %ymm15
	vmovaps	160(%rsp), %ymm5
	vpaddw	%ymm0, %ymm14, %ymm14
	vpaddw	%ymm4, %ymm8, %ymm12
	vmovaps	64(%rsp), %ymm8
	vmovaps	192(%rsp), %ymm4
	vpaddw	%ymm3, %ymm9, %ymm10
.Llin_two_tmp1924:
	vmovaps	32(%rsp), %ymm9
	vmovaps	224(%rsp), %ymm3
.Llin_two_tmp1925:
	vpbroadcastd	32(%rcx,%rsi), %ymm0
.Llin_two_tmp1926:
.Llin_two_tmp1927:
.Llin_two_tmp1928:
.Llin_two_tmp1929:
.Llin_two_tmp1930:
	vpbroadcastw	.Llin_two_CPI19_2(%rip), %ymm6
.Llin_two_tmp1931:
	vpmaddwd	%ymm6, %ymm2, %ymm2
	vpaddd	%ymm0, %ymm2, %ymm2
.Llin_two_tmp1932:
	vpmaddwd	%ymm6, %ymm1, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm0
.Llin_two_tmp1933:
.Llin_two_tmp1934:
	vbroadcastss	60(%rcx,%rsi), %ymm1
.Llin_two_tmp1935:
	vbroadcastss	.Llin_two_CPI19_1(%rip), %ymm7
.Llin_two_tmp1936:
	vaddps	%ymm7, %ymm2, %ymm2
.Llin_two_tmp1937:
	vfmadd231ps	%ymm2, %ymm1, %ymm9
.Llin_two_tmp1938:
.Llin_two_tmp1939:
	vaddps	%ymm7, %ymm0, %ymm0
.Llin_two_tmp1940:
	vfmadd231ps	%ymm0, %ymm1, %ymm8
.Llin_two_tmp1941:
	vpbroadcastd	32(%r11,%rsi), %ymm0
.Llin_two_tmp1942:
	vpmaddwd	(%rsp), %ymm6, %ymm1
.Llin_two_tmp1943:
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_two_tmp1944:
	vpmaddwd	%ymm6, %ymm13, %ymm2
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_two_tmp1945:
	vbroadcastss	60(%r11,%rsi), %ymm2
.Llin_two_tmp1946:
.Llin_two_tmp1947:
	vaddps	%ymm7, %ymm1, %ymm1
.Llin_two_tmp1948:
	vmovaps	96(%rsp), %ymm13
	vfmadd231ps	%ymm1, %ymm2, %ymm13
.Llin_two_tmp1949:
.Llin_two_tmp1950:
	vaddps	%ymm7, %ymm0, %ymm0
.Llin_two_tmp1951:
	vfmadd231ps	%ymm0, %ymm2, %ymm11
.Llin_two_tmp1952:
	vpbroadcastd	32(%r10,%rsi), %ymm0
.Llin_two_tmp1953:
	vpmaddwd	%ymm6, %ymm15, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_two_tmp1954:
	vpmaddwd	%ymm6, %ymm14, %ymm2
.Llin_two_tmp1955:
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_two_tmp1956:
.Llin_two_tmp1957:
	vbroadcastss	60(%r10,%rsi), %ymm2
.Llin_two_tmp1958:
	vaddps	%ymm7, %ymm1, %ymm1
.Llin_two_tmp1959:
	vfmadd231ps	%ymm1, %ymm2, %ymm5
.Llin_two_tmp1960:
.Llin_two_tmp1961:
	vaddps	%ymm7, %ymm0, %ymm0
.Llin_two_tmp1962:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Llin_two_tmp1963:
	vpbroadcastd	32(%rdx,%rsi), %ymm0
.Llin_two_tmp1964:
	vpmaddwd	%ymm6, %ymm12, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Llin_two_tmp1965:
	vpmaddwd	%ymm6, %ymm10, %ymm2
.Llin_two_tmp1966:
	vpaddd	%ymm0, %ymm2, %ymm0
.Llin_two_tmp1967:
	vbroadcastss	60(%rdx,%rsi), %ymm2
.Llin_two_tmp1968:
.Llin_two_tmp1969:
	vaddps	%ymm7, %ymm1, %ymm1
.Llin_two_tmp1970:
	vfmadd231ps	%ymm1, %ymm2, %ymm3
.Llin_two_tmp1971:
	vmovaps	256(%rsp), %ymm1
.Llin_two_tmp1972:
.Llin_two_tmp1973:
	vaddps	%ymm7, %ymm0, %ymm0
.Llin_two_tmp1974:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Llin_two_tmp1975:
	addq	$64, %rsi
	addl	$-1, %r8d
.Llin_two_tmp1976:
	jne	.Llin_two_BB19_2
.Llin_two_tmp1977:
.Llin_two_BB19_3:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, (%rax)
.Llin_two_tmp1978:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	32(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Llin_two_tmp1979:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	64(%rax), %ymm13, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Llin_two_tmp1980:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	96(%rax), %ymm11, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Llin_two_tmp1981:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	128(%rax), %ymm5, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Llin_two_tmp1982:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Llin_two_tmp1983:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	192(%rax), %ymm3, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Llin_two_tmp1984:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Llin_two_tmp1985:
	movq	%rbp, %rsp
	popq	%rbp
	vzeroupper
.Llin_two_tmp1986:
	retq
.Llin_two_tmp1987:
.Llin_two_func_end19:
	.p2align 5
.Llin_two_CPI19_1:
	.long	0xcb400000
	.p2align 5
.Llin_two_CPI19_2:
	.short	1
	.p2align 6
	.globl win_n1
win_n1:
.Lwin_n1_func_begin27:
	pushq	%rbp
	pushq	%rsi
	pushq	%rdi
	subq	$448, %rsp
	leaq	128(%rsp), %rbp
	vmovdqa	%xmm15, 304(%rbp)
	vmovdqa	%xmm14, 288(%rbp)
	vmovaps	%xmm13, 272(%rbp)
	vmovaps	%xmm12, 256(%rbp)
	vmovdqa	%xmm11, 240(%rbp)
	vmovaps	%xmm10, 224(%rbp)
	vmovaps	%xmm9, 208(%rbp)
	vmovaps	%xmm8, 192(%rbp)
	vmovaps	%xmm7, 176(%rbp)
	vmovaps	%xmm6, 160(%rbp)
	andq	$-32, %rsp
.Lwin_n1_tmp1553:
	movq	400(%rbp), %rax
	movq	392(%rbp), %r10
	movl	384(%rbp), %r11d
.Lwin_n1_tmp1554:
	vxorps	%xmm1, %xmm1, %xmm1
.Lwin_n1_tmp1555:
	vxorps	%xmm13, %xmm13, %xmm13
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm6, %xmm6, %xmm6
	vxorps	%xmm7, %xmm7, %xmm7
	vxorps	%xmm12, %xmm12, %xmm12
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
.Lwin_n1_tmp1556:
	subl	%r9d, %r11d
	jle	.Lwin_n1_BB27_3
.Lwin_n1_tmp1557:
	shlq	$8, %r8
.Lwin_n1_tmp1558:
	movslq	%r9d, %r9
.Lwin_n1_tmp1559:
	movq	%r9, %rsi
	shlq	$9, %rsi
	addq	%rsi, %rcx
.Lwin_n1_tmp1560:
	addq	$480, %rcx
	shlq	$6, %r9
	addq	%r8, %r9
	movq	24(%rdx), %r8
	addq	%r9, %r8
	movq	16(%rdx), %rsi
	addq	%r9, %rsi
	movq	8(%rdx), %rdi
	addq	%r9, %rdi
	addq	(%rdx), %r9
	xorl	%edx, %edx
.Lwin_n1_tmp1561:
	.p2align	4
.Lwin_n1_BB27_2:
	vmovaps	%ymm7, 64(%rsp)
	vmovaps	%ymm9, 96(%rsp)
	vmovaps	%ymm8, 128(%rsp)
	vmovaps	%ymm12, 160(%rsp)
	vmovaps	%ymm4, 192(%rsp)
	vmovaps	%ymm13, 224(%rsp)
	vmovaps	%ymm1, 256(%rsp)
.Lwin_n1_tmp1562:
	vpbroadcastd	(%r9,%rdx), %ymm0
.Lwin_n1_tmp1563:
	vmovdqa	-480(%rcx,%rdx,8), %ymm1
.Lwin_n1_tmp1564:
	vmovdqa	-448(%rcx,%rdx,8), %ymm2
.Lwin_n1_tmp1565:
	vmovdqa	-416(%rcx,%rdx,8), %ymm10
	vmovdqa	-384(%rcx,%rdx,8), %ymm11
.Lwin_n1_tmp1566:
	vpmaddubsw	%ymm0, %ymm2, %ymm8
.Lwin_n1_tmp1567:
	vpmaddubsw	%ymm0, %ymm1, %ymm0
.Lwin_n1_tmp1568:
.Lwin_n1_tmp1569:
.Lwin_n1_tmp1570:
	vpbroadcastd	(%rdi,%rdx), %ymm3
.Lwin_n1_tmp1571:
	vpmaddubsw	%ymm3, %ymm2, %ymm9
.Lwin_n1_tmp1572:
	vpmaddubsw	%ymm3, %ymm1, %ymm13
.Lwin_n1_tmp1573:
.Lwin_n1_tmp1574:
.Lwin_n1_tmp1575:
	vpbroadcastd	(%rsi,%rdx), %ymm3
.Lwin_n1_tmp1576:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1577:
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1578:
.Lwin_n1_tmp1579:
.Lwin_n1_tmp1580:
	vpbroadcastd	(%r8,%rdx), %ymm12
.Lwin_n1_tmp1581:
	vpmaddubsw	%ymm12, %ymm2, %ymm2
.Lwin_n1_tmp1582:
	vpmaddubsw	%ymm12, %ymm1, %ymm1
.Lwin_n1_tmp1583:
.Lwin_n1_tmp1584:
.Lwin_n1_tmp1585:
	vpbroadcastd	4(%r9,%rdx), %ymm12
.Lwin_n1_tmp1586:
	vpmaddubsw	%ymm12, %ymm11, %ymm14
.Lwin_n1_tmp1587:
	vpaddw	%ymm8, %ymm14, %ymm8
	vpmaddubsw	%ymm12, %ymm10, %ymm12
.Lwin_n1_tmp1588:
	vpaddw	%ymm0, %ymm12, %ymm0
.Lwin_n1_tmp1589:
.Lwin_n1_tmp1590:
.Lwin_n1_tmp1591:
	vpbroadcastd	4(%rdi,%rdx), %ymm14
.Lwin_n1_tmp1592:
	vpmaddubsw	%ymm14, %ymm11, %ymm12
.Lwin_n1_tmp1593:
	vpaddw	%ymm9, %ymm12, %ymm12
.Lwin_n1_tmp1594:
	vpmaddubsw	%ymm14, %ymm10, %ymm9
.Lwin_n1_tmp1595:
	vpaddw	%ymm13, %ymm9, %ymm9
.Lwin_n1_tmp1596:
.Lwin_n1_tmp1597:
.Lwin_n1_tmp1598:
	vpbroadcastd	4(%rsi,%rdx), %ymm13
.Lwin_n1_tmp1599:
	vpmaddubsw	%ymm13, %ymm11, %ymm14
.Lwin_n1_tmp1600:
	vpaddw	%ymm4, %ymm14, %ymm14
.Lwin_n1_tmp1601:
	vpmaddubsw	%ymm13, %ymm10, %ymm4
.Lwin_n1_tmp1602:
	vpaddw	%ymm3, %ymm4, %ymm13
.Lwin_n1_tmp1603:
.Lwin_n1_tmp1604:
.Lwin_n1_tmp1605:
	vpbroadcastd	4(%r8,%rdx), %ymm3
.Lwin_n1_tmp1606:
	vpmaddubsw	%ymm3, %ymm11, %ymm4
.Lwin_n1_tmp1607:
	vpaddw	%ymm2, %ymm4, %ymm11
	vpmaddubsw	%ymm3, %ymm10, %ymm2
.Lwin_n1_tmp1608:
	vpaddw	%ymm1, %ymm2, %ymm10
.Lwin_n1_tmp1609:
.Lwin_n1_tmp1610:
.Lwin_n1_tmp1611:
	vmovdqa	-352(%rcx,%rdx,8), %ymm1
	vmovdqa	-320(%rcx,%rdx,8), %ymm2
.Lwin_n1_tmp1612:
	vpbroadcastd	8(%r9,%rdx), %ymm3
.Lwin_n1_tmp1613:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1614:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1615:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lwin_n1_tmp1616:
.Lwin_n1_tmp1617:
.Lwin_n1_tmp1618:
	vpbroadcastd	8(%rdi,%rdx), %ymm3
.Lwin_n1_tmp1619:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1620:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1621:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_n1_tmp1622:
.Lwin_n1_tmp1623:
.Lwin_n1_tmp1624:
	vpbroadcastd	8(%rsi,%rdx), %ymm3
.Lwin_n1_tmp1625:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1626:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1627:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_n1_tmp1628:
.Lwin_n1_tmp1629:
.Lwin_n1_tmp1630:
	vpbroadcastd	8(%r8,%rdx), %ymm3
.Lwin_n1_tmp1631:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lwin_n1_tmp1632:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lwin_n1_tmp1633:
	vpaddw	%ymm1, %ymm10, %ymm10
.Lwin_n1_tmp1634:
.Lwin_n1_tmp1635:
.Lwin_n1_tmp1636:
	vmovdqa	-288(%rcx,%rdx,8), %ymm1
.Lwin_n1_tmp1637:
	vmovdqa	-256(%rcx,%rdx,8), %ymm2
.Lwin_n1_tmp1638:
	vpbroadcastd	12(%r9,%rdx), %ymm3
.Lwin_n1_tmp1639:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1640:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1641:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lwin_n1_tmp1642:
.Lwin_n1_tmp1643:
.Lwin_n1_tmp1644:
	vpbroadcastd	12(%rdi,%rdx), %ymm3
.Lwin_n1_tmp1645:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1646:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1647:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_n1_tmp1648:
.Lwin_n1_tmp1649:
.Lwin_n1_tmp1650:
	vpbroadcastd	12(%rsi,%rdx), %ymm3
.Lwin_n1_tmp1651:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1652:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1653:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_n1_tmp1654:
.Lwin_n1_tmp1655:
.Lwin_n1_tmp1656:
	vpbroadcastd	12(%r8,%rdx), %ymm3
.Lwin_n1_tmp1657:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lwin_n1_tmp1658:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lwin_n1_tmp1659:
	vpaddw	%ymm1, %ymm10, %ymm10
.Lwin_n1_tmp1660:
.Lwin_n1_tmp1661:
.Lwin_n1_tmp1662:
	vmovdqa	-224(%rcx,%rdx,8), %ymm1
.Lwin_n1_tmp1663:
	vmovdqa	-192(%rcx,%rdx,8), %ymm2
.Lwin_n1_tmp1664:
	vpbroadcastd	16(%r9,%rdx), %ymm3
.Lwin_n1_tmp1665:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1666:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1667:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lwin_n1_tmp1668:
.Lwin_n1_tmp1669:
.Lwin_n1_tmp1670:
	vpbroadcastd	16(%rdi,%rdx), %ymm3
.Lwin_n1_tmp1671:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1672:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1673:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_n1_tmp1674:
.Lwin_n1_tmp1675:
.Lwin_n1_tmp1676:
	vpbroadcastd	16(%rsi,%rdx), %ymm3
.Lwin_n1_tmp1677:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1678:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1679:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_n1_tmp1680:
.Lwin_n1_tmp1681:
.Lwin_n1_tmp1682:
	vpbroadcastd	16(%r8,%rdx), %ymm3
.Lwin_n1_tmp1683:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lwin_n1_tmp1684:
	vpaddw	%ymm2, %ymm11, %ymm11
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lwin_n1_tmp1685:
	vpaddw	%ymm1, %ymm10, %ymm10
.Lwin_n1_tmp1686:
.Lwin_n1_tmp1687:
.Lwin_n1_tmp1688:
	vmovdqa	-160(%rcx,%rdx,8), %ymm1
.Lwin_n1_tmp1689:
	vmovdqa	-128(%rcx,%rdx,8), %ymm2
.Lwin_n1_tmp1690:
	vpbroadcastd	20(%r9,%rdx), %ymm3
.Lwin_n1_tmp1691:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1692:
	vpaddw	%ymm4, %ymm8, %ymm8
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1693:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lwin_n1_tmp1694:
.Lwin_n1_tmp1695:
.Lwin_n1_tmp1696:
	vpbroadcastd	20(%rdi,%rdx), %ymm3
.Lwin_n1_tmp1697:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1698:
	vpaddw	%ymm4, %ymm12, %ymm12
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1699:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_n1_tmp1700:
.Lwin_n1_tmp1701:
.Lwin_n1_tmp1702:
	vpbroadcastd	20(%rsi,%rdx), %ymm3
.Lwin_n1_tmp1703:
	vpmaddubsw	%ymm3, %ymm2, %ymm4
.Lwin_n1_tmp1704:
	vpaddw	%ymm4, %ymm14, %ymm14
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Lwin_n1_tmp1705:
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_n1_tmp1706:
.Lwin_n1_tmp1707:
.Lwin_n1_tmp1708:
	vpbroadcastd	20(%r8,%rdx), %ymm3
.Lwin_n1_tmp1709:
	vpmaddubsw	%ymm3, %ymm2, %ymm2
.Lwin_n1_tmp1710:
	vpaddw	%ymm2, %ymm11, %ymm15
	vpmaddubsw	%ymm3, %ymm1, %ymm1
.Lwin_n1_tmp1711:
	vpaddw	%ymm1, %ymm10, %ymm11
.Lwin_n1_tmp1712:
.Lwin_n1_tmp1713:
.Lwin_n1_tmp1714:
	vmovdqa	-96(%rcx,%rdx,8), %ymm4
	vmovaps	%ymm6, %ymm7
	vmovdqa	-64(%rcx,%rdx,8), %ymm5
.Lwin_n1_tmp1715:
	vpbroadcastd	24(%r9,%rdx), %ymm1
.Lwin_n1_tmp1716:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Lwin_n1_tmp1717:
	vpaddw	%ymm2, %ymm8, %ymm8
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lwin_n1_tmp1718:
	vpaddw	%ymm0, %ymm1, %ymm1
.Lwin_n1_tmp1719:
.Lwin_n1_tmp1720:
.Lwin_n1_tmp1721:
	vpbroadcastd	24(%rdi,%rdx), %ymm0
.Lwin_n1_tmp1722:
	vpmaddubsw	%ymm0, %ymm5, %ymm2
.Lwin_n1_tmp1723:
	vpaddw	%ymm2, %ymm12, %ymm12
	vpmaddubsw	%ymm0, %ymm4, %ymm0
.Lwin_n1_tmp1724:
	vpaddw	%ymm0, %ymm9, %ymm2
.Lwin_n1_tmp1725:
.Lwin_n1_tmp1726:
.Lwin_n1_tmp1727:
	vpbroadcastd	24(%rsi,%rdx), %ymm0
.Lwin_n1_tmp1728:
	vpmaddubsw	%ymm0, %ymm5, %ymm3
.Lwin_n1_tmp1729:
	vpaddw	%ymm3, %ymm14, %ymm3
.Lwin_n1_tmp1730:
	vpmaddubsw	%ymm0, %ymm4, %ymm0
.Lwin_n1_tmp1731:
	vpaddw	%ymm0, %ymm13, %ymm10
.Lwin_n1_tmp1732:
.Lwin_n1_tmp1733:
.Lwin_n1_tmp1734:
	vpbroadcastd	24(%r8,%rdx), %ymm9
.Lwin_n1_tmp1735:
	vpmaddubsw	%ymm9, %ymm5, %ymm0
.Lwin_n1_tmp1736:
	vpaddw	%ymm0, %ymm15, %ymm0
.Lwin_n1_tmp1737:
	vpmaddubsw	%ymm9, %ymm4, %ymm4
.Lwin_n1_tmp1738:
	vpaddw	%ymm4, %ymm11, %ymm14
.Lwin_n1_tmp1739:
	vmovdqa	-32(%rcx,%rdx,8), %ymm4
.Lwin_n1_tmp1740:
	vmovdqa	(%rcx,%rdx,8), %ymm5
.Lwin_n1_tmp1741:
	vpbroadcastd	28(%r9,%rdx), %ymm9
.Lwin_n1_tmp1742:
	vpmaddubsw	%ymm9, %ymm5, %ymm11
.Lwin_n1_tmp1743:
	vpaddw	%ymm8, %ymm11, %ymm8
	vpmaddubsw	%ymm9, %ymm4, %ymm9
.Lwin_n1_tmp1744:
	vpaddw	%ymm1, %ymm9, %ymm9
.Lwin_n1_tmp1745:
	vpbroadcastd	28(%rdi,%rdx), %ymm1
.Lwin_n1_tmp1746:
	vpmaddubsw	%ymm1, %ymm5, %ymm11
.Lwin_n1_tmp1747:
	vpaddw	%ymm12, %ymm11, %ymm11
.Lwin_n1_tmp1748:
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lwin_n1_tmp1749:
	vpaddw	%ymm2, %ymm1, %ymm15
.Lwin_n1_tmp1750:
	vpbroadcastd	28(%rsi,%rdx), %ymm1
.Lwin_n1_tmp1751:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Lwin_n1_tmp1752:
	vpaddw	%ymm3, %ymm2, %ymm3
	vmovaps	224(%rsp), %ymm13
.Lwin_n1_tmp1753:
.Lwin_n1_tmp1754:
.Lwin_n1_tmp1755:
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lwin_n1_tmp1756:
	vpaddw	%ymm1, %ymm10, %ymm6
.Lwin_n1_tmp1757:
	vpbroadcastd	28(%r8,%rdx), %ymm1
.Lwin_n1_tmp1758:
	vpmaddubsw	%ymm1, %ymm5, %ymm2
.Lwin_n1_tmp1759:
	vmovaps	%ymm7, %ymm10
	vmovaps	64(%rsp), %ymm7
	vmovaps	160(%rsp), %ymm12
	vpaddw	%ymm0, %ymm2, %ymm2
.Lwin_n1_tmp1760:
	vpmaddubsw	%ymm1, %ymm4, %ymm0
.Lwin_n1_tmp1761:
	vmovaps	192(%rsp), %ymm4
.Lwin_n1_tmp1762:
.Lwin_n1_tmp1763:
.Lwin_n1_tmp1764:
.Lwin_n1_tmp1765:
	vmovaps	%ymm11, (%rsp)
.Lwin_n1_tmp1766:
	vmovaps	%ymm3, 32(%rsp)
.Lwin_n1_tmp1767:
	vpaddw	%ymm0, %ymm14, %ymm14
.Lwin_n1_tmp1768:
	vpbroadcastd	32(%r9,%rdx), %ymm0
.Lwin_n1_tmp1769:
.Lwin_n1_tmp1770:
.Lwin_n1_tmp1771:
	vmovdqa	%ymm2, %ymm11
	vpbroadcastw	.Lwin_n1_CPI27_2(%rip), %ymm3
.Lwin_n1_tmp1772:
	vpmaddwd	%ymm3, %ymm9, %ymm1
.Lwin_n1_tmp1773:
	vmovaps	96(%rsp), %ymm9
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_n1_tmp1774:
	vpmaddwd	%ymm3, %ymm8, %ymm2
	vmovaps	128(%rsp), %ymm8
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_n1_tmp1775:
.Lwin_n1_tmp1776:
	vbroadcastss	60(%r9,%rdx), %ymm2
.Lwin_n1_tmp1777:
	vbroadcastss	.Lwin_n1_CPI27_1(%rip), %ymm5
.Lwin_n1_tmp1778:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_n1_tmp1779:
	vfmadd231ps	%ymm1, %ymm2, %ymm9
.Lwin_n1_tmp1780:
.Lwin_n1_tmp1781:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_n1_tmp1782:
	vfmadd231ps	%ymm0, %ymm2, %ymm8
.Lwin_n1_tmp1783:
	vpbroadcastd	32(%rdi,%rdx), %ymm0
.Lwin_n1_tmp1784:
	vpmaddwd	%ymm3, %ymm15, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_n1_tmp1785:
	vpmaddwd	(%rsp), %ymm3, %ymm2
.Lwin_n1_tmp1786:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_n1_tmp1787:
	vbroadcastss	60(%rdi,%rdx), %ymm2
.Lwin_n1_tmp1788:
.Lwin_n1_tmp1789:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_n1_tmp1790:
	vfmadd231ps	%ymm1, %ymm2, %ymm12
.Lwin_n1_tmp1791:
.Lwin_n1_tmp1792:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_n1_tmp1793:
	vfmadd231ps	%ymm0, %ymm2, %ymm7
.Lwin_n1_tmp1794:
	vpbroadcastd	32(%rsi,%rdx), %ymm0
.Lwin_n1_tmp1795:
	vpmaddwd	%ymm3, %ymm6, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_n1_tmp1796:
	vpmaddwd	32(%rsp), %ymm3, %ymm2
.Lwin_n1_tmp1797:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_n1_tmp1798:
.Lwin_n1_tmp1799:
	vbroadcastss	60(%rsi,%rdx), %ymm2
.Lwin_n1_tmp1800:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_n1_tmp1801:
	vfmadd231ps	%ymm1, %ymm2, %ymm10
.Lwin_n1_tmp1802:
	vmovaps	%ymm10, %ymm6
.Lwin_n1_tmp1803:
.Lwin_n1_tmp1804:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_n1_tmp1805:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Lwin_n1_tmp1806:
	vpbroadcastd	32(%r8,%rdx), %ymm0
.Lwin_n1_tmp1807:
	vpmaddwd	%ymm3, %ymm14, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_n1_tmp1808:
	vpmaddwd	%ymm3, %ymm11, %ymm2
.Lwin_n1_tmp1809:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_n1_tmp1810:
	vbroadcastss	60(%r8,%rdx), %ymm2
.Lwin_n1_tmp1811:
.Lwin_n1_tmp1812:
	vaddps	%ymm5, %ymm1, %ymm1
.Lwin_n1_tmp1813:
	vfmadd231ps	%ymm1, %ymm2, %ymm13
.Lwin_n1_tmp1814:
	vmovaps	256(%rsp), %ymm1
.Lwin_n1_tmp1815:
.Lwin_n1_tmp1816:
	vaddps	%ymm5, %ymm0, %ymm0
.Lwin_n1_tmp1817:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Lwin_n1_tmp1818:
	addq	$64, %rdx
	addl	$-1, %r11d
	jne	.Lwin_n1_BB27_2
.Lwin_n1_tmp1819:
.Lwin_n1_BB27_3:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, (%rax)
.Lwin_n1_tmp1820:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	32(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Lwin_n1_tmp1821:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	64(%rax), %ymm12, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Lwin_n1_tmp1822:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	96(%rax), %ymm7, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Lwin_n1_tmp1823:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	128(%rax), %ymm6, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Lwin_n1_tmp1824:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Lwin_n1_tmp1825:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	192(%rax), %ymm13, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Lwin_n1_tmp1826:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Lwin_n1_tmp1827:
	vmovaps	160(%rbp), %xmm6
.Lwin_n1_tmp1828:
	vmovaps	176(%rbp), %xmm7
.Lwin_n1_tmp1829:
	vmovaps	192(%rbp), %xmm8
.Lwin_n1_tmp1830:
	vmovaps	208(%rbp), %xmm9
.Lwin_n1_tmp1831:
	vmovaps	224(%rbp), %xmm10
	vmovaps	240(%rbp), %xmm11
	vmovaps	256(%rbp), %xmm12
.Lwin_n1_tmp1832:
	vmovaps	272(%rbp), %xmm13
.Lwin_n1_tmp1833:
	vmovaps	288(%rbp), %xmm14
	vmovaps	304(%rbp), %xmm15
.Lwin_n1_tmp1834:
	leaq	320(%rbp), %rsp
	popq	%rdi
	popq	%rsi
	popq	%rbp
	vzeroupper
.Lwin_n1_tmp1835:
	retq
.Lwin_n1_tmp1836:
.Lwin_n1_func_end27:
	.p2align 5
.Lwin_n1_CPI27_1:
	.long	0xcb400000
	.p2align 5
.Lwin_n1_CPI27_2:
	.short	1
	.p2align 6
	.globl win_pair
win_pair:
.Lwin_pair_func_begin26:
	pushq	%rbp
	pushq	%rsi
	pushq	%rdi
	subq	$448, %rsp
	leaq	128(%rsp), %rbp
	vmovdqa	%xmm15, 304(%rbp)
	vmovdqa	%xmm14, 288(%rbp)
	vmovdqa	%xmm13, 272(%rbp)
	vmovdqa	%xmm12, 256(%rbp)
	vmovdqa	%xmm11, 240(%rbp)
	vmovaps	%xmm10, 224(%rbp)
	vmovaps	%xmm9, 208(%rbp)
	vmovaps	%xmm8, 192(%rbp)
	vmovdqa	%xmm7, 176(%rbp)
	vmovaps	%xmm6, 160(%rbp)
	andq	$-32, %rsp
.Lwin_pair_tmp1702:
	movq	400(%rbp), %rax
	movq	392(%rbp), %r10
	movl	384(%rbp), %r11d
.Lwin_pair_tmp1703:
	vxorps	%xmm1, %xmm1, %xmm1
.Lwin_pair_tmp1704:
	vxorps	%xmm3, %xmm3, %xmm3
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm5, %xmm5, %xmm5
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, 32(%rsp)
	vmovaps	%ymm0, (%rsp)
.Lwin_pair_tmp1705:
	subl	%r9d, %r11d
	jle	.Lwin_pair_BB26_3
.Lwin_pair_tmp1706:
	shlq	$8, %r8
.Lwin_pair_tmp1707:
	movslq	%r9d, %r9
.Lwin_pair_tmp1708:
	movq	%r9, %rsi
	shlq	$9, %rsi
	addq	%rsi, %rcx
.Lwin_pair_tmp1709:
	addq	$480, %rcx
	shlq	$6, %r9
	addq	%r8, %r9
	movq	24(%rdx), %r8
	addq	%r9, %r8
	movq	16(%rdx), %rsi
	addq	%r9, %rsi
	movq	8(%rdx), %rdi
	addq	%r9, %rdi
	addq	(%rdx), %r9
	xorl	%edx, %edx
.Lwin_pair_tmp1710:
	vmovaps	%ymm0, 32(%rsp)
	vmovaps	%ymm0, (%rsp)
	vpbroadcastw	.Lwin_pair_CPI26_2(%rip), %ymm7
.Lwin_pair_tmp1711:
	.p2align	4
.Lwin_pair_BB26_2:
	vmovaps	%ymm9, 96(%rsp)
	vmovaps	%ymm8, 128(%rsp)
	vmovaps	%ymm5, 160(%rsp)
	vmovaps	%ymm4, 192(%rsp)
	vmovaps	%ymm3, 224(%rsp)
	vmovaps	%ymm1, 256(%rsp)
.Lwin_pair_tmp1712:
	vpbroadcastd	(%r9,%rdx), %ymm1
.Lwin_pair_tmp1713:
	vmovdqa	-480(%rcx,%rdx,8), %ymm0
.Lwin_pair_tmp1714:
	vmovdqa	-448(%rcx,%rdx,8), %ymm4
.Lwin_pair_tmp1715:
	vmovdqa	-416(%rcx,%rdx,8), %ymm11
	vmovdqa	-384(%rcx,%rdx,8), %ymm10
.Lwin_pair_tmp1716:
	vpmaddubsw	%ymm1, %ymm0, %ymm2
.Lwin_pair_tmp1717:
	vpmaddubsw	%ymm1, %ymm4, %ymm3
.Lwin_pair_tmp1718:
.Lwin_pair_tmp1719:
.Lwin_pair_tmp1720:
	vpbroadcastd	(%rdi,%rdx), %ymm5
.Lwin_pair_tmp1721:
	vpmaddubsw	%ymm5, %ymm0, %ymm1
.Lwin_pair_tmp1722:
.Lwin_pair_tmp1723:
	vpmaddubsw	%ymm5, %ymm4, %ymm12
	vpbroadcastd	(%rsi,%rdx), %ymm5
.Lwin_pair_tmp1724:
.Lwin_pair_tmp1725:
.Lwin_pair_tmp1726:
	vpmaddubsw	%ymm5, %ymm0, %ymm14
	vpmaddubsw	%ymm5, %ymm4, %ymm15
.Lwin_pair_tmp1727:
.Lwin_pair_tmp1728:
.Lwin_pair_tmp1729:
	vpbroadcastd	(%r8,%rdx), %ymm5
.Lwin_pair_tmp1730:
.Lwin_pair_tmp1731:
.Lwin_pair_tmp1732:
	vpmaddubsw	%ymm5, %ymm0, %ymm9
	vpmaddubsw	%ymm5, %ymm4, %ymm0
.Lwin_pair_tmp1733:
.Lwin_pair_tmp1734:
.Lwin_pair_tmp1735:
	vpbroadcastd	4(%r9,%rdx), %ymm4
.Lwin_pair_tmp1736:
.Lwin_pair_tmp1737:
	vpmaddubsw	%ymm4, %ymm11, %ymm5
	vpmaddubsw	%ymm4, %ymm10, %ymm4
.Lwin_pair_tmp1738:
.Lwin_pair_tmp1739:
	vpaddw	%ymm2, %ymm5, %ymm8
	vpaddw	%ymm3, %ymm4, %ymm13
.Lwin_pair_tmp1740:
	vpbroadcastd	4(%rdi,%rdx), %ymm2
.Lwin_pair_tmp1741:
.Lwin_pair_tmp1742:
.Lwin_pair_tmp1743:
	vpmaddubsw	%ymm2, %ymm11, %ymm3
	vpmaddubsw	%ymm2, %ymm10, %ymm2
.Lwin_pair_tmp1744:
.Lwin_pair_tmp1745:
	vpaddw	%ymm1, %ymm3, %ymm1
.Lwin_pair_tmp1746:
	vpbroadcastd	4(%rsi,%rdx), %ymm3
.Lwin_pair_tmp1747:
	vpaddw	%ymm2, %ymm12, %ymm4
.Lwin_pair_tmp1748:
.Lwin_pair_tmp1749:
	vpmaddubsw	%ymm3, %ymm11, %ymm2
	vpmaddubsw	%ymm3, %ymm10, %ymm3
.Lwin_pair_tmp1750:
.Lwin_pair_tmp1751:
.Lwin_pair_tmp1752:
	vpaddw	%ymm2, %ymm14, %ymm2
.Lwin_pair_tmp1753:
	vpaddw	%ymm3, %ymm15, %ymm15
.Lwin_pair_tmp1754:
.Lwin_pair_tmp1755:
	vpbroadcastd	4(%r8,%rdx), %ymm3
.Lwin_pair_tmp1756:
	vpmaddubsw	%ymm3, %ymm11, %ymm5
.Lwin_pair_tmp1757:
.Lwin_pair_tmp1758:
	vpmaddubsw	%ymm3, %ymm10, %ymm3
.Lwin_pair_tmp1759:
.Lwin_pair_tmp1760:
	vpaddw	%ymm5, %ymm9, %ymm9
.Lwin_pair_tmp1761:
	vpaddw	%ymm0, %ymm3, %ymm12
.Lwin_pair_tmp1762:
	vmovdqa	-352(%rcx,%rdx,8), %ymm0
.Lwin_pair_tmp1763:
	vpbroadcastd	8(%r9,%rdx), %ymm3
.Lwin_pair_tmp1764:
.Lwin_pair_tmp1765:
	vmovdqa	-320(%rcx,%rdx,8), %ymm5
.Lwin_pair_tmp1766:
	vpmaddubsw	%ymm3, %ymm0, %ymm10
	vpmaddubsw	%ymm3, %ymm5, %ymm11
.Lwin_pair_tmp1767:
.Lwin_pair_tmp1768:
.Lwin_pair_tmp1769:
	vpaddw	%ymm8, %ymm10, %ymm3
.Lwin_pair_tmp1770:
	vpaddw	%ymm13, %ymm11, %ymm13
.Lwin_pair_tmp1771:
.Lwin_pair_tmp1772:
	vpbroadcastd	8(%rdi,%rdx), %ymm8
.Lwin_pair_tmp1773:
	vpmaddubsw	%ymm8, %ymm0, %ymm10
.Lwin_pair_tmp1774:
.Lwin_pair_tmp1775:
	vpmaddubsw	%ymm8, %ymm5, %ymm8
.Lwin_pair_tmp1776:
.Lwin_pair_tmp1777:
	vpaddw	%ymm1, %ymm10, %ymm14
	vpaddw	%ymm4, %ymm8, %ymm10
.Lwin_pair_tmp1778:
.Lwin_pair_tmp1779:
	vpbroadcastd	8(%rsi,%rdx), %ymm1
.Lwin_pair_tmp1780:
.Lwin_pair_tmp1781:
	vpmaddubsw	%ymm1, %ymm0, %ymm4
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Lwin_pair_tmp1782:
.Lwin_pair_tmp1783:
	vpaddw	%ymm2, %ymm4, %ymm8
	vpaddw	%ymm1, %ymm15, %ymm11
.Lwin_pair_tmp1784:
	vpbroadcastd	8(%r8,%rdx), %ymm1
.Lwin_pair_tmp1785:
.Lwin_pair_tmp1786:
.Lwin_pair_tmp1787:
	vpmaddubsw	%ymm1, %ymm0, %ymm0
	vpmaddubsw	%ymm1, %ymm5, %ymm1
.Lwin_pair_tmp1788:
.Lwin_pair_tmp1789:
	vpaddw	%ymm0, %ymm9, %ymm0
.Lwin_pair_tmp1790:
	vpaddw	%ymm1, %ymm12, %ymm1
.Lwin_pair_tmp1791:
	vmovdqa	-288(%rcx,%rdx,8), %ymm15
.Lwin_pair_tmp1792:
.Lwin_pair_tmp1793:
	vmovdqa	-256(%rcx,%rdx,8), %ymm5
.Lwin_pair_tmp1794:
	vpbroadcastd	12(%r9,%rdx), %ymm2
.Lwin_pair_tmp1795:
.Lwin_pair_tmp1796:
	vpmaddubsw	%ymm2, %ymm15, %ymm4
	vpmaddubsw	%ymm2, %ymm5, %ymm2
.Lwin_pair_tmp1797:
.Lwin_pair_tmp1798:
	vpaddw	%ymm3, %ymm4, %ymm12
	vpaddw	%ymm2, %ymm13, %ymm13
.Lwin_pair_tmp1799:
	vpbroadcastd	12(%rdi,%rdx), %ymm2
.Lwin_pair_tmp1800:
.Lwin_pair_tmp1801:
.Lwin_pair_tmp1802:
	vpmaddubsw	%ymm2, %ymm15, %ymm3
	vpmaddubsw	%ymm2, %ymm5, %ymm2
.Lwin_pair_tmp1803:
.Lwin_pair_tmp1804:
	vpaddw	%ymm3, %ymm14, %ymm9
.Lwin_pair_tmp1805:
	vpbroadcastd	12(%rsi,%rdx), %ymm3
.Lwin_pair_tmp1806:
	vpaddw	%ymm2, %ymm10, %ymm4
.Lwin_pair_tmp1807:
.Lwin_pair_tmp1808:
	vpmaddubsw	%ymm3, %ymm15, %ymm2
	vpmaddubsw	%ymm3, %ymm5, %ymm3
.Lwin_pair_tmp1809:
.Lwin_pair_tmp1810:
.Lwin_pair_tmp1811:
	vpaddw	%ymm2, %ymm8, %ymm2
.Lwin_pair_tmp1812:
	vpaddw	%ymm3, %ymm11, %ymm3
.Lwin_pair_tmp1813:
.Lwin_pair_tmp1814:
	vpbroadcastd	12(%r8,%rdx), %ymm8
.Lwin_pair_tmp1815:
	vpmaddubsw	%ymm8, %ymm15, %ymm10
.Lwin_pair_tmp1816:
.Lwin_pair_tmp1817:
	vpmaddubsw	%ymm8, %ymm5, %ymm5
.Lwin_pair_tmp1818:
.Lwin_pair_tmp1819:
	vpaddw	%ymm0, %ymm10, %ymm0
.Lwin_pair_tmp1820:
	vpaddw	%ymm1, %ymm5, %ymm1
.Lwin_pair_tmp1821:
	vmovdqa	-224(%rcx,%rdx,8), %ymm5
.Lwin_pair_tmp1822:
	vpbroadcastd	16(%r9,%rdx), %ymm8
.Lwin_pair_tmp1823:
.Lwin_pair_tmp1824:
	vmovdqa	-192(%rcx,%rdx,8), %ymm14
.Lwin_pair_tmp1825:
	vpmaddubsw	%ymm8, %ymm5, %ymm10
	vpmaddubsw	%ymm8, %ymm14, %ymm8
.Lwin_pair_tmp1826:
.Lwin_pair_tmp1827:
.Lwin_pair_tmp1828:
	vpaddw	%ymm12, %ymm10, %ymm12
.Lwin_pair_tmp1829:
	vpaddw	%ymm13, %ymm8, %ymm13
.Lwin_pair_tmp1830:
.Lwin_pair_tmp1831:
	vpbroadcastd	16(%rdi,%rdx), %ymm8
.Lwin_pair_tmp1832:
	vpmaddubsw	%ymm8, %ymm5, %ymm10
.Lwin_pair_tmp1833:
.Lwin_pair_tmp1834:
	vpmaddubsw	%ymm8, %ymm14, %ymm8
.Lwin_pair_tmp1835:
.Lwin_pair_tmp1836:
	vpaddw	%ymm9, %ymm10, %ymm9
.Lwin_pair_tmp1837:
	vpaddw	%ymm4, %ymm8, %ymm10
.Lwin_pair_tmp1838:
.Lwin_pair_tmp1839:
	vpbroadcastd	16(%rsi,%rdx), %ymm4
.Lwin_pair_tmp1840:
.Lwin_pair_tmp1841:
	vpmaddubsw	%ymm4, %ymm5, %ymm8
	vpmaddubsw	%ymm4, %ymm14, %ymm4
.Lwin_pair_tmp1842:
.Lwin_pair_tmp1843:
	vpaddw	%ymm2, %ymm8, %ymm8
.Lwin_pair_tmp1844:
	vpaddw	%ymm3, %ymm4, %ymm11
.Lwin_pair_tmp1845:
	vpbroadcastd	16(%r8,%rdx), %ymm2
.Lwin_pair_tmp1846:
.Lwin_pair_tmp1847:
.Lwin_pair_tmp1848:
	vpmaddubsw	%ymm2, %ymm5, %ymm3
	vpmaddubsw	%ymm2, %ymm14, %ymm2
.Lwin_pair_tmp1849:
.Lwin_pair_tmp1850:
	vpaddw	%ymm0, %ymm3, %ymm0
.Lwin_pair_tmp1851:
	vpaddw	%ymm1, %ymm2, %ymm1
.Lwin_pair_tmp1852:
	vmovdqa	-160(%rcx,%rdx,8), %ymm5
.Lwin_pair_tmp1853:
.Lwin_pair_tmp1854:
	vmovdqa	-128(%rcx,%rdx,8), %ymm14
.Lwin_pair_tmp1855:
	vpbroadcastd	20(%r9,%rdx), %ymm2
.Lwin_pair_tmp1856:
.Lwin_pair_tmp1857:
	vpmaddubsw	%ymm2, %ymm5, %ymm3
	vpmaddubsw	%ymm2, %ymm14, %ymm2
.Lwin_pair_tmp1858:
.Lwin_pair_tmp1859:
	vpaddw	%ymm3, %ymm12, %ymm12
.Lwin_pair_tmp1860:
	vpaddw	%ymm2, %ymm13, %ymm13
.Lwin_pair_tmp1861:
	vpbroadcastd	20(%rdi,%rdx), %ymm2
.Lwin_pair_tmp1862:
.Lwin_pair_tmp1863:
.Lwin_pair_tmp1864:
	vpmaddubsw	%ymm2, %ymm5, %ymm3
	vpmaddubsw	%ymm2, %ymm14, %ymm2
.Lwin_pair_tmp1865:
.Lwin_pair_tmp1866:
	vpaddw	%ymm3, %ymm9, %ymm9
.Lwin_pair_tmp1867:
	vpbroadcastd	20(%rsi,%rdx), %ymm3
.Lwin_pair_tmp1868:
	vpaddw	%ymm2, %ymm10, %ymm4
.Lwin_pair_tmp1869:
.Lwin_pair_tmp1870:
	vpmaddubsw	%ymm3, %ymm5, %ymm2
	vpmaddubsw	%ymm3, %ymm14, %ymm3
.Lwin_pair_tmp1871:
.Lwin_pair_tmp1872:
.Lwin_pair_tmp1873:
	vpaddw	%ymm2, %ymm8, %ymm2
.Lwin_pair_tmp1874:
	vpaddw	%ymm3, %ymm11, %ymm3
.Lwin_pair_tmp1875:
.Lwin_pair_tmp1876:
	vpbroadcastd	20(%r8,%rdx), %ymm8
.Lwin_pair_tmp1877:
	vpmaddubsw	%ymm8, %ymm5, %ymm5
.Lwin_pair_tmp1878:
.Lwin_pair_tmp1879:
	vpmaddubsw	%ymm8, %ymm14, %ymm8
.Lwin_pair_tmp1880:
.Lwin_pair_tmp1881:
	vpaddw	%ymm0, %ymm5, %ymm0
.Lwin_pair_tmp1882:
	vpaddw	%ymm1, %ymm8, %ymm1
.Lwin_pair_tmp1883:
	vmovdqa	-96(%rcx,%rdx,8), %ymm5
.Lwin_pair_tmp1884:
	vpbroadcastd	24(%r9,%rdx), %ymm10
.Lwin_pair_tmp1885:
.Lwin_pair_tmp1886:
	vmovdqa	-64(%rcx,%rdx,8), %ymm8
.Lwin_pair_tmp1887:
	vpmaddubsw	%ymm10, %ymm5, %ymm11
	vpmaddubsw	%ymm10, %ymm8, %ymm14
.Lwin_pair_tmp1888:
.Lwin_pair_tmp1889:
.Lwin_pair_tmp1890:
	vpaddw	%ymm12, %ymm11, %ymm10
.Lwin_pair_tmp1891:
	vpaddw	%ymm13, %ymm14, %ymm14
.Lwin_pair_tmp1892:
.Lwin_pair_tmp1893:
	vpbroadcastd	24(%rdi,%rdx), %ymm11
.Lwin_pair_tmp1894:
	vpmaddubsw	%ymm11, %ymm5, %ymm12
.Lwin_pair_tmp1895:
.Lwin_pair_tmp1896:
	vpmaddubsw	%ymm11, %ymm8, %ymm11
.Lwin_pair_tmp1897:
.Lwin_pair_tmp1898:
	vpaddw	%ymm9, %ymm12, %ymm9
.Lwin_pair_tmp1899:
	vpaddw	%ymm4, %ymm11, %ymm11
.Lwin_pair_tmp1900:
.Lwin_pair_tmp1901:
	vpbroadcastd	24(%rsi,%rdx), %ymm4
.Lwin_pair_tmp1902:
.Lwin_pair_tmp1903:
	vpmaddubsw	%ymm4, %ymm5, %ymm12
	vpmaddubsw	%ymm4, %ymm8, %ymm4
.Lwin_pair_tmp1904:
.Lwin_pair_tmp1905:
	vpaddw	%ymm2, %ymm12, %ymm15
	vpaddw	%ymm3, %ymm4, %ymm12
.Lwin_pair_tmp1906:
	vpbroadcastd	24(%r8,%rdx), %ymm2
.Lwin_pair_tmp1907:
.Lwin_pair_tmp1908:
.Lwin_pair_tmp1909:
	vpmaddubsw	%ymm2, %ymm5, %ymm3
	vpmaddubsw	%ymm2, %ymm8, %ymm2
.Lwin_pair_tmp1910:
.Lwin_pair_tmp1911:
	vpaddw	%ymm0, %ymm3, %ymm13
	vpaddw	%ymm1, %ymm2, %ymm8
.Lwin_pair_tmp1912:
	vmovdqa	-32(%rcx,%rdx,8), %ymm2
.Lwin_pair_tmp1913:
.Lwin_pair_tmp1914:
	vmovdqa	(%rcx,%rdx,8), %ymm3
.Lwin_pair_tmp1915:
	vpbroadcastd	28(%r9,%rdx), %ymm0
.Lwin_pair_tmp1916:
.Lwin_pair_tmp1917:
	vpmaddubsw	%ymm0, %ymm2, %ymm1
	vpmaddubsw	%ymm0, %ymm3, %ymm0
.Lwin_pair_tmp1918:
.Lwin_pair_tmp1919:
	vpaddw	%ymm1, %ymm10, %ymm1
.Lwin_pair_tmp1920:
	vpaddw	%ymm0, %ymm14, %ymm0
.Lwin_pair_tmp1921:
	vpbroadcastd	28(%rdi,%rdx), %ymm4
.Lwin_pair_tmp1922:
.Lwin_pair_tmp1923:
.Lwin_pair_tmp1924:
	vpmaddubsw	%ymm4, %ymm2, %ymm5
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Lwin_pair_tmp1925:
.Lwin_pair_tmp1926:
	vpaddw	%ymm5, %ymm9, %ymm6
.Lwin_pair_tmp1927:
	vmovaps	96(%rsp), %ymm9
	vpbroadcastd	28(%rsi,%rdx), %ymm5
.Lwin_pair_tmp1928:
	vpaddw	%ymm4, %ymm11, %ymm14
.Lwin_pair_tmp1929:
.Lwin_pair_tmp1930:
	vmovaps	%ymm6, 64(%rsp)
.Lwin_pair_tmp1931:
	vpmaddubsw	%ymm5, %ymm2, %ymm4
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Lwin_pair_tmp1932:
.Lwin_pair_tmp1933:
.Lwin_pair_tmp1934:
	vpaddw	%ymm4, %ymm15, %ymm11
.Lwin_pair_tmp1935:
	vpbroadcastd	28(%r8,%rdx), %ymm4
.Lwin_pair_tmp1936:
	vpaddw	%ymm5, %ymm12, %ymm15
	vmovaps	160(%rsp), %ymm5
	vpmaddubsw	%ymm4, %ymm2, %ymm2
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vmovaps	192(%rsp), %ymm4
.Lwin_pair_tmp1937:
.Lwin_pair_tmp1938:
.Lwin_pair_tmp1939:
.Lwin_pair_tmp1940:
	vpaddw	%ymm2, %ymm13, %ymm13
.Lwin_pair_tmp1941:
	vpaddw	%ymm3, %ymm8, %ymm12
.Lwin_pair_tmp1942:
	vmovaps	128(%rsp), %ymm8
	vmovaps	224(%rsp), %ymm3
.Lwin_pair_tmp1943:
	vpbroadcastd	32(%r9,%rdx), %ymm2
.Lwin_pair_tmp1944:
.Lwin_pair_tmp1945:
.Lwin_pair_tmp1946:
	vpmaddwd	%ymm7, %ymm1, %ymm1
	vpaddd	%ymm2, %ymm1, %ymm1
.Lwin_pair_tmp1947:
	vpmaddwd	%ymm7, %ymm0, %ymm0
	vpaddd	%ymm2, %ymm0, %ymm0
.Lwin_pair_tmp1948:
.Lwin_pair_tmp1949:
	vbroadcastss	60(%r9,%rdx), %ymm2
.Lwin_pair_tmp1950:
	vbroadcastss	.Lwin_pair_CPI26_1(%rip), %ymm6
.Lwin_pair_tmp1951:
	vaddps	%ymm6, %ymm1, %ymm1
.Lwin_pair_tmp1952:
	vmovaps	(%rsp), %ymm10
	vfmadd231ps	%ymm1, %ymm2, %ymm10
.Lwin_pair_tmp1953:
	vmovaps	%ymm10, (%rsp)
.Lwin_pair_tmp1954:
.Lwin_pair_tmp1955:
	vaddps	%ymm6, %ymm0, %ymm0
.Lwin_pair_tmp1956:
	vmovaps	32(%rsp), %ymm1
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Lwin_pair_tmp1957:
	vmovaps	%ymm1, 32(%rsp)
.Lwin_pair_tmp1958:
	vpbroadcastd	32(%rdi,%rdx), %ymm0
.Lwin_pair_tmp1959:
	vpmaddwd	64(%rsp), %ymm7, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_pair_tmp1960:
	vpmaddwd	%ymm7, %ymm14, %ymm2
.Lwin_pair_tmp1961:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_pair_tmp1962:
	vbroadcastss	60(%rdi,%rdx), %ymm2
.Lwin_pair_tmp1963:
.Lwin_pair_tmp1964:
	vaddps	%ymm6, %ymm1, %ymm1
.Lwin_pair_tmp1965:
	vfmadd231ps	%ymm1, %ymm2, %ymm9
.Lwin_pair_tmp1966:
.Lwin_pair_tmp1967:
	vaddps	%ymm6, %ymm0, %ymm0
.Lwin_pair_tmp1968:
	vfmadd231ps	%ymm0, %ymm2, %ymm8
.Lwin_pair_tmp1969:
	vpbroadcastd	32(%rsi,%rdx), %ymm0
.Lwin_pair_tmp1970:
	vpmaddwd	%ymm7, %ymm11, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_pair_tmp1971:
	vpmaddwd	%ymm7, %ymm15, %ymm2
.Lwin_pair_tmp1972:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_pair_tmp1973:
.Lwin_pair_tmp1974:
	vbroadcastss	60(%rsi,%rdx), %ymm2
.Lwin_pair_tmp1975:
	vaddps	%ymm6, %ymm1, %ymm1
.Lwin_pair_tmp1976:
	vfmadd231ps	%ymm1, %ymm2, %ymm5
.Lwin_pair_tmp1977:
.Lwin_pair_tmp1978:
	vaddps	%ymm6, %ymm0, %ymm0
.Lwin_pair_tmp1979:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Lwin_pair_tmp1980:
	vpbroadcastd	32(%r8,%rdx), %ymm0
.Lwin_pair_tmp1981:
	vpmaddwd	%ymm7, %ymm13, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_pair_tmp1982:
	vpmaddwd	%ymm7, %ymm12, %ymm2
.Lwin_pair_tmp1983:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_pair_tmp1984:
	vbroadcastss	60(%r8,%rdx), %ymm2
.Lwin_pair_tmp1985:
.Lwin_pair_tmp1986:
	vaddps	%ymm6, %ymm1, %ymm1
.Lwin_pair_tmp1987:
	vfmadd231ps	%ymm1, %ymm2, %ymm3
.Lwin_pair_tmp1988:
	vmovaps	256(%rsp), %ymm1
.Lwin_pair_tmp1989:
.Lwin_pair_tmp1990:
	vaddps	%ymm6, %ymm0, %ymm0
.Lwin_pair_tmp1991:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Lwin_pair_tmp1992:
	addq	$64, %rdx
	addl	$-1, %r11d
	jne	.Lwin_pair_BB26_2
.Lwin_pair_tmp1993:
.Lwin_pair_BB26_3:
	vmovaps	(%r10), %ymm0
	vmovaps	(%rsp), %ymm2
	vfmadd213ps	(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, (%rax)
.Lwin_pair_tmp1994:
	vmovaps	32(%r10), %ymm0
	vmovaps	32(%rsp), %ymm2
	vfmadd213ps	32(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Lwin_pair_tmp1995:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	64(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Lwin_pair_tmp1996:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	96(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Lwin_pair_tmp1997:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	128(%rax), %ymm5, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Lwin_pair_tmp1998:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Lwin_pair_tmp1999:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	192(%rax), %ymm3, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Lwin_pair_tmp2000:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Lwin_pair_tmp2001:
	vmovaps	160(%rbp), %xmm6
	vmovaps	176(%rbp), %xmm7
	vmovaps	192(%rbp), %xmm8
.Lwin_pair_tmp2002:
	vmovaps	208(%rbp), %xmm9
.Lwin_pair_tmp2003:
	vmovaps	224(%rbp), %xmm10
	vmovaps	240(%rbp), %xmm11
	vmovaps	256(%rbp), %xmm12
	vmovaps	272(%rbp), %xmm13
	vmovaps	288(%rbp), %xmm14
	vmovaps	304(%rbp), %xmm15
.Lwin_pair_tmp2004:
	leaq	320(%rbp), %rsp
.Lwin_pair_tmp2005:
	popq	%rdi
	popq	%rsi
	popq	%rbp
	vzeroupper
.Lwin_pair_tmp2006:
	retq
.Lwin_pair_tmp2007:
.Lwin_pair_func_end26:
	.p2align 5
.Lwin_pair_CPI26_1:
	.long	0xcb400000
	.p2align 5
.Lwin_pair_CPI26_2:
	.short	1
	.p2align 6
	.globl win_two
win_two:
.Lwin_two_func_begin26:
	pushq	%rbp
	pushq	%rsi
	pushq	%rdi
	subq	$448, %rsp
	leaq	128(%rsp), %rbp
	vmovdqa	%xmm15, 304(%rbp)
	vmovdqa	%xmm14, 288(%rbp)
	vmovaps	%xmm13, 272(%rbp)
	vmovdqa	%xmm12, 256(%rbp)
	vmovaps	%xmm11, 240(%rbp)
	vmovdqa	%xmm10, 224(%rbp)
	vmovaps	%xmm9, 208(%rbp)
	vmovaps	%xmm8, 192(%rbp)
	vmovaps	%xmm7, 176(%rbp)
	vmovdqa	%xmm6, 160(%rbp)
	andq	$-32, %rsp
.Lwin_two_tmp1617:
	movq	400(%rbp), %rax
	movq	392(%rbp), %r10
	movl	384(%rbp), %r11d
.Lwin_two_tmp1618:
	vxorps	%xmm1, %xmm1, %xmm1
.Lwin_two_tmp1619:
	vxorps	%xmm3, %xmm3, %xmm3
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm5, %xmm5, %xmm5
	vxorps	%xmm11, %xmm11, %xmm11
	vxorps	%xmm13, %xmm13, %xmm13
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
.Lwin_two_tmp1620:
	subl	%r9d, %r11d
	jle	.Lwin_two_BB26_3
.Lwin_two_tmp1621:
	shlq	$8, %r8
.Lwin_two_tmp1622:
	movslq	%r9d, %r9
.Lwin_two_tmp1623:
	movq	%r9, %rsi
	shlq	$9, %rsi
	addq	%rsi, %rcx
.Lwin_two_tmp1624:
	addq	$480, %rcx
	shlq	$6, %r9
	addq	%r8, %r9
	movq	24(%rdx), %r8
	addq	%r9, %r8
	movq	16(%rdx), %rsi
	addq	%r9, %rsi
	movq	8(%rdx), %rdi
	addq	%r9, %rdi
	addq	(%rdx), %r9
	xorl	%edx, %edx
.Lwin_two_tmp1625:
	.p2align	4
.Lwin_two_BB26_2:
	vmovaps	%ymm9, 32(%rsp)
	vmovaps	%ymm8, 64(%rsp)
	vmovaps	%ymm13, 96(%rsp)
	vmovaps	%ymm11, 128(%rsp)
	vmovaps	%ymm5, 160(%rsp)
	vmovaps	%ymm4, 192(%rsp)
	vmovaps	%ymm3, 224(%rsp)
	vmovaps	%ymm1, 256(%rsp)
.Lwin_two_tmp1626:
	vpbroadcastd	(%r9,%rdx), %ymm1
.Lwin_two_tmp1627:
	vpbroadcastd	(%rdi,%rdx), %ymm3
.Lwin_two_tmp1628:
	vmovdqa	-480(%rcx,%rdx,8), %ymm4
.Lwin_two_tmp1629:
	vmovdqa	-448(%rcx,%rdx,8), %ymm8
.Lwin_two_tmp1630:
	vmovdqa	-416(%rcx,%rdx,8), %ymm11
	vmovdqa	-384(%rcx,%rdx,8), %ymm10
.Lwin_two_tmp1631:
	vpmaddubsw	%ymm1, %ymm4, %ymm0
.Lwin_two_tmp1632:
	vpmaddubsw	%ymm1, %ymm8, %ymm1
.Lwin_two_tmp1633:
	vpmaddubsw	%ymm3, %ymm4, %ymm2
.Lwin_two_tmp1634:
	vpmaddubsw	%ymm3, %ymm8, %ymm3
.Lwin_two_tmp1635:
.Lwin_two_tmp1636:
.Lwin_two_tmp1637:
.Lwin_two_tmp1638:
	vpbroadcastd	(%rsi,%rdx), %ymm9
.Lwin_two_tmp1639:
.Lwin_two_tmp1640:
	vpbroadcastd	(%r8,%rdx), %ymm15
.Lwin_two_tmp1641:
	vpmaddubsw	%ymm9, %ymm4, %ymm12
.Lwin_two_tmp1642:
	vpmaddubsw	%ymm9, %ymm8, %ymm13
	vpmaddubsw	%ymm15, %ymm4, %ymm14
	vpmaddubsw	%ymm15, %ymm8, %ymm15
.Lwin_two_tmp1643:
.Lwin_two_tmp1644:
.Lwin_two_tmp1645:
	vpbroadcastd	4(%r9,%rdx), %ymm4
.Lwin_two_tmp1646:
.Lwin_two_tmp1647:
	vpbroadcastd	4(%rdi,%rdx), %ymm8
.Lwin_two_tmp1648:
	vpmaddubsw	%ymm4, %ymm11, %ymm9
.Lwin_two_tmp1649:
	vpmaddubsw	%ymm4, %ymm10, %ymm4
.Lwin_two_tmp1650:
	vpmaddubsw	%ymm8, %ymm11, %ymm5
	vpmaddubsw	%ymm8, %ymm10, %ymm6
.Lwin_two_tmp1651:
.Lwin_two_tmp1652:
	vpaddw	%ymm0, %ymm9, %ymm8
.Lwin_two_tmp1653:
	vpaddw	%ymm1, %ymm4, %ymm9
	vpaddw	%ymm2, %ymm5, %ymm0
	vpaddw	%ymm3, %ymm6, %ymm1
.Lwin_two_tmp1654:
	vpbroadcastd	4(%rsi,%rdx), %ymm2
.Lwin_two_tmp1655:
.Lwin_two_tmp1656:
.Lwin_two_tmp1657:
	vpbroadcastd	4(%r8,%rdx), %ymm3
.Lwin_two_tmp1658:
.Lwin_two_tmp1659:
	vpmaddubsw	%ymm2, %ymm11, %ymm4
	vpmaddubsw	%ymm2, %ymm10, %ymm2
.Lwin_two_tmp1660:
	vpmaddubsw	%ymm3, %ymm11, %ymm5
.Lwin_two_tmp1661:
	vpmaddubsw	%ymm3, %ymm10, %ymm3
.Lwin_two_tmp1662:
.Lwin_two_tmp1663:
	vpaddw	%ymm4, %ymm12, %ymm10
	vpaddw	%ymm2, %ymm13, %ymm11
	vpaddw	%ymm5, %ymm14, %ymm12
	vpaddw	%ymm3, %ymm15, %ymm13
.Lwin_two_tmp1664:
	vmovdqa	-352(%rcx,%rdx,8), %ymm2
.Lwin_two_tmp1665:
.Lwin_two_tmp1666:
	vmovdqa	-320(%rcx,%rdx,8), %ymm3
.Lwin_two_tmp1667:
	vpbroadcastd	8(%r9,%rdx), %ymm4
.Lwin_two_tmp1668:
.Lwin_two_tmp1669:
	vpbroadcastd	8(%rdi,%rdx), %ymm5
.Lwin_two_tmp1670:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
.Lwin_two_tmp1671:
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Lwin_two_tmp1672:
	vpmaddubsw	%ymm5, %ymm2, %ymm14
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Lwin_two_tmp1673:
.Lwin_two_tmp1674:
.Lwin_two_tmp1675:
	vpaddw	%ymm6, %ymm8, %ymm8
	vpaddw	%ymm4, %ymm9, %ymm9
	vpaddw	%ymm0, %ymm14, %ymm0
	vpaddw	%ymm1, %ymm5, %ymm1
.Lwin_two_tmp1676:
	vpbroadcastd	8(%rsi,%rdx), %ymm4
.Lwin_two_tmp1677:
.Lwin_two_tmp1678:
.Lwin_two_tmp1679:
	vpbroadcastd	8(%r8,%rdx), %ymm5
.Lwin_two_tmp1680:
.Lwin_two_tmp1681:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Lwin_two_tmp1682:
	vpmaddubsw	%ymm5, %ymm2, %ymm2
.Lwin_two_tmp1683:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
.Lwin_two_tmp1684:
	vpaddw	%ymm6, %ymm10, %ymm10
	vpaddw	%ymm4, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm12, %ymm12
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_two_tmp1685:
	vmovdqa	-288(%rcx,%rdx,8), %ymm2
.Lwin_two_tmp1686:
.Lwin_two_tmp1687:
	vmovdqa	-256(%rcx,%rdx,8), %ymm3
.Lwin_two_tmp1688:
	vpbroadcastd	12(%r9,%rdx), %ymm4
.Lwin_two_tmp1689:
.Lwin_two_tmp1690:
	vpbroadcastd	12(%rdi,%rdx), %ymm5
.Lwin_two_tmp1691:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
.Lwin_two_tmp1692:
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Lwin_two_tmp1693:
	vpmaddubsw	%ymm5, %ymm2, %ymm14
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Lwin_two_tmp1694:
.Lwin_two_tmp1695:
.Lwin_two_tmp1696:
	vpaddw	%ymm6, %ymm8, %ymm8
	vpaddw	%ymm4, %ymm9, %ymm9
	vpaddw	%ymm0, %ymm14, %ymm0
	vpaddw	%ymm1, %ymm5, %ymm1
.Lwin_two_tmp1697:
	vpbroadcastd	12(%rsi,%rdx), %ymm4
.Lwin_two_tmp1698:
.Lwin_two_tmp1699:
.Lwin_two_tmp1700:
	vpbroadcastd	12(%r8,%rdx), %ymm5
.Lwin_two_tmp1701:
.Lwin_two_tmp1702:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Lwin_two_tmp1703:
	vpmaddubsw	%ymm5, %ymm2, %ymm2
.Lwin_two_tmp1704:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
.Lwin_two_tmp1705:
	vpaddw	%ymm6, %ymm10, %ymm10
	vpaddw	%ymm4, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm12, %ymm12
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_two_tmp1706:
	vmovdqa	-224(%rcx,%rdx,8), %ymm2
.Lwin_two_tmp1707:
.Lwin_two_tmp1708:
	vmovdqa	-192(%rcx,%rdx,8), %ymm3
.Lwin_two_tmp1709:
	vpbroadcastd	16(%r9,%rdx), %ymm4
.Lwin_two_tmp1710:
.Lwin_two_tmp1711:
	vpbroadcastd	16(%rdi,%rdx), %ymm5
.Lwin_two_tmp1712:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
.Lwin_two_tmp1713:
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Lwin_two_tmp1714:
	vpmaddubsw	%ymm5, %ymm2, %ymm14
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Lwin_two_tmp1715:
.Lwin_two_tmp1716:
.Lwin_two_tmp1717:
	vpaddw	%ymm6, %ymm8, %ymm8
	vpaddw	%ymm4, %ymm9, %ymm9
	vpaddw	%ymm0, %ymm14, %ymm0
	vpaddw	%ymm1, %ymm5, %ymm1
.Lwin_two_tmp1718:
	vpbroadcastd	16(%rsi,%rdx), %ymm4
.Lwin_two_tmp1719:
.Lwin_two_tmp1720:
.Lwin_two_tmp1721:
	vpbroadcastd	16(%r8,%rdx), %ymm5
.Lwin_two_tmp1722:
.Lwin_two_tmp1723:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Lwin_two_tmp1724:
	vpmaddubsw	%ymm5, %ymm2, %ymm2
.Lwin_two_tmp1725:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
.Lwin_two_tmp1726:
	vpaddw	%ymm6, %ymm10, %ymm10
	vpaddw	%ymm4, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm12, %ymm12
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_two_tmp1727:
	vmovdqa	-160(%rcx,%rdx,8), %ymm2
.Lwin_two_tmp1728:
.Lwin_two_tmp1729:
	vmovdqa	-128(%rcx,%rdx,8), %ymm3
.Lwin_two_tmp1730:
	vpbroadcastd	20(%r9,%rdx), %ymm4
.Lwin_two_tmp1731:
.Lwin_two_tmp1732:
	vpbroadcastd	20(%rdi,%rdx), %ymm5
.Lwin_two_tmp1733:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
.Lwin_two_tmp1734:
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Lwin_two_tmp1735:
	vpmaddubsw	%ymm5, %ymm2, %ymm14
	vpmaddubsw	%ymm5, %ymm3, %ymm5
.Lwin_two_tmp1736:
.Lwin_two_tmp1737:
.Lwin_two_tmp1738:
	vpaddw	%ymm6, %ymm8, %ymm8
	vpaddw	%ymm4, %ymm9, %ymm9
	vpaddw	%ymm0, %ymm14, %ymm0
	vpaddw	%ymm1, %ymm5, %ymm1
.Lwin_two_tmp1739:
	vpbroadcastd	20(%rsi,%rdx), %ymm4
.Lwin_two_tmp1740:
.Lwin_two_tmp1741:
.Lwin_two_tmp1742:
	vpbroadcastd	20(%r8,%rdx), %ymm5
.Lwin_two_tmp1743:
.Lwin_two_tmp1744:
	vpmaddubsw	%ymm4, %ymm2, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm4
.Lwin_two_tmp1745:
	vpmaddubsw	%ymm5, %ymm2, %ymm2
.Lwin_two_tmp1746:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
.Lwin_two_tmp1747:
	vpaddw	%ymm6, %ymm10, %ymm14
	vpaddw	%ymm4, %ymm11, %ymm11
	vpaddw	%ymm2, %ymm12, %ymm15
	vpaddw	%ymm3, %ymm13, %ymm13
.Lwin_two_tmp1748:
	vmovdqa	-96(%rcx,%rdx,8), %ymm12
.Lwin_two_tmp1749:
.Lwin_two_tmp1750:
	vmovdqa	-64(%rcx,%rdx,8), %ymm4
.Lwin_two_tmp1751:
	vpbroadcastd	24(%r9,%rdx), %ymm2
.Lwin_two_tmp1752:
.Lwin_two_tmp1753:
	vpbroadcastd	24(%rdi,%rdx), %ymm3
.Lwin_two_tmp1754:
	vpmaddubsw	%ymm2, %ymm12, %ymm5
.Lwin_two_tmp1755:
	vpmaddubsw	%ymm2, %ymm4, %ymm6
	vpmaddubsw	%ymm3, %ymm12, %ymm10
	vpmaddubsw	%ymm3, %ymm4, %ymm7
.Lwin_two_tmp1756:
.Lwin_two_tmp1757:
	vpaddw	%ymm5, %ymm8, %ymm2
.Lwin_two_tmp1758:
	vpaddw	%ymm6, %ymm9, %ymm3
.Lwin_two_tmp1759:
	vpaddw	%ymm0, %ymm10, %ymm0
	vpaddw	%ymm1, %ymm7, %ymm10
.Lwin_two_tmp1760:
	vpbroadcastd	24(%rsi,%rdx), %ymm1
.Lwin_two_tmp1761:
.Lwin_two_tmp1762:
.Lwin_two_tmp1763:
	vpbroadcastd	24(%r8,%rdx), %ymm5
.Lwin_two_tmp1764:
.Lwin_two_tmp1765:
	vpmaddubsw	%ymm1, %ymm12, %ymm6
	vpmaddubsw	%ymm1, %ymm4, %ymm1
.Lwin_two_tmp1766:
	vpmaddubsw	%ymm5, %ymm12, %ymm7
.Lwin_two_tmp1767:
	vpmaddubsw	%ymm5, %ymm4, %ymm4
.Lwin_two_tmp1768:
	vpaddw	%ymm6, %ymm14, %ymm12
	vpaddw	%ymm1, %ymm11, %ymm14
	vpaddw	%ymm7, %ymm15, %ymm8
	vpaddw	%ymm4, %ymm13, %ymm9
.Lwin_two_tmp1769:
	vmovdqa	-32(%rcx,%rdx,8), %ymm4
.Lwin_two_tmp1770:
.Lwin_two_tmp1771:
	vmovdqa	(%rcx,%rdx,8), %ymm15
.Lwin_two_tmp1772:
	vpbroadcastd	28(%r9,%rdx), %ymm1
.Lwin_two_tmp1773:
.Lwin_two_tmp1774:
	vpbroadcastd	28(%rdi,%rdx), %ymm5
.Lwin_two_tmp1775:
	vpmaddubsw	%ymm1, %ymm4, %ymm6
.Lwin_two_tmp1776:
	vpmaddubsw	%ymm1, %ymm15, %ymm1
.Lwin_two_tmp1777:
	vpmaddubsw	%ymm5, %ymm4, %ymm7
	vpmaddubsw	%ymm5, %ymm15, %ymm5
.Lwin_two_tmp1778:
.Lwin_two_tmp1779:
.Lwin_two_tmp1780:
	vpaddw	%ymm2, %ymm6, %ymm2
	vmovaps	128(%rsp), %ymm11
	vpaddw	%ymm3, %ymm1, %ymm1
	vpaddw	%ymm0, %ymm7, %ymm6
.Lwin_two_tmp1781:
	vpbroadcastd	28(%rsi,%rdx), %ymm0
.Lwin_two_tmp1782:
	vpbroadcastd	28(%r8,%rdx), %ymm3
.Lwin_two_tmp1783:
	vpaddw	%ymm5, %ymm10, %ymm13
	vpmaddubsw	%ymm0, %ymm4, %ymm5
	vpmaddubsw	%ymm0, %ymm15, %ymm0
.Lwin_two_tmp1784:
	vpmaddubsw	%ymm3, %ymm4, %ymm4
	vpmaddubsw	%ymm3, %ymm15, %ymm3
.Lwin_two_tmp1785:
.Lwin_two_tmp1786:
.Lwin_two_tmp1787:
.Lwin_two_tmp1788:
	vmovaps	%ymm6, (%rsp)
.Lwin_two_tmp1789:
.Lwin_two_tmp1790:
	vpaddw	%ymm5, %ymm12, %ymm15
	vmovaps	160(%rsp), %ymm5
	vpaddw	%ymm0, %ymm14, %ymm14
	vpaddw	%ymm4, %ymm8, %ymm12
	vmovaps	64(%rsp), %ymm8
	vmovaps	192(%rsp), %ymm4
	vpaddw	%ymm3, %ymm9, %ymm10
.Lwin_two_tmp1791:
	vmovaps	32(%rsp), %ymm9
	vmovaps	224(%rsp), %ymm3
.Lwin_two_tmp1792:
	vpbroadcastd	32(%r9,%rdx), %ymm0
.Lwin_two_tmp1793:
.Lwin_two_tmp1794:
.Lwin_two_tmp1795:
.Lwin_two_tmp1796:
.Lwin_two_tmp1797:
	vpbroadcastw	.Lwin_two_CPI26_2(%rip), %ymm6
.Lwin_two_tmp1798:
	vpmaddwd	%ymm6, %ymm2, %ymm2
	vpaddd	%ymm0, %ymm2, %ymm2
.Lwin_two_tmp1799:
	vpmaddwd	%ymm6, %ymm1, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm0
.Lwin_two_tmp1800:
.Lwin_two_tmp1801:
	vbroadcastss	60(%r9,%rdx), %ymm1
.Lwin_two_tmp1802:
	vbroadcastss	.Lwin_two_CPI26_1(%rip), %ymm7
.Lwin_two_tmp1803:
	vaddps	%ymm7, %ymm2, %ymm2
.Lwin_two_tmp1804:
	vfmadd231ps	%ymm2, %ymm1, %ymm9
.Lwin_two_tmp1805:
.Lwin_two_tmp1806:
	vaddps	%ymm7, %ymm0, %ymm0
.Lwin_two_tmp1807:
	vfmadd231ps	%ymm0, %ymm1, %ymm8
.Lwin_two_tmp1808:
	vpbroadcastd	32(%rdi,%rdx), %ymm0
.Lwin_two_tmp1809:
	vpmaddwd	(%rsp), %ymm6, %ymm1
.Lwin_two_tmp1810:
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_two_tmp1811:
	vpmaddwd	%ymm6, %ymm13, %ymm2
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_two_tmp1812:
	vbroadcastss	60(%rdi,%rdx), %ymm2
.Lwin_two_tmp1813:
.Lwin_two_tmp1814:
	vaddps	%ymm7, %ymm1, %ymm1
.Lwin_two_tmp1815:
	vmovaps	96(%rsp), %ymm13
	vfmadd231ps	%ymm1, %ymm2, %ymm13
.Lwin_two_tmp1816:
.Lwin_two_tmp1817:
	vaddps	%ymm7, %ymm0, %ymm0
.Lwin_two_tmp1818:
	vfmadd231ps	%ymm0, %ymm2, %ymm11
.Lwin_two_tmp1819:
	vpbroadcastd	32(%rsi,%rdx), %ymm0
.Lwin_two_tmp1820:
	vpmaddwd	%ymm6, %ymm15, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_two_tmp1821:
	vpmaddwd	%ymm6, %ymm14, %ymm2
.Lwin_two_tmp1822:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_two_tmp1823:
.Lwin_two_tmp1824:
	vbroadcastss	60(%rsi,%rdx), %ymm2
.Lwin_two_tmp1825:
	vaddps	%ymm7, %ymm1, %ymm1
.Lwin_two_tmp1826:
	vfmadd231ps	%ymm1, %ymm2, %ymm5
.Lwin_two_tmp1827:
.Lwin_two_tmp1828:
	vaddps	%ymm7, %ymm0, %ymm0
.Lwin_two_tmp1829:
	vfmadd231ps	%ymm0, %ymm2, %ymm4
.Lwin_two_tmp1830:
	vpbroadcastd	32(%r8,%rdx), %ymm0
.Lwin_two_tmp1831:
	vpmaddwd	%ymm6, %ymm12, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Lwin_two_tmp1832:
	vpmaddwd	%ymm6, %ymm10, %ymm2
.Lwin_two_tmp1833:
	vpaddd	%ymm0, %ymm2, %ymm0
.Lwin_two_tmp1834:
	vbroadcastss	60(%r8,%rdx), %ymm2
.Lwin_two_tmp1835:
.Lwin_two_tmp1836:
	vaddps	%ymm7, %ymm1, %ymm1
.Lwin_two_tmp1837:
	vfmadd231ps	%ymm1, %ymm2, %ymm3
.Lwin_two_tmp1838:
	vmovaps	256(%rsp), %ymm1
.Lwin_two_tmp1839:
.Lwin_two_tmp1840:
	vaddps	%ymm7, %ymm0, %ymm0
.Lwin_two_tmp1841:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Lwin_two_tmp1842:
	addq	$64, %rdx
	addl	$-1, %r11d
	jne	.Lwin_two_BB26_2
.Lwin_two_tmp1843:
.Lwin_two_BB26_3:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, (%rax)
.Lwin_two_tmp1844:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	32(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Lwin_two_tmp1845:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	64(%rax), %ymm13, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Lwin_two_tmp1846:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	96(%rax), %ymm11, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Lwin_two_tmp1847:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	128(%rax), %ymm5, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Lwin_two_tmp1848:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Lwin_two_tmp1849:
	vmovaps	(%r10), %ymm0
	vfmadd213ps	192(%rax), %ymm3, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Lwin_two_tmp1850:
	vmovaps	32(%r10), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Lwin_two_tmp1851:
	vmovaps	160(%rbp), %xmm6
	vmovaps	176(%rbp), %xmm7
	vmovaps	192(%rbp), %xmm8
.Lwin_two_tmp1852:
	vmovaps	208(%rbp), %xmm9
.Lwin_two_tmp1853:
	vmovaps	224(%rbp), %xmm10
	vmovaps	240(%rbp), %xmm11
.Lwin_two_tmp1854:
	vmovaps	256(%rbp), %xmm12
	vmovaps	272(%rbp), %xmm13
.Lwin_two_tmp1855:
	vmovaps	288(%rbp), %xmm14
	vmovaps	304(%rbp), %xmm15
.Lwin_two_tmp1856:
	leaq	320(%rbp), %rsp
	popq	%rdi
	popq	%rsi
	popq	%rbp
	vzeroupper
.Lwin_two_tmp1857:
	retq
.Lwin_two_tmp1858:
.Lwin_two_func_end26:
	.p2align 5
.Lwin_two_CPI26_1:
	.long	0xcb400000
	.p2align 5
.Lwin_two_CPI26_2:
	.short	1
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
