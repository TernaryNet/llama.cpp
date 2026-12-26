	.p2align 6
	.globl one_0_1_qall
one_0_1_qall:
.Lone_0_1_qall_func_begin87:
	pushq	%rbp
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-32, %rsp
	subq	$832, %rsp
	movq	%rcx, 24(%rsp)
.Lone_0_1_qall_tmp10459:
	testq	%rsi, %rsi
.Lone_0_1_qall_tmp10460:
	jle	.Lone_0_1_qall_BB87_1
.Lone_0_1_qall_tmp10461:
	leaq	320(%rsp), %rax
	vxorps	%xmm5, %xmm5, %xmm5
	xorl	%ecx, %ecx
	leaq	288(%rsp), %r9
	vpbroadcastb	.Lone_0_1_qall_CPI87_13(%rip), %ymm4
	vpbroadcastw	.Lone_0_1_qall_CPI87_1(%rip), %ymm1
	vpbroadcastw	.Lone_0_1_qall_CPI87_2(%rip), %ymm2
	vpbroadcastw	.Lone_0_1_qall_CPI87_3(%rip), %ymm3
	vpbroadcastq	.Lone_0_1_qall_CPI87_4(%rip), %ymm6
	vpbroadcastq	.Lone_0_1_qall_CPI87_5(%rip), %ymm8
	vpbroadcastq	.Lone_0_1_qall_CPI87_7(%rip), %ymm7
	vmovdqa	.Lone_0_1_qall_CPI87_6(%rip), %ymm10
	vpbroadcastb	.Lone_0_1_qall_CPI87_14(%rip), %ymm11
	vpbroadcastb	.Lone_0_1_qall_CPI87_15(%rip), %ymm0
	vxorps	%xmm12, %xmm12, %xmm12
	vmovdqa	%ymm6, 64(%rsp)
	vmovdqa	%ymm8, 32(%rsp)
	jmp	.Lone_0_1_qall_BB87_4
.Lone_0_1_qall_tmp10462:
	.p2align	4
.Lone_0_1_qall_BB87_9:
	vmovaps	224(%rsp), %ymm9
.Lone_0_1_qall_tmp10463:
	vfmadd213ps	256(%rsp), %ymm4, %ymm9
.Lone_0_1_qall_tmp10464:
	vmovaps	160(%rsp), %ymm13
	vfmadd213ps	192(%rsp), %ymm0, %ymm13
.Lone_0_1_qall_tmp10465:
	addq	$1, %rcx
.Lone_0_1_qall_tmp10466:
	vmovaps	%ymm9, %ymm5
	vmovaps	%ymm13, %ymm12
	cmpq	%rsi, %rcx
	vpbroadcastb	.Lone_0_1_qall_CPI87_14(%rip), %ymm11
	vpbroadcastb	.Lone_0_1_qall_CPI87_15(%rip), %ymm0
	vpbroadcastb	.Lone_0_1_qall_CPI87_13(%rip), %ymm4
	vmovdqa	64(%rsp), %ymm6
	vmovdqa	32(%rsp), %ymm8
	vmovdqa	.Lone_0_1_qall_CPI87_6(%rip), %ymm10
.Lone_0_1_qall_tmp10467:
	je	.Lone_0_1_qall_BB87_2
.Lone_0_1_qall_tmp10468:
.Lone_0_1_qall_BB87_4:
	vmovaps	%ymm12, 192(%rsp)
.Lone_0_1_qall_tmp10469:
	vmovaps	%ymm5, 256(%rsp)
.Lone_0_1_qall_tmp10470:
	leaq	(%rcx,%rcx,4), %r8
	shlq	$7, %r8
.Lone_0_1_qall_tmp10471:
	vmovsd	16(%rdi,%r8), %xmm5
	vmovsd	(%rdi,%r8), %xmm12
	vmovlhps	%xmm5, %xmm12, %xmm5
	vcvtph2ps	%xmm5, %ymm5
.Lone_0_1_qall_tmp10472:
	vmovaps	%ymm5, 224(%rsp)
.Lone_0_1_qall_tmp10473:
	vmovsd	24(%rdi,%r8), %xmm5
	vmovsd	8(%rdi,%r8), %xmm12
	vmovlhps	%xmm5, %xmm12, %xmm5
	vcvtph2ps	%xmm5, %ymm5
.Lone_0_1_qall_tmp10474:
	movq	%rcx, %r10
	shlq	$8, %r10
	addq	%rdx, %r10
.Lone_0_1_qall_tmp10475:
	leaq	(%rdi,%r8), %r11
	addq	$32, %r11
.Lone_0_1_qall_tmp10476:
	vxorps	%xmm9, %xmm9, %xmm9
	vmovaps	%ymm9, 128(%rsp)
	vmovaps	%ymm9, 96(%rsp)
	xorl	%ebx, %ebx
	vmovaps	%ymm5, 160(%rsp)
.Lone_0_1_qall_tmp10477:
	.p2align	4
.Lone_0_1_qall_BB87_5:
	imulq	$152, %rbx, %r14
	addq	%r11, %r14
.Lone_0_1_qall_tmp10478:
	movb	$1, %r15b
.Lone_0_1_qall_tmp10479:
	movq	%r9, %r13
	xorl	%r8d, %r8d
.Lone_0_1_qall_tmp10480:
	.p2align	4
.Lone_0_1_qall_BB87_6:
	movq	%r8, %r12
	shlq	$4, %r12
	vmovdqu	(%r14,%r12), %xmm12
.Lone_0_1_qall_tmp10481:
	vmovdqu	64(%r14,%r12), %xmm13
.Lone_0_1_qall_tmp10482:
	vinserti128	$1, 32(%r14,%r12), %ymm12, %ymm15
.Lone_0_1_qall_tmp10483:
	vinserti128	$1, 96(%r14,%r12), %ymm13, %ymm12
.Lone_0_1_qall_tmp10484:
	vpand	%ymm4, %ymm15, %ymm13
	vpmaddubsw	%ymm1, %ymm13, %ymm5
.Lone_0_1_qall_tmp10485:
	vpmaddubsw	%ymm2, %ymm13, %ymm13
.Lone_0_1_qall_tmp10486:
	vpsrlw	$8, %ymm5, %ymm14
	vpand	%ymm3, %ymm13, %ymm9
	vpor	%ymm14, %ymm9, %ymm9
.Lone_0_1_qall_tmp10487:
	vmovdqa	%ymm9, (%r13)
.Lone_0_1_qall_tmp10488:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qall_tmp10489:
	vpmaddubsw	%ymm1, %ymm13, %ymm9
.Lone_0_1_qall_tmp10490:
	vpsrlw	$8, %ymm5, %ymm13
.Lone_0_1_qall_tmp10491:
	vpand	%ymm3, %ymm9, %ymm14
	vpor	%ymm13, %ymm14, %ymm13
.Lone_0_1_qall_tmp10492:
	vmovdqa	%ymm13, 64(%r13)
.Lone_0_1_qall_tmp10493:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qall_tmp10494:
	vpmaddubsw	%ymm1, %ymm9, %ymm9
.Lone_0_1_qall_tmp10495:
	vpsrlw	$8, %ymm5, %ymm5
.Lone_0_1_qall_tmp10496:
	vpand	%ymm3, %ymm9, %ymm9
.Lone_0_1_qall_tmp10497:
	vpor	%ymm5, %ymm9, %ymm5
.Lone_0_1_qall_tmp10498:
	vmovdqa	%ymm5, 128(%r13)
.Lone_0_1_qall_tmp10499:
	vpand	%ymm4, %ymm12, %ymm5
	vpmaddubsw	%ymm1, %ymm5, %ymm9
.Lone_0_1_qall_tmp10500:
	vpmaddubsw	%ymm2, %ymm5, %ymm5
.Lone_0_1_qall_tmp10501:
	vpsrlw	$8, %ymm9, %ymm13
	vpand	%ymm3, %ymm5, %ymm14
	vpor	%ymm13, %ymm14, %ymm13
.Lone_0_1_qall_tmp10502:
	movq	%r8, %r12
	shlq	$5, %r12
	vmovdqa	%ymm13, 160(%rax,%r12)
.Lone_0_1_qall_tmp10503:
	vpmaddubsw	%ymm1, %ymm9, %ymm9
.Lone_0_1_qall_tmp10504:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qall_tmp10505:
	vpsrlw	$8, %ymm9, %ymm13
	vpand	%ymm3, %ymm5, %ymm14
	vpor	%ymm13, %ymm14, %ymm13
.Lone_0_1_qall_tmp10506:
	vmovdqa	%ymm13, 256(%r13)
.Lone_0_1_qall_tmp10507:
	vpmaddubsw	%ymm1, %ymm9, %ymm9
.Lone_0_1_qall_tmp10508:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qall_tmp10509:
	vpsrlw	$8, %ymm9, %ymm9
.Lone_0_1_qall_tmp10510:
	vpand	%ymm3, %ymm5, %ymm5
.Lone_0_1_qall_tmp10511:
	vpor	%ymm5, %ymm9, %ymm5
.Lone_0_1_qall_tmp10512:
	vmovdqa	%ymm5, 320(%r13)
.Lone_0_1_qall_tmp10513:
	vpand	%ymm6, %ymm15, %ymm5
	vpaddw	%ymm12, %ymm12, %ymm9
	vpand	%ymm8, %ymm9, %ymm9
	vpor	%ymm5, %ymm9, %ymm5
	vpsllw	$3, %ymm5, %ymm5
.Lone_0_1_qall_tmp10514:
	vpbroadcastd	128(%r14,%r8,4), %ymm9
	vpshufb	%ymm10, %ymm9, %ymm9
.Lone_0_1_qall_tmp10515:
	vpand	%ymm7, %ymm9, %ymm9
	vpcmpeqb	%ymm7, %ymm9, %ymm9
	vpand	.Lone_0_1_qall_CPI87_8(%rip), %ymm9, %ymm9
.Lone_0_1_qall_tmp10516:
	vpbroadcastd	136(%r14,%r8,4), %ymm12
.Lone_0_1_qall_tmp10517:
	vpshufb	%ymm10, %ymm12, %ymm12
	vpand	%ymm7, %ymm12, %ymm12
	vpcmpeqb	%ymm7, %ymm12, %ymm12
	vpand	%ymm11, %ymm12, %ymm12
.Lone_0_1_qall_tmp10518:
	vpbroadcastd	144(%r14,%r8,4), %ymm13
.Lone_0_1_qall_tmp10519:
	vpor	%ymm12, %ymm9, %ymm9
.Lone_0_1_qall_tmp10520:
	vpshufb	%ymm10, %ymm13, %ymm12
	vpand	%ymm7, %ymm12, %ymm12
	vpcmpeqb	%ymm7, %ymm12, %ymm12
	vpand	%ymm0, %ymm12, %ymm12
.Lone_0_1_qall_tmp10521:
	vpor	%ymm12, %ymm9, %ymm9
	vpor	%ymm5, %ymm9, %ymm5
	vpmaddubsw	%ymm1, %ymm5, %ymm9
.Lone_0_1_qall_tmp10522:
	vpmaddubsw	%ymm2, %ymm5, %ymm5
.Lone_0_1_qall_tmp10523:
	vpsrlw	$8, %ymm9, %ymm12
	vpand	%ymm3, %ymm5, %ymm13
	vpor	%ymm12, %ymm13, %ymm12
.Lone_0_1_qall_tmp10524:
	vmovdqa	%ymm12, 352(%rax,%r12)
.Lone_0_1_qall_tmp10525:
	vpmaddubsw	%ymm1, %ymm9, %ymm9
.Lone_0_1_qall_tmp10526:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qall_tmp10527:
	vpsrlw	$8, %ymm9, %ymm9
.Lone_0_1_qall_tmp10528:
	vpand	%ymm3, %ymm5, %ymm5
.Lone_0_1_qall_tmp10529:
	vpor	%ymm5, %ymm9, %ymm5
.Lone_0_1_qall_tmp10530:
	vmovdqa	%ymm5, 416(%rax,%r12)
	movl	%r15d, %r12d
	movl	$1, %r8d
.Lone_0_1_qall_tmp10531:
	xorl	%r15d, %r15d
.Lone_0_1_qall_tmp10532:
	movq	%rax, %r13
.Lone_0_1_qall_tmp10533:
	testb	$1, %r12b
	jne	.Lone_0_1_qall_BB87_6
.Lone_0_1_qall_tmp10534:
	movq	%rbx, %r14
	shlq	$6, %r14
	vpbroadcastd	32(%r10,%r14), %ymm10
.Lone_0_1_qall_tmp10535:
	vpbroadcastd	(%r10,%r14), %ymm5
.Lone_0_1_qall_tmp10536:
	vmovdqa	288(%rsp), %ymm9
.Lone_0_1_qall_tmp10537:
	vmovdqa	320(%rsp), %ymm12
.Lone_0_1_qall_tmp10538:
	vmovdqa	352(%rsp), %ymm13
	vmovdqa	384(%rsp), %ymm14
	vpmaddubsw	%ymm5, %ymm9, %ymm9
	vpmaddubsw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qall_tmp10539:
.Lone_0_1_qall_tmp10540:
	vpbroadcastd	4(%r10,%r14), %ymm12
.Lone_0_1_qall_tmp10541:
	vpmaddubsw	%ymm12, %ymm13, %ymm13
.Lone_0_1_qall_tmp10542:
	vpaddw	%ymm9, %ymm13, %ymm9
	vpmaddubsw	%ymm12, %ymm14, %ymm12
.Lone_0_1_qall_tmp10543:
	vpaddw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qall_tmp10544:
.Lone_0_1_qall_tmp10545:
.Lone_0_1_qall_tmp10546:
	vmovdqa	416(%rsp), %ymm12
.Lone_0_1_qall_tmp10547:
	vmovdqa	448(%rsp), %ymm13
.Lone_0_1_qall_tmp10548:
	vpbroadcastd	8(%r10,%r14), %ymm14
	vpmaddubsw	%ymm14, %ymm12, %ymm12
.Lone_0_1_qall_tmp10549:
	vpaddw	%ymm9, %ymm12, %ymm9
	vpmaddubsw	%ymm14, %ymm13, %ymm12
.Lone_0_1_qall_tmp10550:
	vpaddw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qall_tmp10551:
.Lone_0_1_qall_tmp10552:
.Lone_0_1_qall_tmp10553:
	vmovdqa	480(%rsp), %ymm12
.Lone_0_1_qall_tmp10554:
	vpbroadcastd	12(%r10,%r14), %ymm13
	vmovdqa	512(%rsp), %ymm14
.Lone_0_1_qall_tmp10555:
	vpmaddubsw	%ymm13, %ymm12, %ymm12
.Lone_0_1_qall_tmp10556:
	vpaddw	%ymm9, %ymm12, %ymm9
	vpmaddubsw	%ymm13, %ymm14, %ymm12
.Lone_0_1_qall_tmp10557:
	vpaddw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qall_tmp10558:
.Lone_0_1_qall_tmp10559:
.Lone_0_1_qall_tmp10560:
	vmovdqa	544(%rsp), %ymm12
.Lone_0_1_qall_tmp10561:
	vmovdqa	576(%rsp), %ymm13
.Lone_0_1_qall_tmp10562:
	vpbroadcastd	16(%r10,%r14), %ymm14
	vpmaddubsw	%ymm14, %ymm12, %ymm12
.Lone_0_1_qall_tmp10563:
	vpaddw	%ymm9, %ymm12, %ymm9
	vpmaddubsw	%ymm14, %ymm13, %ymm12
.Lone_0_1_qall_tmp10564:
	vpaddw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qall_tmp10565:
.Lone_0_1_qall_tmp10566:
.Lone_0_1_qall_tmp10567:
	vmovdqa	608(%rsp), %ymm12
.Lone_0_1_qall_tmp10568:
	vpbroadcastd	20(%r10,%r14), %ymm13
	vmovdqa	640(%rsp), %ymm14
.Lone_0_1_qall_tmp10569:
	vpmaddubsw	%ymm13, %ymm12, %ymm12
.Lone_0_1_qall_tmp10570:
	vpaddw	%ymm9, %ymm12, %ymm9
	vpmaddubsw	%ymm13, %ymm14, %ymm12
.Lone_0_1_qall_tmp10571:
	vpaddw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qall_tmp10572:
.Lone_0_1_qall_tmp10573:
.Lone_0_1_qall_tmp10574:
	vmovdqa	672(%rsp), %ymm12
.Lone_0_1_qall_tmp10575:
	vmovdqa	704(%rsp), %ymm13
.Lone_0_1_qall_tmp10576:
	vpbroadcastd	24(%r10,%r14), %ymm14
	vpmaddubsw	%ymm14, %ymm12, %ymm12
.Lone_0_1_qall_tmp10577:
	vpaddw	%ymm9, %ymm12, %ymm9
	vpmaddubsw	%ymm14, %ymm13, %ymm12
.Lone_0_1_qall_tmp10578:
	vpaddw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qall_tmp10579:
.Lone_0_1_qall_tmp10580:
.Lone_0_1_qall_tmp10581:
	vmovdqa	736(%rsp), %ymm12
.Lone_0_1_qall_tmp10582:
	vpbroadcastd	28(%r10,%r14), %ymm13
	vmovdqa	768(%rsp), %ymm14
.Lone_0_1_qall_tmp10583:
	vpmaddubsw	%ymm13, %ymm12, %ymm12
.Lone_0_1_qall_tmp10584:
	vpaddw	%ymm9, %ymm12, %ymm9
	vpmaddubsw	%ymm13, %ymm14, %ymm12
.Lone_0_1_qall_tmp10585:
	vpaddw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qall_tmp10586:
.Lone_0_1_qall_tmp10587:
.Lone_0_1_qall_tmp10588:
	vpbroadcastw	.Lone_0_1_qall_CPI87_16(%rip), %ymm0
	vpmaddwd	%ymm0, %ymm9, %ymm9
	vpmaddwd	%ymm0, %ymm5, %ymm5
.Lone_0_1_qall_tmp10589:
	vpaddd	%ymm10, %ymm9, %ymm9
.Lone_0_1_qall_tmp10590:
	vpaddd	%ymm5, %ymm10, %ymm5
.Lone_0_1_qall_tmp10591:
.Lone_0_1_qall_tmp10592:
.Lone_0_1_qall_tmp10593:
	vbroadcastss	60(%r10,%r14), %ymm12
.Lone_0_1_qall_tmp10594:
	vbroadcastss	.Lone_0_1_qall_CPI87_12(%rip), %ymm0
.Lone_0_1_qall_tmp10595:
	vaddps	%ymm0, %ymm9, %ymm9
.Lone_0_1_qall_tmp10596:
	vmovaps	96(%rsp), %ymm4
	vfmadd231ps	%ymm9, %ymm12, %ymm4
.Lone_0_1_qall_tmp10597:
	vaddps	%ymm0, %ymm5, %ymm5
.Lone_0_1_qall_tmp10598:
	vmovaps	128(%rsp), %ymm0
	vfmadd231ps	%ymm5, %ymm12, %ymm0
.Lone_0_1_qall_tmp10599:
	cmpq	$3, %rbx
	je	.Lone_0_1_qall_BB87_9
.Lone_0_1_qall_tmp10600:
	vmovaps	%ymm4, 96(%rsp)
.Lone_0_1_qall_tmp10601:
	vmovaps	%ymm0, 128(%rsp)
.Lone_0_1_qall_tmp10602:
	addq	$1, %rbx
.Lone_0_1_qall_tmp10603:
	vpbroadcastb	.Lone_0_1_qall_CPI87_14(%rip), %ymm11
	vpbroadcastb	.Lone_0_1_qall_CPI87_15(%rip), %ymm0
	vpbroadcastb	.Lone_0_1_qall_CPI87_13(%rip), %ymm4
	vmovdqa	64(%rsp), %ymm6
	vmovdqa	32(%rsp), %ymm8
	vmovdqa	.Lone_0_1_qall_CPI87_6(%rip), %ymm10
.Lone_0_1_qall_tmp10604:
	jmp	.Lone_0_1_qall_BB87_5
.Lone_0_1_qall_tmp10605:
.Lone_0_1_qall_BB87_1:
	vxorps	%xmm9, %xmm9, %xmm9
.Lone_0_1_qall_tmp10606:
	vxorps	%xmm13, %xmm13, %xmm13
.Lone_0_1_qall_tmp10607:
.Lone_0_1_qall_BB87_2:
	vinsertf128	$1, %xmm13, %ymm9, %ymm0
	movq	24(%rsp), %rax
	vmovups	%ymm0, (%rax)
	vperm2f128	$49, %ymm13, %ymm9, %ymm0
	vmovups	%ymm0, 32(%rax)
.Lone_0_1_qall_tmp10608:
	leaq	-40(%rbp), %rsp
.Lone_0_1_qall_tmp10609:
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
.Lone_0_1_qall_tmp10610:
	retq
.Lone_0_1_qall_tmp10611:
.Lone_0_1_qall_func_end87:
	.p2align 5
.Lone_0_1_qall_CPI87_1:
	.byte	5
	.byte	0
	.p2align 5
.Lone_0_1_qall_CPI87_12:
	.long	0xcb400000
	.p2align 5
.Lone_0_1_qall_CPI87_13:
	.byte	254
	.p2align 5
.Lone_0_1_qall_CPI87_14:
	.byte	64
	.p2align 5
.Lone_0_1_qall_CPI87_15:
	.byte	128
	.zero	1
	.p2align 5
.Lone_0_1_qall_CPI87_16:
	.short	1
	.p2align 5
.Lone_0_1_qall_CPI87_2:
	.byte	0
	.byte	5
	.p2align 5
.Lone_0_1_qall_CPI87_3:
	.byte	0
	.byte	255
	.p2align 5
.Lone_0_1_qall_CPI87_4:
	.quad	72340172838076673
	.p2align 5
.Lone_0_1_qall_CPI87_5:
	.quad	144680345676153346
	.p2align 5
.Lone_0_1_qall_CPI87_6:
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.p2align 5
.Lone_0_1_qall_CPI87_7:
	.byte	1
	.byte	2
	.byte	4
	.byte	8
	.byte	16
	.byte	32
	.byte	64
	.byte	128
	.p2align 5
.Lone_0_1_qall_CPI87_8:
	.zero	32,32
	.p2align 6
	.globl one_0_1_qn1
one_0_1_qn1:
.Lone_0_1_qn1_func_begin87:
	pushq	%rbp
	movq	%rsp, %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-32, %rsp
	subq	$832, %rsp
	movq	%rcx, 24(%rsp)
.Lone_0_1_qn1_tmp10167:
	testq	%rsi, %rsi
.Lone_0_1_qn1_tmp10168:
	jle	.Lone_0_1_qn1_BB87_1
.Lone_0_1_qn1_tmp10169:
	leaq	320(%rsp), %rax
	vxorps	%xmm5, %xmm5, %xmm5
	xorl	%ecx, %ecx
	leaq	288(%rsp), %r9
	vpbroadcastb	.Lone_0_1_qn1_CPI87_13(%rip), %ymm4
	vpbroadcastw	.Lone_0_1_qn1_CPI87_1(%rip), %ymm1
	vpbroadcastw	.Lone_0_1_qn1_CPI87_2(%rip), %ymm2
	vpbroadcastw	.Lone_0_1_qn1_CPI87_3(%rip), %ymm3
	vpbroadcastq	.Lone_0_1_qn1_CPI87_4(%rip), %ymm10
	vpbroadcastq	.Lone_0_1_qn1_CPI87_5(%rip), %ymm8
	vpbroadcastq	.Lone_0_1_qn1_CPI87_7(%rip), %ymm7
	vmovdqa	.Lone_0_1_qn1_CPI87_6(%rip), %ymm6
	vpbroadcastb	.Lone_0_1_qn1_CPI87_14(%rip), %ymm11
	vpbroadcastb	.Lone_0_1_qn1_CPI87_15(%rip), %ymm0
	vxorps	%xmm12, %xmm12, %xmm12
	vmovaps	%ymm12, 32(%rsp)
	vmovdqa	%ymm10, 96(%rsp)
	vmovdqa	%ymm8, 64(%rsp)
	jmp	.Lone_0_1_qn1_BB87_4
.Lone_0_1_qn1_tmp10170:
	.p2align	4
.Lone_0_1_qn1_BB87_9:
	vmovaps	224(%rsp), %ymm12
.Lone_0_1_qn1_tmp10171:
	vfmadd213ps	256(%rsp), %ymm6, %ymm12
.Lone_0_1_qn1_tmp10172:
	vmovaps	192(%rsp), %ymm13
	vfmadd213ps	32(%rsp), %ymm4, %ymm13
.Lone_0_1_qn1_tmp10173:
	addq	$1, %rcx
.Lone_0_1_qn1_tmp10174:
	vmovaps	%ymm12, %ymm5
	vmovaps	%ymm13, 32(%rsp)
.Lone_0_1_qn1_tmp10175:
	cmpq	%rsi, %rcx
	vpbroadcastb	.Lone_0_1_qn1_CPI87_13(%rip), %ymm4
	vmovdqa	96(%rsp), %ymm10
	vmovdqa	64(%rsp), %ymm8
	vmovdqa	.Lone_0_1_qn1_CPI87_6(%rip), %ymm6
.Lone_0_1_qn1_tmp10176:
	je	.Lone_0_1_qn1_BB87_2
.Lone_0_1_qn1_tmp10177:
.Lone_0_1_qn1_BB87_4:
	vmovaps	%ymm5, 256(%rsp)
.Lone_0_1_qn1_tmp10178:
	leaq	(%rcx,%rcx,4), %r8
	shlq	$7, %r8
.Lone_0_1_qn1_tmp10179:
	vmovsd	16(%rdi,%r8), %xmm5
	vmovsd	(%rdi,%r8), %xmm12
	vmovlhps	%xmm5, %xmm12, %xmm5
	vcvtph2ps	%xmm5, %ymm5
.Lone_0_1_qn1_tmp10180:
	vmovaps	%ymm5, 224(%rsp)
.Lone_0_1_qn1_tmp10181:
	vmovsd	24(%rdi,%r8), %xmm5
	vmovsd	8(%rdi,%r8), %xmm12
	vmovlhps	%xmm5, %xmm12, %xmm5
	vcvtph2ps	%xmm5, %ymm5
.Lone_0_1_qn1_tmp10182:
	movq	%rcx, %r10
	shlq	$8, %r10
	addq	%rdx, %r10
.Lone_0_1_qn1_tmp10183:
	leaq	(%rdi,%r8), %r11
	addq	$32, %r11
.Lone_0_1_qn1_tmp10184:
	vxorps	%xmm12, %xmm12, %xmm12
	vmovaps	%ymm12, 160(%rsp)
	vmovaps	%ymm12, 128(%rsp)
	xorl	%ebx, %ebx
	vmovaps	%ymm5, 192(%rsp)
.Lone_0_1_qn1_tmp10185:
	.p2align	4
.Lone_0_1_qn1_BB87_5:
	imulq	$152, %rbx, %r14
	addq	%r11, %r14
.Lone_0_1_qn1_tmp10186:
	movb	$1, %r15b
.Lone_0_1_qn1_tmp10187:
	movq	%r9, %r13
	xorl	%r8d, %r8d
.Lone_0_1_qn1_tmp10188:
	.p2align	4
.Lone_0_1_qn1_BB87_6:
	movq	%r8, %r12
	shlq	$4, %r12
	vmovdqu	(%r14,%r12), %xmm12
.Lone_0_1_qn1_tmp10189:
	vmovdqu	64(%r14,%r12), %xmm13
.Lone_0_1_qn1_tmp10190:
	vinserti128	$1, 32(%r14,%r12), %ymm12, %ymm15
.Lone_0_1_qn1_tmp10191:
	vinserti128	$1, 96(%r14,%r12), %ymm13, %ymm12
.Lone_0_1_qn1_tmp10192:
	vpand	%ymm4, %ymm15, %ymm13
	vpmaddubsw	%ymm1, %ymm13, %ymm5
.Lone_0_1_qn1_tmp10193:
	vpmaddubsw	%ymm2, %ymm13, %ymm13
.Lone_0_1_qn1_tmp10194:
	vpsrlw	$8, %ymm5, %ymm14
	vpand	%ymm3, %ymm13, %ymm9
	vpor	%ymm14, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10195:
	vmovdqa	%ymm9, (%r13)
.Lone_0_1_qn1_tmp10196:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10197:
	vpmaddubsw	%ymm1, %ymm13, %ymm9
.Lone_0_1_qn1_tmp10198:
	vpsrlw	$8, %ymm5, %ymm13
.Lone_0_1_qn1_tmp10199:
	vpand	%ymm3, %ymm9, %ymm14
	vpor	%ymm13, %ymm14, %ymm13
.Lone_0_1_qn1_tmp10200:
	vmovdqa	%ymm13, 64(%r13)
.Lone_0_1_qn1_tmp10201:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10202:
	vpmaddubsw	%ymm1, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10203:
	vpsrlw	$8, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10204:
	vpand	%ymm3, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10205:
	vpor	%ymm5, %ymm9, %ymm5
.Lone_0_1_qn1_tmp10206:
	vmovdqa	%ymm5, 128(%r13)
.Lone_0_1_qn1_tmp10207:
	vpand	%ymm4, %ymm12, %ymm5
	vpmaddubsw	%ymm1, %ymm5, %ymm9
.Lone_0_1_qn1_tmp10208:
	vpmaddubsw	%ymm2, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10209:
	vpsrlw	$8, %ymm9, %ymm13
	vpand	%ymm3, %ymm5, %ymm14
	vpor	%ymm13, %ymm14, %ymm13
.Lone_0_1_qn1_tmp10210:
	movq	%r8, %r12
	shlq	$5, %r12
	vmovdqa	%ymm13, 160(%rax,%r12)
.Lone_0_1_qn1_tmp10211:
	vpmaddubsw	%ymm1, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10212:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10213:
	vpsrlw	$8, %ymm9, %ymm13
	vpand	%ymm3, %ymm5, %ymm14
	vpor	%ymm13, %ymm14, %ymm13
.Lone_0_1_qn1_tmp10214:
	vmovdqa	%ymm13, 256(%r13)
.Lone_0_1_qn1_tmp10215:
	vpmaddubsw	%ymm1, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10216:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10217:
	vpsrlw	$8, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10218:
	vpand	%ymm3, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10219:
	vpor	%ymm5, %ymm9, %ymm5
.Lone_0_1_qn1_tmp10220:
	vmovdqa	%ymm5, 320(%r13)
.Lone_0_1_qn1_tmp10221:
	vpand	%ymm10, %ymm15, %ymm5
	vpaddw	%ymm12, %ymm12, %ymm9
	vpand	%ymm8, %ymm9, %ymm9
	vpor	%ymm5, %ymm9, %ymm5
	vpsllw	$3, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10222:
	vpbroadcastd	128(%r14,%r8,4), %ymm9
	vpshufb	%ymm6, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10223:
	vpand	%ymm7, %ymm9, %ymm9
	vpcmpeqb	%ymm7, %ymm9, %ymm9
	vpand	.Lone_0_1_qn1_CPI87_8(%rip), %ymm9, %ymm9
.Lone_0_1_qn1_tmp10224:
	vpbroadcastd	136(%r14,%r8,4), %ymm12
.Lone_0_1_qn1_tmp10225:
	vpshufb	%ymm6, %ymm12, %ymm12
	vpand	%ymm7, %ymm12, %ymm12
	vpcmpeqb	%ymm7, %ymm12, %ymm12
	vpand	%ymm11, %ymm12, %ymm12
.Lone_0_1_qn1_tmp10226:
	vpbroadcastd	144(%r14,%r8,4), %ymm13
.Lone_0_1_qn1_tmp10227:
	vpor	%ymm12, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10228:
	vpshufb	%ymm6, %ymm13, %ymm12
	vpand	%ymm7, %ymm12, %ymm12
	vpcmpeqb	%ymm7, %ymm12, %ymm12
	vpand	%ymm0, %ymm12, %ymm12
.Lone_0_1_qn1_tmp10229:
	vpor	%ymm12, %ymm9, %ymm9
	vpor	%ymm5, %ymm9, %ymm5
	vpmaddubsw	%ymm1, %ymm5, %ymm9
.Lone_0_1_qn1_tmp10230:
	vpmaddubsw	%ymm2, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10231:
	vpsrlw	$8, %ymm9, %ymm12
	vpand	%ymm3, %ymm5, %ymm13
	vpor	%ymm12, %ymm13, %ymm12
.Lone_0_1_qn1_tmp10232:
	vmovdqa	%ymm12, 352(%rax,%r12)
.Lone_0_1_qn1_tmp10233:
	vpmaddubsw	%ymm1, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10234:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10235:
	vpsrlw	$8, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10236:
	vpand	%ymm3, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10237:
	vpor	%ymm5, %ymm9, %ymm5
.Lone_0_1_qn1_tmp10238:
	vmovdqa	%ymm5, 416(%rax,%r12)
	movl	%r15d, %r12d
	movl	$1, %r8d
.Lone_0_1_qn1_tmp10239:
	xorl	%r15d, %r15d
.Lone_0_1_qn1_tmp10240:
	movq	%rax, %r13
.Lone_0_1_qn1_tmp10241:
	testb	$1, %r12b
	jne	.Lone_0_1_qn1_BB87_6
.Lone_0_1_qn1_tmp10242:
	movq	%rbx, %r14
	shlq	$6, %r14
	vpbroadcastd	32(%r10,%r14), %ymm6
.Lone_0_1_qn1_tmp10243:
	vpbroadcastd	(%r10,%r14), %ymm5
.Lone_0_1_qn1_tmp10244:
	vmovdqa	288(%rsp), %ymm9
.Lone_0_1_qn1_tmp10245:
	vmovdqa	320(%rsp), %ymm12
.Lone_0_1_qn1_tmp10246:
	vmovdqa	352(%rsp), %ymm13
	vmovdqa	384(%rsp), %ymm14
	vpmaddubsw	%ymm5, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10247:
	vpmaddubsw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qn1_tmp10248:
	vpbroadcastd	4(%r10,%r14), %ymm12
	vpmaddubsw	%ymm12, %ymm13, %ymm13
.Lone_0_1_qn1_tmp10249:
	vpaddw	%ymm9, %ymm13, %ymm15
	vpmaddubsw	%ymm12, %ymm14, %ymm12
.Lone_0_1_qn1_tmp10250:
	vpaddw	%ymm5, %ymm12, %ymm4
.Lone_0_1_qn1_tmp10251:
	vmovdqa	416(%rsp), %ymm12
.Lone_0_1_qn1_tmp10252:
	vmovdqa	448(%rsp), %ymm13
.Lone_0_1_qn1_tmp10253:
	vpbroadcastd	8(%r10,%r14), %ymm14
	vpmaddubsw	%ymm14, %ymm12, %ymm12
	vpmaddubsw	%ymm14, %ymm13, %ymm13
.Lone_0_1_qn1_tmp10254:
	vmovdqa	480(%rsp), %ymm14
.Lone_0_1_qn1_tmp10255:
	vpbroadcastd	12(%r10,%r14), %ymm5
	vmovdqa	512(%rsp), %ymm9
.Lone_0_1_qn1_tmp10256:
	vpmaddubsw	%ymm5, %ymm14, %ymm14
.Lone_0_1_qn1_tmp10257:
	vpaddw	%ymm12, %ymm14, %ymm12
.Lone_0_1_qn1_tmp10258:
	vpaddw	%ymm15, %ymm12, %ymm12
	vpmaddubsw	%ymm5, %ymm9, %ymm5
.Lone_0_1_qn1_tmp10259:
	vpaddw	%ymm5, %ymm13, %ymm5
.Lone_0_1_qn1_tmp10260:
	vpaddw	%ymm4, %ymm5, %ymm4
.Lone_0_1_qn1_tmp10261:
	vmovdqa	544(%rsp), %ymm9
	vmovdqa	576(%rsp), %ymm13
.Lone_0_1_qn1_tmp10262:
	vpbroadcastd	16(%r10,%r14), %ymm14
.Lone_0_1_qn1_tmp10263:
	vpmaddubsw	%ymm14, %ymm9, %ymm9
	vpmaddubsw	%ymm14, %ymm13, %ymm13
.Lone_0_1_qn1_tmp10264:
	vmovdqa	608(%rsp), %ymm14
.Lone_0_1_qn1_tmp10265:
	vpbroadcastd	20(%r10,%r14), %ymm15
	vmovdqa	640(%rsp), %ymm5
.Lone_0_1_qn1_tmp10266:
	vpmaddubsw	%ymm15, %ymm14, %ymm14
.Lone_0_1_qn1_tmp10267:
	vpaddw	%ymm9, %ymm14, %ymm9
.Lone_0_1_qn1_tmp10268:
	vpmaddubsw	%ymm15, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10269:
	vpaddw	%ymm5, %ymm13, %ymm5
.Lone_0_1_qn1_tmp10270:
	vmovdqa	672(%rsp), %ymm13
	vpbroadcastd	24(%r10,%r14), %ymm14
.Lone_0_1_qn1_tmp10271:
	vmovdqa	704(%rsp), %ymm15
.Lone_0_1_qn1_tmp10272:
	vpmaddubsw	%ymm14, %ymm13, %ymm13
.Lone_0_1_qn1_tmp10273:
	vpaddw	%ymm9, %ymm13, %ymm9
	vpaddw	%ymm12, %ymm9, %ymm9
	vpmaddubsw	%ymm14, %ymm15, %ymm12
.Lone_0_1_qn1_tmp10274:
	vpaddw	%ymm5, %ymm12, %ymm5
	vpaddw	%ymm4, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10275:
	vmovdqa	736(%rsp), %ymm12
.Lone_0_1_qn1_tmp10276:
	vmovdqa	768(%rsp), %ymm13
.Lone_0_1_qn1_tmp10277:
	vpbroadcastd	28(%r10,%r14), %ymm14
.Lone_0_1_qn1_tmp10278:
	vpmaddubsw	%ymm14, %ymm12, %ymm12
.Lone_0_1_qn1_tmp10279:
	vpaddw	%ymm9, %ymm12, %ymm9
	vpmaddubsw	%ymm14, %ymm13, %ymm12
.Lone_0_1_qn1_tmp10280:
	vpaddw	%ymm5, %ymm12, %ymm5
.Lone_0_1_qn1_tmp10281:
	vpbroadcastw	.Lone_0_1_qn1_CPI87_16(%rip), %ymm4
	vpmaddwd	%ymm4, %ymm9, %ymm9
	vpmaddwd	%ymm4, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10282:
	vpaddd	%ymm6, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10283:
	vpaddd	%ymm6, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10284:
.Lone_0_1_qn1_tmp10285:
.Lone_0_1_qn1_tmp10286:
	vbroadcastss	60(%r10,%r14), %ymm12
.Lone_0_1_qn1_tmp10287:
	vbroadcastss	.Lone_0_1_qn1_CPI87_12(%rip), %ymm4
.Lone_0_1_qn1_tmp10288:
	vaddps	%ymm4, %ymm9, %ymm9
.Lone_0_1_qn1_tmp10289:
	vmovaps	128(%rsp), %ymm6
	vfmadd231ps	%ymm9, %ymm12, %ymm6
.Lone_0_1_qn1_tmp10290:
	vaddps	%ymm4, %ymm5, %ymm5
.Lone_0_1_qn1_tmp10291:
	vmovaps	160(%rsp), %ymm4
	vfmadd231ps	%ymm5, %ymm12, %ymm4
.Lone_0_1_qn1_tmp10292:
	cmpq	$3, %rbx
	je	.Lone_0_1_qn1_BB87_9
.Lone_0_1_qn1_tmp10293:
	vmovaps	%ymm6, 128(%rsp)
.Lone_0_1_qn1_tmp10294:
	vmovaps	%ymm4, 160(%rsp)
.Lone_0_1_qn1_tmp10295:
	addq	$1, %rbx
.Lone_0_1_qn1_tmp10296:
	vpbroadcastb	.Lone_0_1_qn1_CPI87_13(%rip), %ymm4
	vmovdqa	96(%rsp), %ymm10
	vmovdqa	64(%rsp), %ymm8
	vmovdqa	.Lone_0_1_qn1_CPI87_6(%rip), %ymm6
.Lone_0_1_qn1_tmp10297:
	jmp	.Lone_0_1_qn1_BB87_5
.Lone_0_1_qn1_tmp10298:
.Lone_0_1_qn1_BB87_1:
	vxorps	%xmm12, %xmm12, %xmm12
.Lone_0_1_qn1_tmp10299:
	vxorps	%xmm13, %xmm13, %xmm13
.Lone_0_1_qn1_tmp10300:
.Lone_0_1_qn1_BB87_2:
	vinsertf128	$1, %xmm13, %ymm12, %ymm0
	movq	24(%rsp), %rax
	vmovups	%ymm0, (%rax)
	vperm2f128	$49, %ymm13, %ymm12, %ymm0
	vmovups	%ymm0, 32(%rax)
.Lone_0_1_qn1_tmp10301:
	leaq	-40(%rbp), %rsp
.Lone_0_1_qn1_tmp10302:
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	vzeroupper
.Lone_0_1_qn1_tmp10303:
	retq
.Lone_0_1_qn1_tmp10304:
.Lone_0_1_qn1_func_end87:
	.p2align 5
.Lone_0_1_qn1_CPI87_1:
	.byte	5
	.byte	0
	.p2align 5
.Lone_0_1_qn1_CPI87_12:
	.long	0xcb400000
	.p2align 5
.Lone_0_1_qn1_CPI87_13:
	.byte	254
	.p2align 5
.Lone_0_1_qn1_CPI87_14:
	.byte	64
	.p2align 5
.Lone_0_1_qn1_CPI87_15:
	.byte	128
	.zero	1
	.p2align 5
.Lone_0_1_qn1_CPI87_16:
	.short	1
	.p2align 5
.Lone_0_1_qn1_CPI87_2:
	.byte	0
	.byte	5
	.p2align 5
.Lone_0_1_qn1_CPI87_3:
	.byte	0
	.byte	255
	.p2align 5
.Lone_0_1_qn1_CPI87_4:
	.quad	72340172838076673
	.p2align 5
.Lone_0_1_qn1_CPI87_5:
	.quad	144680345676153346
	.p2align 5
.Lone_0_1_qn1_CPI87_6:
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	2
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.byte	3
	.p2align 5
.Lone_0_1_qn1_CPI87_7:
	.byte	1
	.byte	2
	.byte	4
	.byte	8
	.byte	16
	.byte	32
	.byte	64
	.byte	128
	.p2align 5
.Lone_0_1_qn1_CPI87_8:
	.zero	32,32
	.p2align 6
	.globl one_1_2_qall
one_1_2_qall:
.Lone_1_2_qall_func_begin41:
	pushq	%rbp
	movq	%rsp, %rbp
.Lone_1_2_qall_tmp3659:
	pushq	%rbx
	andq	$-32, %rsp
	subq	$672, %rsp
.Lone_1_2_qall_tmp3660:
	testq	%rsi, %rsi
.Lone_1_2_qall_tmp3661:
	jle	.Lone_1_2_qall_BB41_1
.Lone_1_2_qall_tmp3662:
	leaq	160(%rdi), %rax
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, 32(%rsp)
	xorl	%r8d, %r8d
	vpbroadcastw	.Lone_1_2_qall_CPI41_2(%rip), %ymm2
	vpbroadcastw	.Lone_1_2_qall_CPI41_3(%rip), %ymm0
	vmovdqa	%ymm0, 160(%rsp)
	vpbroadcastw	.Lone_1_2_qall_CPI41_4(%rip), %ymm5
	vpbroadcastw	.Lone_1_2_qall_CPI41_7(%rip), %ymm0
	vmovdqa	%ymm0, 128(%rsp)
	vpxor	%xmm0, %xmm0, %xmm0
	vmovdqa	%ymm0, (%rsp)
	jmp	.Lone_1_2_qall_BB41_4
.Lone_1_2_qall_tmp3663:
.Lone_1_2_qall_tmp3664:
	.p2align	4
.Lone_1_2_qall_BB41_12:
	addq	$1, %r8
.Lone_1_2_qall_tmp3665:
	addq	$480, %rax
	addq	$256, %rdx
.Lone_1_2_qall_tmp3666:
	cmpq	%rsi, %r8
.Lone_1_2_qall_tmp3667:
	je	.Lone_1_2_qall_BB41_2
.Lone_1_2_qall_tmp3668:
.Lone_1_2_qall_BB41_4:
	imulq	$480, %r8, %r9
.Lone_1_2_qall_tmp3669:
	vmovsd	16(%rdi,%r9), %xmm0
	vmovsd	(%rdi,%r9), %xmm1
	vmovlhps	%xmm0, %xmm1, %xmm0
	vcvtph2ps	%xmm0, %ymm0
	vmovaps	%ymm0, 512(%rsp)
.Lone_1_2_qall_tmp3670:
	vmovsd	24(%rdi,%r9), %xmm0
	vmovsd	8(%rdi,%r9), %xmm1
	vmovlhps	%xmm0, %xmm1, %xmm0
	vcvtph2ps	%xmm0, %ymm0
	vmovaps	%ymm0, 544(%rsp)
.Lone_1_2_qall_tmp3671:
	vmovsd	48(%rdi,%r9), %xmm0
	vmovsd	32(%rdi,%r9), %xmm1
	vmovlhps	%xmm0, %xmm1, %xmm0
	vcvtph2ps	%xmm0, %ymm0
	vmovaps	%ymm0, 576(%rsp)
.Lone_1_2_qall_tmp3672:
	vmovsd	56(%rdi,%r9), %xmm0
	vmovsd	40(%rdi,%r9), %xmm1
	vmovlhps	%xmm0, %xmm1, %xmm0
	vcvtph2ps	%xmm0, %ymm0
	vmovaps	%ymm0, 608(%rsp)
.Lone_1_2_qall_tmp3673:
	vmovdqu	64(%rdi,%r9), %ymm0
	vpmaddubsw	.Lone_1_2_qall_CPI41_0(%rip), %ymm0, %ymm1
	vmovdqa	%ymm1, 96(%rsp)
	vpmaddubsw	.Lone_1_2_qall_CPI41_1(%rip), %ymm0, %ymm0
.Lone_1_2_qall_tmp3674:
	vmovdqa	%ymm0, 64(%rsp)
	movq	%rdx, %r9
	movq	%rax, %r10
	vpxor	%xmm0, %xmm0, %xmm0
	vpxor	%xmm1, %xmm1, %xmm1
	xorl	%r11d, %r11d
	jmp	.Lone_1_2_qall_BB41_5
.Lone_1_2_qall_tmp3675:
	.p2align	4
.Lone_1_2_qall_BB41_11:
	addq	$1, %r11
.Lone_1_2_qall_tmp3676:
	addq	$96, %r10
	addq	$64, %r9
	cmpq	$4, %r11
.Lone_1_2_qall_tmp3677:
	je	.Lone_1_2_qall_BB41_12
.Lone_1_2_qall_tmp3678:
.Lone_1_2_qall_BB41_5:
	vmovdqa	%ymm0, 448(%rsp)
.Lone_1_2_qall_tmp3679:
	vmovdqa	%ymm1, 480(%rsp)
.Lone_1_2_qall_tmp3680:
	vmovdqa	96(%rsp), %ymm13
	vmovdqa	64(%rsp), %ymm14
.Lone_1_2_qall_tmp3681:
	cmpq	$2, %r11
.Lone_1_2_qall_tmp3682:
	jb	.Lone_1_2_qall_BB41_7
.Lone_1_2_qall_tmp3683:
	vmovdqa	96(%rsp), %ymm0
.Lone_1_2_qall_tmp3684:
	vpmaddubsw	%ymm2, %ymm0, %ymm13
.Lone_1_2_qall_tmp3685:
	vmovdqa	64(%rsp), %ymm0
	vpmaddubsw	%ymm2, %ymm0, %ymm14
.Lone_1_2_qall_tmp3686:
.Lone_1_2_qall_BB41_7:
	vmovdqu	-64(%r10), %xmm0
	vmovdqu	-48(%r10), %xmm1
	vinserti128	$1, -32(%r10), %ymm0, %ymm0
	vpmaddubsw	%ymm2, %ymm0, %ymm3
	vmovdqa	160(%rsp), %ymm9
	vpmaddubsw	%ymm9, %ymm0, %ymm0
	vpsrlw	$8, %ymm3, %ymm4
	vpand	%ymm5, %ymm0, %ymm6
	vpor	%ymm4, %ymm6, %ymm4
	vmovdqa	.Lone_1_2_qall_CPI41_5(%rip), %ymm11
	vpshufb	%ymm4, %ymm11, %ymm6
.Lone_1_2_qall_tmp3687:
	vmovdqa	%ymm6, 256(%rsp)
	vmovdqa	.Lone_1_2_qall_CPI41_6(%rip), %ymm7
	vpshufb	%ymm4, %ymm7, %ymm4
.Lone_1_2_qall_tmp3688:
	vmovdqa	%ymm4, 320(%rsp)
	vpmaddubsw	%ymm2, %ymm3, %ymm3
	vpmaddubsw	%ymm2, %ymm0, %ymm0
	vpsrlw	$8, %ymm3, %ymm4
.Lone_1_2_qall_tmp3689:
	vpand	%ymm5, %ymm0, %ymm6
.Lone_1_2_qall_tmp3690:
	vpor	%ymm4, %ymm6, %ymm4
	vpshufb	%ymm4, %ymm11, %ymm6
.Lone_1_2_qall_tmp3691:
	vmovdqa	%ymm6, 352(%rsp)
	vpshufb	%ymm4, %ymm7, %ymm4
.Lone_1_2_qall_tmp3692:
	vmovdqa	%ymm4, 384(%rsp)
	vmovdqa	128(%rsp), %ymm6
.Lone_1_2_qall_tmp3693:
	vpmaddubsw	%ymm6, %ymm3, %ymm3
	vpmaddubsw	%ymm6, %ymm0, %ymm0
	vpsrlw	$8, %ymm3, %ymm3
	vpand	%ymm5, %ymm0, %ymm0
	vpor	%ymm3, %ymm0, %ymm0
	vinserti128	$1, -16(%r10), %ymm1, %ymm1
	vpshufb	%ymm0, %ymm7, %ymm0
.Lone_1_2_qall_tmp3694:
	vmovdqa	%ymm0, 416(%rsp)
	vpmaddubsw	%ymm2, %ymm1, %ymm0
.Lone_1_2_qall_tmp3695:
	vpmaddubsw	%ymm9, %ymm1, %ymm1
	vpsrlw	$8, %ymm0, %ymm3
	vpand	%ymm5, %ymm1, %ymm4
.Lone_1_2_qall_tmp3696:
	vpor	%ymm3, %ymm4, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm15
.Lone_1_2_qall_tmp3697:
	vpshufb	%ymm3, %ymm7, %ymm3
.Lone_1_2_qall_tmp3698:
	vmovdqa	%ymm3, 192(%rsp)
	vpmaddubsw	%ymm2, %ymm0, %ymm0
	vpmaddubsw	%ymm2, %ymm1, %ymm1
	vpsrlw	$8, %ymm0, %ymm3
.Lone_1_2_qall_tmp3699:
	vpand	%ymm5, %ymm1, %ymm4
	vpor	%ymm3, %ymm4, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm4
.Lone_1_2_qall_tmp3700:
	vmovdqa	%ymm4, 224(%rsp)
	vpshufb	%ymm3, %ymm7, %ymm3
.Lone_1_2_qall_tmp3701:
	vpmaddubsw	%ymm6, %ymm0, %ymm0
	vpmaddubsw	%ymm6, %ymm1, %ymm1
	vpsrlw	$8, %ymm0, %ymm0
	vpand	%ymm5, %ymm1, %ymm1
	vpor	%ymm0, %ymm1, %ymm0
	vpshufb	%ymm0, %ymm7, %ymm0
.Lone_1_2_qall_tmp3702:
	vmovdqa	%ymm0, 288(%rsp)
	vmovdqu	(%r10), %ymm0
.Lone_1_2_qall_tmp3703:
	vpmaddubsw	%ymm2, %ymm0, %ymm8
	vpmaddubsw	%ymm9, %ymm0, %ymm0
	vpsrlw	$8, %ymm8, %ymm1
	vpand	%ymm5, %ymm0, %ymm4
.Lone_1_2_qall_tmp3704:
	vpor	%ymm1, %ymm4, %ymm4
	vpshufb	%ymm4, %ymm11, %ymm1
.Lone_1_2_qall_tmp3705:
	vpshufb	%ymm4, %ymm7, %ymm4
.Lone_1_2_qall_tmp3706:
	vpmaddubsw	%ymm2, %ymm8, %ymm8
	vpmaddubsw	%ymm2, %ymm0, %ymm0
	vpsrlw	$8, %ymm8, %ymm9
	vpand	%ymm5, %ymm0, %ymm10
	vpor	%ymm9, %ymm10, %ymm10
	vpshufb	%ymm10, %ymm11, %ymm9
.Lone_1_2_qall_tmp3707:
	vpshufb	%ymm10, %ymm7, %ymm12
.Lone_1_2_qall_tmp3708:
	vpmaddubsw	%ymm6, %ymm8, %ymm8
	vpmaddubsw	%ymm6, %ymm0, %ymm0
	vpsrlw	$8, %ymm8, %ymm8
	vpand	%ymm5, %ymm0, %ymm0
	vpor	%ymm0, %ymm8, %ymm0
	vpshufb	%ymm0, %ymm7, %ymm8
.Lone_1_2_qall_tmp3709:
	testb	$1, %r11b
	je	.Lone_1_2_qall_BB41_9
.Lone_1_2_qall_tmp3710:
	vmovdqa	.Lone_1_2_qall_CPI41_6(%rip), %ymm11
.Lone_1_2_qall_tmp3711:
.Lone_1_2_qall_BB41_9:
	vpsrlw	$8, %ymm13, %ymm10
	vpand	.Lone_1_2_qall_CPI41_8(%rip), %ymm14, %ymm13
.Lone_1_2_qall_tmp3712:
	vpor	%ymm10, %ymm13, %ymm10
.Lone_1_2_qall_tmp3713:
	vpshufb	%ymm10, %ymm11, %ymm14
.Lone_1_2_qall_tmp3714:
	vpunpcklwd	%ymm4, %ymm1, %ymm0
.Lone_1_2_qall_tmp3715:
	vpunpckhwd	%ymm4, %ymm1, %ymm1
.Lone_1_2_qall_tmp3716:
	vpunpcklwd	%ymm12, %ymm9, %ymm10
.Lone_1_2_qall_tmp3717:
	vpunpckhwd	%ymm12, %ymm9, %ymm4
.Lone_1_2_qall_tmp3718:
	vpunpcklwd	%ymm14, %ymm8, %ymm13
.Lone_1_2_qall_tmp3719:
	vpbroadcastd	(%r9), %ymm9
.Lone_1_2_qall_tmp3720:
	vpunpckhwd	%ymm14, %ymm8, %ymm14
.Lone_1_2_qall_tmp3721:
	vmovdqa	256(%rsp), %ymm6
	vpmaddubsw	%ymm9, %ymm6, %ymm8
.Lone_1_2_qall_tmp3722:
	vpmaddubsw	%ymm9, %ymm15, %ymm9
.Lone_1_2_qall_tmp3723:
.Lone_1_2_qall_tmp3724:
	vpbroadcastd	4(%r9), %ymm11
	vmovdqa	320(%rsp), %ymm6
	vpmaddubsw	%ymm11, %ymm6, %ymm12
.Lone_1_2_qall_tmp3725:
	vpaddw	%ymm8, %ymm12, %ymm8
	vmovdqa	192(%rsp), %ymm6
	vpmaddubsw	%ymm11, %ymm6, %ymm7
.Lone_1_2_qall_tmp3726:
.Lone_1_2_qall_tmp3727:
	vpaddw	%ymm7, %ymm9, %ymm7
.Lone_1_2_qall_tmp3728:
.Lone_1_2_qall_tmp3729:
	vpbroadcastd	8(%r9), %ymm9
	vmovdqa	352(%rsp), %ymm6
	vpmaddubsw	%ymm9, %ymm6, %ymm11
.Lone_1_2_qall_tmp3730:
	vpaddw	%ymm8, %ymm11, %ymm8
	vmovdqa	224(%rsp), %ymm6
	vpmaddubsw	%ymm9, %ymm6, %ymm6
.Lone_1_2_qall_tmp3731:
.Lone_1_2_qall_tmp3732:
	vpaddw	%ymm7, %ymm6, %ymm6
.Lone_1_2_qall_tmp3733:
.Lone_1_2_qall_tmp3734:
	vpbroadcastd	12(%r9), %ymm7
	vmovdqa	384(%rsp), %ymm9
.Lone_1_2_qall_tmp3735:
	vpmaddubsw	%ymm7, %ymm9, %ymm9
.Lone_1_2_qall_tmp3736:
	vpaddw	%ymm8, %ymm9, %ymm8
	vpmaddubsw	%ymm7, %ymm3, %ymm3
.Lone_1_2_qall_tmp3737:
.Lone_1_2_qall_tmp3738:
	vpaddw	%ymm6, %ymm3, %ymm3
.Lone_1_2_qall_tmp3739:
.Lone_1_2_qall_tmp3740:
	vpbroadcastd	16(%r9), %ymm6
	vmovdqa	416(%rsp), %ymm7
.Lone_1_2_qall_tmp3741:
	vpmaddubsw	%ymm6, %ymm7, %ymm7
.Lone_1_2_qall_tmp3742:
	vpaddw	%ymm7, %ymm8, %ymm7
	vmovdqa	288(%rsp), %ymm8
	vpmaddubsw	%ymm6, %ymm8, %ymm6
.Lone_1_2_qall_tmp3743:
.Lone_1_2_qall_tmp3744:
	vpaddw	%ymm3, %ymm6, %ymm3
.Lone_1_2_qall_tmp3745:
.Lone_1_2_qall_tmp3746:
	vpbroadcastd	20(%r9), %ymm6
.Lone_1_2_qall_tmp3747:
	vpmaddubsw	%ymm6, %ymm0, %ymm0
.Lone_1_2_qall_tmp3748:
	vpaddw	%ymm7, %ymm0, %ymm0
	vpmaddubsw	%ymm6, %ymm1, %ymm1
.Lone_1_2_qall_tmp3749:
.Lone_1_2_qall_tmp3750:
	vpaddw	%ymm3, %ymm1, %ymm1
.Lone_1_2_qall_tmp3751:
.Lone_1_2_qall_tmp3752:
	vpbroadcastd	24(%r9), %ymm3
	vpmaddubsw	%ymm3, %ymm10, %ymm6
.Lone_1_2_qall_tmp3753:
	vpaddw	%ymm0, %ymm6, %ymm0
	vpmaddubsw	%ymm3, %ymm4, %ymm3
.Lone_1_2_qall_tmp3754:
.Lone_1_2_qall_tmp3755:
	vpaddw	%ymm1, %ymm3, %ymm1
.Lone_1_2_qall_tmp3756:
.Lone_1_2_qall_tmp3757:
	vpbroadcastd	28(%r9), %ymm3
.Lone_1_2_qall_tmp3758:
	vpmaddubsw	%ymm3, %ymm13, %ymm4
.Lone_1_2_qall_tmp3759:
	vpaddw	%ymm0, %ymm4, %ymm0
	vpmaddubsw	%ymm3, %ymm14, %ymm3
.Lone_1_2_qall_tmp3760:
	vpbroadcastd	32(%r9), %ymm4
.Lone_1_2_qall_tmp3761:
.Lone_1_2_qall_tmp3762:
	vpaddw	%ymm1, %ymm3, %ymm1
.Lone_1_2_qall_tmp3763:
.Lone_1_2_qall_tmp3764:
.Lone_1_2_qall_tmp3765:
	vpbroadcastw	.Lone_1_2_qall_CPI41_11(%rip), %ymm3
.Lone_1_2_qall_tmp3766:
	vpmaddwd	%ymm3, %ymm0, %ymm0
	vpmaddwd	%ymm3, %ymm1, %ymm1
.Lone_1_2_qall_tmp3767:
	vpaddd	%ymm4, %ymm0, %ymm0
.Lone_1_2_qall_tmp3768:
	vpaddd	%ymm4, %ymm1, %ymm1
.Lone_1_2_qall_tmp3769:
.Lone_1_2_qall_tmp3770:
	vbroadcastss	60(%r9), %ymm3
.Lone_1_2_qall_tmp3771:
	vbroadcastss	.Lone_1_2_qall_CPI41_10(%rip), %ymm4
.Lone_1_2_qall_tmp3772:
	vaddps	%ymm4, %ymm0, %ymm0
.Lone_1_2_qall_tmp3773:
	vfmadd213ps	448(%rsp), %ymm3, %ymm0
.Lone_1_2_qall_tmp3774:
.Lone_1_2_qall_tmp3775:
	vaddps	%ymm4, %ymm1, %ymm1
.Lone_1_2_qall_tmp3776:
	vfmadd213ps	480(%rsp), %ymm3, %ymm1
.Lone_1_2_qall_tmp3777:
	testb	$1, %r11b
.Lone_1_2_qall_tmp3778:
	je	.Lone_1_2_qall_BB41_11
.Lone_1_2_qall_tmp3779:
	movl	%r11d, %ebx
	shrl	%ebx
	shlq	$6, %rbx
.Lone_1_2_qall_tmp3780:
	vmovaps	32(%rsp), %ymm3
.Lone_1_2_qall_tmp3781:
	vfmadd231ps	512(%rsp,%rbx), %ymm0, %ymm3
.Lone_1_2_qall_tmp3782:
	vmovaps	%ymm3, 32(%rsp)
.Lone_1_2_qall_tmp3783:
	vmovaps	(%rsp), %ymm0
.Lone_1_2_qall_tmp3784:
	vfmadd231ps	544(%rsp,%rbx), %ymm1, %ymm0
.Lone_1_2_qall_tmp3785:
	vmovaps	%ymm0, (%rsp)
.Lone_1_2_qall_tmp3786:
	vxorps	%xmm0, %xmm0, %xmm0
.Lone_1_2_qall_tmp3787:
	vxorps	%xmm1, %xmm1, %xmm1
	jmp	.Lone_1_2_qall_BB41_11
.Lone_1_2_qall_tmp3788:
.Lone_1_2_qall_BB41_1:
	vpxor	%xmm0, %xmm0, %xmm0
.Lone_1_2_qall_tmp3789:
	vmovdqa	%ymm0, 32(%rsp)
	vmovdqa	%ymm0, (%rsp)
.Lone_1_2_qall_tmp3790:
.Lone_1_2_qall_BB41_2:
	vmovaps	32(%rsp), %ymm1
	vmovaps	(%rsp), %ymm2
.Lone_1_2_qall_tmp3791:
	vinsertf128	$1, %xmm2, %ymm1, %ymm0
	vmovups	%ymm0, (%rcx)
	vperm2f128	$49, %ymm2, %ymm1, %ymm0
	vmovups	%ymm0, 32(%rcx)
.Lone_1_2_qall_tmp3792:
	leaq	-8(%rbp), %rsp
.Lone_1_2_qall_tmp3793:
	popq	%rbx
	popq	%rbp
	vzeroupper
	retq
.Lone_1_2_qall_tmp3794:
.Lone_1_2_qall_func_end41:
	.p2align 5
.Lone_1_2_qall_CPI41_0:
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.p2align 5
.Lone_1_2_qall_CPI41_1:
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.p2align 5
.Lone_1_2_qall_CPI41_10:
	.long	0xcb400000
	.p2align 5
.Lone_1_2_qall_CPI41_11:
	.short	1
	.p2align 5
.Lone_1_2_qall_CPI41_2:
	.byte	9
	.byte	0
	.p2align 5
.Lone_1_2_qall_CPI41_3:
	.byte	0
	.byte	9
	.p2align 5
.Lone_1_2_qall_CPI41_4:
	.byte	0
	.byte	255
	.p2align 5
.Lone_1_2_qall_CPI41_5:
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_1_2_qall_CPI41_6:
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_1_2_qall_CPI41_7:
	.byte	3
	.byte	0
	.p2align 5
.Lone_1_2_qall_CPI41_8:
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.p2align 6
	.globl one_1_2_qn1
one_1_2_qn1:
.Lone_1_2_qn1_func_begin41:
	pushq	%rbp
	movq	%rsp, %rbp
.Lone_1_2_qn1_tmp3619:
	pushq	%rbx
	andq	$-32, %rsp
	subq	$672, %rsp
.Lone_1_2_qn1_tmp3620:
	testq	%rsi, %rsi
.Lone_1_2_qn1_tmp3621:
	jle	.Lone_1_2_qn1_BB41_1
.Lone_1_2_qn1_tmp3622:
	leaq	160(%rdi), %rax
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, 32(%rsp)
	xorl	%r8d, %r8d
	vpbroadcastw	.Lone_1_2_qn1_CPI41_2(%rip), %ymm2
	vpbroadcastw	.Lone_1_2_qn1_CPI41_3(%rip), %ymm0
	vmovdqa	%ymm0, 160(%rsp)
	vpbroadcastw	.Lone_1_2_qn1_CPI41_4(%rip), %ymm5
	vpbroadcastw	.Lone_1_2_qn1_CPI41_7(%rip), %ymm0
	vmovdqa	%ymm0, 128(%rsp)
	vpxor	%xmm0, %xmm0, %xmm0
	vmovdqa	%ymm0, (%rsp)
	jmp	.Lone_1_2_qn1_BB41_4
.Lone_1_2_qn1_tmp3623:
.Lone_1_2_qn1_tmp3624:
	.p2align	4
.Lone_1_2_qn1_BB41_12:
	addq	$1, %r8
.Lone_1_2_qn1_tmp3625:
	addq	$480, %rax
	addq	$256, %rdx
.Lone_1_2_qn1_tmp3626:
	cmpq	%rsi, %r8
.Lone_1_2_qn1_tmp3627:
	je	.Lone_1_2_qn1_BB41_2
.Lone_1_2_qn1_tmp3628:
.Lone_1_2_qn1_BB41_4:
	imulq	$480, %r8, %r9
.Lone_1_2_qn1_tmp3629:
	vmovsd	16(%rdi,%r9), %xmm0
	vmovsd	(%rdi,%r9), %xmm1
	vmovlhps	%xmm0, %xmm1, %xmm0
	vcvtph2ps	%xmm0, %ymm0
	vmovaps	%ymm0, 512(%rsp)
.Lone_1_2_qn1_tmp3630:
	vmovsd	24(%rdi,%r9), %xmm0
	vmovsd	8(%rdi,%r9), %xmm1
	vmovlhps	%xmm0, %xmm1, %xmm0
	vcvtph2ps	%xmm0, %ymm0
	vmovaps	%ymm0, 544(%rsp)
.Lone_1_2_qn1_tmp3631:
	vmovsd	48(%rdi,%r9), %xmm0
	vmovsd	32(%rdi,%r9), %xmm1
	vmovlhps	%xmm0, %xmm1, %xmm0
	vcvtph2ps	%xmm0, %ymm0
	vmovaps	%ymm0, 576(%rsp)
.Lone_1_2_qn1_tmp3632:
	vmovsd	56(%rdi,%r9), %xmm0
	vmovsd	40(%rdi,%r9), %xmm1
	vmovlhps	%xmm0, %xmm1, %xmm0
	vcvtph2ps	%xmm0, %ymm0
	vmovaps	%ymm0, 608(%rsp)
.Lone_1_2_qn1_tmp3633:
	vmovdqu	64(%rdi,%r9), %ymm0
	vpmaddubsw	.Lone_1_2_qn1_CPI41_0(%rip), %ymm0, %ymm1
	vmovdqa	%ymm1, 96(%rsp)
	vpmaddubsw	.Lone_1_2_qn1_CPI41_1(%rip), %ymm0, %ymm0
.Lone_1_2_qn1_tmp3634:
	vmovdqa	%ymm0, 64(%rsp)
	movq	%rdx, %r9
	movq	%rax, %r10
	vpxor	%xmm0, %xmm0, %xmm0
	vxorps	%xmm3, %xmm3, %xmm3
	xorl	%r11d, %r11d
	jmp	.Lone_1_2_qn1_BB41_5
.Lone_1_2_qn1_tmp3635:
	.p2align	4
.Lone_1_2_qn1_BB41_11:
	addq	$1, %r11
.Lone_1_2_qn1_tmp3636:
	addq	$96, %r10
	addq	$64, %r9
	cmpq	$4, %r11
.Lone_1_2_qn1_tmp3637:
	je	.Lone_1_2_qn1_BB41_12
.Lone_1_2_qn1_tmp3638:
.Lone_1_2_qn1_BB41_5:
	vmovdqa	%ymm0, 448(%rsp)
.Lone_1_2_qn1_tmp3639:
	vmovaps	%ymm3, 480(%rsp)
.Lone_1_2_qn1_tmp3640:
	vmovdqa	96(%rsp), %ymm1
	vmovdqa	64(%rsp), %ymm0
.Lone_1_2_qn1_tmp3641:
	cmpq	$2, %r11
.Lone_1_2_qn1_tmp3642:
	jb	.Lone_1_2_qn1_BB41_7
.Lone_1_2_qn1_tmp3643:
	vmovdqa	96(%rsp), %ymm0
.Lone_1_2_qn1_tmp3644:
	vpmaddubsw	%ymm2, %ymm0, %ymm1
.Lone_1_2_qn1_tmp3645:
	vmovdqa	64(%rsp), %ymm0
	vpmaddubsw	%ymm2, %ymm0, %ymm0
.Lone_1_2_qn1_tmp3646:
.Lone_1_2_qn1_BB41_7:
	vmovdqa	%ymm0, 352(%rsp)
	vmovdqa	%ymm1, 416(%rsp)
	vmovdqu	-64(%r10), %xmm0
	vmovdqu	-48(%r10), %xmm3
	vinserti128	$1, -32(%r10), %ymm0, %ymm0
	vpmaddubsw	%ymm2, %ymm0, %ymm4
	vmovdqa	160(%rsp), %ymm1
	vpmaddubsw	%ymm1, %ymm0, %ymm0
	vpsrlw	$8, %ymm4, %ymm6
	vpand	%ymm5, %ymm0, %ymm7
	vpor	%ymm6, %ymm7, %ymm6
	vmovdqa	.Lone_1_2_qn1_CPI41_5(%rip), %ymm13
	vpshufb	%ymm6, %ymm13, %ymm7
.Lone_1_2_qn1_tmp3647:
	vmovdqa	%ymm7, 224(%rsp)
	vmovdqa	.Lone_1_2_qn1_CPI41_6(%rip), %ymm14
	vpshufb	%ymm6, %ymm14, %ymm6
.Lone_1_2_qn1_tmp3648:
	vmovdqa	%ymm6, 320(%rsp)
	vpmaddubsw	%ymm2, %ymm4, %ymm4
	vpmaddubsw	%ymm2, %ymm0, %ymm0
	vpsrlw	$8, %ymm4, %ymm6
.Lone_1_2_qn1_tmp3649:
	vpand	%ymm5, %ymm0, %ymm7
.Lone_1_2_qn1_tmp3650:
	vpor	%ymm6, %ymm7, %ymm6
	vpshufb	%ymm6, %ymm13, %ymm7
.Lone_1_2_qn1_tmp3651:
	vmovdqa	%ymm7, 256(%rsp)
	vpshufb	%ymm6, %ymm14, %ymm6
.Lone_1_2_qn1_tmp3652:
	vmovdqa	%ymm6, 384(%rsp)
	vmovdqa	128(%rsp), %ymm10
	vpmaddubsw	%ymm10, %ymm4, %ymm4
	vpmaddubsw	%ymm10, %ymm0, %ymm0
	vpsrlw	$8, %ymm4, %ymm4
	vpand	%ymm5, %ymm0, %ymm0
	vpor	%ymm4, %ymm0, %ymm0
	vinserti128	$1, -16(%r10), %ymm3, %ymm3
	vpshufb	%ymm0, %ymm14, %ymm0
.Lone_1_2_qn1_tmp3653:
	vmovdqa	%ymm0, 288(%rsp)
	vpmaddubsw	%ymm2, %ymm3, %ymm0
.Lone_1_2_qn1_tmp3654:
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm0, %ymm4
	vpand	%ymm5, %ymm3, %ymm6
.Lone_1_2_qn1_tmp3655:
	vpor	%ymm4, %ymm6, %ymm4
	vpshufb	%ymm4, %ymm13, %ymm6
.Lone_1_2_qn1_tmp3656:
	vpshufb	%ymm4, %ymm14, %ymm4
.Lone_1_2_qn1_tmp3657:
	vmovdqa	%ymm4, 192(%rsp)
	vpmaddubsw	%ymm2, %ymm0, %ymm4
.Lone_1_2_qn1_tmp3658:
	vpmaddubsw	%ymm2, %ymm3, %ymm3
	vpsrlw	$8, %ymm4, %ymm0
	vpand	%ymm5, %ymm3, %ymm7
.Lone_1_2_qn1_tmp3659:
	vpor	%ymm0, %ymm7, %ymm0
	vpshufb	%ymm0, %ymm13, %ymm7
.Lone_1_2_qn1_tmp3660:
	vpshufb	%ymm0, %ymm14, %ymm0
.Lone_1_2_qn1_tmp3661:
	vpmaddubsw	%ymm10, %ymm4, %ymm4
	vpmaddubsw	%ymm10, %ymm3, %ymm3
	vpsrlw	$8, %ymm4, %ymm4
	vpand	%ymm5, %ymm3, %ymm3
	vpor	%ymm4, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm14, %ymm3
.Lone_1_2_qn1_tmp3662:
	vmovdqu	(%r10), %ymm4
	vpmaddubsw	%ymm2, %ymm4, %ymm9
	vpmaddubsw	%ymm1, %ymm4, %ymm4
	vpsrlw	$8, %ymm9, %ymm8
	vpand	%ymm5, %ymm4, %ymm11
	vpor	%ymm8, %ymm11, %ymm11
	vpshufb	%ymm11, %ymm13, %ymm8
.Lone_1_2_qn1_tmp3663:
	vpshufb	%ymm11, %ymm14, %ymm11
.Lone_1_2_qn1_tmp3664:
	vpmaddubsw	%ymm2, %ymm9, %ymm12
	vpmaddubsw	%ymm2, %ymm4, %ymm15
	vpsrlw	$8, %ymm12, %ymm4
	vpand	%ymm5, %ymm15, %ymm9
	vpor	%ymm4, %ymm9, %ymm9
	vpshufb	%ymm9, %ymm13, %ymm4
.Lone_1_2_qn1_tmp3665:
	vpshufb	%ymm9, %ymm14, %ymm9
.Lone_1_2_qn1_tmp3666:
	vpmaddubsw	%ymm10, %ymm12, %ymm12
	vpmaddubsw	%ymm10, %ymm15, %ymm15
	vpsrlw	$8, %ymm12, %ymm12
	vpand	%ymm5, %ymm15, %ymm15
	vpor	%ymm12, %ymm15, %ymm12
	vpshufb	%ymm12, %ymm14, %ymm15
.Lone_1_2_qn1_tmp3667:
	vmovdqa	%ymm13, %ymm12
	testb	$1, %r11b
	je	.Lone_1_2_qn1_BB41_9
.Lone_1_2_qn1_tmp3668:
	vmovdqa	.Lone_1_2_qn1_CPI41_6(%rip), %ymm12
.Lone_1_2_qn1_tmp3669:
.Lone_1_2_qn1_BB41_9:
	vmovdqa	416(%rsp), %ymm1
.Lone_1_2_qn1_tmp3670:
	vpsrlw	$8, %ymm1, %ymm13
	vmovdqa	352(%rsp), %ymm1
	vpand	.Lone_1_2_qn1_CPI41_8(%rip), %ymm1, %ymm14
	vpor	%ymm13, %ymm14, %ymm13
.Lone_1_2_qn1_tmp3671:
	vpshufb	%ymm13, %ymm12, %ymm14
.Lone_1_2_qn1_tmp3672:
	vpunpcklwd	%ymm11, %ymm8, %ymm1
.Lone_1_2_qn1_tmp3673:
	vpunpckhwd	%ymm11, %ymm8, %ymm12
.Lone_1_2_qn1_tmp3674:
	vpunpcklwd	%ymm9, %ymm4, %ymm11
.Lone_1_2_qn1_tmp3675:
	vpunpckhwd	%ymm9, %ymm4, %ymm8
.Lone_1_2_qn1_tmp3676:
	vpunpcklwd	%ymm14, %ymm15, %ymm13
.Lone_1_2_qn1_tmp3677:
	vpbroadcastd	(%r9), %ymm4
.Lone_1_2_qn1_tmp3678:
	vpunpckhwd	%ymm14, %ymm15, %ymm14
.Lone_1_2_qn1_tmp3679:
	vmovdqa	224(%rsp), %ymm9
.Lone_1_2_qn1_tmp3680:
	vpmaddubsw	%ymm4, %ymm9, %ymm9
.Lone_1_2_qn1_tmp3681:
	vpbroadcastd	4(%r9), %ymm15
.Lone_1_2_qn1_tmp3682:
	vpmaddubsw	%ymm4, %ymm6, %ymm4
.Lone_1_2_qn1_tmp3683:
	vmovdqa	320(%rsp), %ymm6
.Lone_1_2_qn1_tmp3684:
	vpmaddubsw	%ymm15, %ymm6, %ymm10
.Lone_1_2_qn1_tmp3685:
	vpaddw	%ymm9, %ymm10, %ymm9
.Lone_1_2_qn1_tmp3686:
	vmovdqa	192(%rsp), %ymm6
	vpmaddubsw	%ymm15, %ymm6, %ymm6
.Lone_1_2_qn1_tmp3687:
	vpaddw	%ymm4, %ymm6, %ymm4
.Lone_1_2_qn1_tmp3688:
	vpbroadcastd	8(%r9), %ymm6
.Lone_1_2_qn1_tmp3689:
	vmovdqa	256(%rsp), %ymm10
.Lone_1_2_qn1_tmp3690:
	vpmaddubsw	%ymm6, %ymm10, %ymm10
	vpaddw	%ymm9, %ymm10, %ymm9
	vpmaddubsw	%ymm6, %ymm7, %ymm6
.Lone_1_2_qn1_tmp3691:
	vpbroadcastd	12(%r9), %ymm7
.Lone_1_2_qn1_tmp3692:
	vpaddw	%ymm4, %ymm6, %ymm4
.Lone_1_2_qn1_tmp3693:
	vmovdqa	384(%rsp), %ymm6
.Lone_1_2_qn1_tmp3694:
	vpmaddubsw	%ymm7, %ymm6, %ymm6
	vpaddw	%ymm6, %ymm9, %ymm6
	vpmaddubsw	%ymm7, %ymm0, %ymm0
.Lone_1_2_qn1_tmp3695:
	vpaddw	%ymm4, %ymm0, %ymm0
.Lone_1_2_qn1_tmp3696:
	vpbroadcastd	16(%r9), %ymm4
	vmovdqa	288(%rsp), %ymm7
.Lone_1_2_qn1_tmp3697:
	vpmaddubsw	%ymm4, %ymm7, %ymm7
	vpmaddubsw	%ymm4, %ymm3, %ymm3
.Lone_1_2_qn1_tmp3698:
	vpbroadcastd	20(%r9), %ymm4
.Lone_1_2_qn1_tmp3699:
	vpmaddubsw	%ymm4, %ymm1, %ymm1
.Lone_1_2_qn1_tmp3700:
	vpaddw	%ymm6, %ymm1, %ymm1
	vpmaddubsw	%ymm4, %ymm12, %ymm4
.Lone_1_2_qn1_tmp3701:
	vpbroadcastd	24(%r9), %ymm6
	vpaddw	%ymm0, %ymm4, %ymm0
.Lone_1_2_qn1_tmp3702:
	vpmaddubsw	%ymm6, %ymm11, %ymm4
.Lone_1_2_qn1_tmp3703:
	vpaddw	%ymm1, %ymm4, %ymm1
	vpmaddubsw	%ymm6, %ymm8, %ymm4
.Lone_1_2_qn1_tmp3704:
	vpaddw	%ymm0, %ymm4, %ymm0
.Lone_1_2_qn1_tmp3705:
	vpbroadcastd	28(%r9), %ymm4
.Lone_1_2_qn1_tmp3706:
	vpmaddubsw	%ymm4, %ymm13, %ymm6
.Lone_1_2_qn1_tmp3707:
	vpaddw	%ymm1, %ymm6, %ymm1
	vpaddw	%ymm7, %ymm1, %ymm1
	vpmaddubsw	%ymm4, %ymm14, %ymm4
.Lone_1_2_qn1_tmp3708:
	vpaddw	%ymm0, %ymm4, %ymm0
	vpaddw	%ymm3, %ymm0, %ymm0
.Lone_1_2_qn1_tmp3709:
	vpbroadcastd	32(%r9), %ymm3
.Lone_1_2_qn1_tmp3710:
	vpbroadcastw	.Lone_1_2_qn1_CPI41_11(%rip), %ymm4
.Lone_1_2_qn1_tmp3711:
	vpmaddwd	%ymm4, %ymm1, %ymm1
	vpmaddwd	%ymm4, %ymm0, %ymm0
.Lone_1_2_qn1_tmp3712:
	vpaddd	%ymm3, %ymm1, %ymm1
.Lone_1_2_qn1_tmp3713:
	vpaddd	%ymm3, %ymm0, %ymm3
.Lone_1_2_qn1_tmp3714:
.Lone_1_2_qn1_tmp3715:
	vbroadcastss	60(%r9), %ymm4
.Lone_1_2_qn1_tmp3716:
	vbroadcastss	.Lone_1_2_qn1_CPI41_10(%rip), %ymm6
.Lone_1_2_qn1_tmp3717:
	vaddps	%ymm6, %ymm1, %ymm0
.Lone_1_2_qn1_tmp3718:
	vfmadd213ps	448(%rsp), %ymm4, %ymm0
.Lone_1_2_qn1_tmp3719:
.Lone_1_2_qn1_tmp3720:
	vaddps	%ymm6, %ymm3, %ymm3
.Lone_1_2_qn1_tmp3721:
	vfmadd213ps	480(%rsp), %ymm4, %ymm3
.Lone_1_2_qn1_tmp3722:
	testb	$1, %r11b
.Lone_1_2_qn1_tmp3723:
	je	.Lone_1_2_qn1_BB41_11
.Lone_1_2_qn1_tmp3724:
	movl	%r11d, %ebx
	shrl	%ebx
	shlq	$6, %rbx
.Lone_1_2_qn1_tmp3725:
	vmovaps	32(%rsp), %ymm1
.Lone_1_2_qn1_tmp3726:
	vfmadd231ps	512(%rsp,%rbx), %ymm0, %ymm1
.Lone_1_2_qn1_tmp3727:
	vmovaps	%ymm1, 32(%rsp)
.Lone_1_2_qn1_tmp3728:
	vmovaps	(%rsp), %ymm0
.Lone_1_2_qn1_tmp3729:
	vfmadd231ps	544(%rsp,%rbx), %ymm3, %ymm0
.Lone_1_2_qn1_tmp3730:
	vmovaps	%ymm0, (%rsp)
.Lone_1_2_qn1_tmp3731:
	vxorps	%xmm0, %xmm0, %xmm0
.Lone_1_2_qn1_tmp3732:
	vxorps	%xmm3, %xmm3, %xmm3
	jmp	.Lone_1_2_qn1_BB41_11
.Lone_1_2_qn1_tmp3733:
.Lone_1_2_qn1_BB41_1:
	vpxor	%xmm0, %xmm0, %xmm0
.Lone_1_2_qn1_tmp3734:
	vmovdqa	%ymm0, 32(%rsp)
	vmovdqa	%ymm0, (%rsp)
.Lone_1_2_qn1_tmp3735:
.Lone_1_2_qn1_BB41_2:
	vmovaps	32(%rsp), %ymm1
	vmovaps	(%rsp), %ymm2
.Lone_1_2_qn1_tmp3736:
	vinsertf128	$1, %xmm2, %ymm1, %ymm0
	vmovups	%ymm0, (%rcx)
	vperm2f128	$49, %ymm2, %ymm1, %ymm0
	vmovups	%ymm0, 32(%rcx)
.Lone_1_2_qn1_tmp3737:
	leaq	-8(%rbp), %rsp
.Lone_1_2_qn1_tmp3738:
	popq	%rbx
	popq	%rbp
	vzeroupper
	retq
.Lone_1_2_qn1_tmp3739:
.Lone_1_2_qn1_func_end41:
	.p2align 5
.Lone_1_2_qn1_CPI41_0:
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.p2align 5
.Lone_1_2_qn1_CPI41_1:
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.byte	0
	.byte	9
	.p2align 5
.Lone_1_2_qn1_CPI41_10:
	.long	0xcb400000
	.p2align 5
.Lone_1_2_qn1_CPI41_11:
	.short	1
	.p2align 5
.Lone_1_2_qn1_CPI41_2:
	.byte	9
	.byte	0
	.p2align 5
.Lone_1_2_qn1_CPI41_3:
	.byte	0
	.byte	9
	.p2align 5
.Lone_1_2_qn1_CPI41_4:
	.byte	0
	.byte	255
	.p2align 5
.Lone_1_2_qn1_CPI41_5:
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_1_2_qn1_CPI41_6:
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_1_2_qn1_CPI41_7:
	.byte	3
	.byte	0
	.p2align 5
.Lone_1_2_qn1_CPI41_8:
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.p2align 6
	.globl one_3_1_qall
one_3_1_qall:
.Lone_3_1_qall_func_begin50:
	testq	%rsi, %rsi
.Lone_3_1_qall_tmp4876:
	jle	.Lone_3_1_qall_BB50_1
.Lone_3_1_qall_tmp4877:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$1024, %rsp
	leaq	960(%rdi), %rax
	vxorps	%xmm3, %xmm3, %xmm3
	vpbroadcastw	.Lone_3_1_qall_CPI50_0(%rip), %ymm0
	vpbroadcastw	.Lone_3_1_qall_CPI50_1(%rip), %ymm1
	vmovdqa	%ymm1, 32(%rsp)
	xorl	%r8d, %r8d
	vpbroadcastw	.Lone_3_1_qall_CPI50_2(%rip), %ymm2
	vpbroadcastw	.Lone_3_1_qall_CPI50_5(%rip), %ymm5
	vxorps	%xmm6, %xmm6, %xmm6
	jmp	.Lone_3_1_qall_BB50_4
.Lone_3_1_qall_tmp4878:
.Lone_3_1_qall_tmp4879:
	.p2align	4
.Lone_3_1_qall_BB50_18:
	vmovaps	800(%rsp), %ymm1
.Lone_3_1_qall_tmp4880:
	vfmadd213ps	832(%rsp), %ymm7, %ymm1
.Lone_3_1_qall_tmp4881:
	vmovaps	768(%rsp), %ymm4
	vfmadd213ps	736(%rsp), %ymm3, %ymm4
.Lone_3_1_qall_tmp4882:
	addq	$1, %r8
.Lone_3_1_qall_tmp4883:
	addq	$1280, %rax
	addq	$256, %rdx
	vmovaps	%ymm1, %ymm3
	vmovaps	%ymm4, %ymm6
.Lone_3_1_qall_tmp4884:
	cmpq	%rsi, %r8
.Lone_3_1_qall_tmp4885:
	je	.Lone_3_1_qall_BB50_19
.Lone_3_1_qall_tmp4886:
.Lone_3_1_qall_BB50_4:
	vmovaps	%ymm6, 736(%rsp)
.Lone_3_1_qall_tmp4887:
	vmovaps	%ymm3, 832(%rsp)
.Lone_3_1_qall_tmp4888:
	leaq	(%r8,%r8,4), %r9
	shlq	$8, %r9
.Lone_3_1_qall_tmp4889:
	vmovsd	16(%rdi,%r9), %xmm1
	vmovsd	(%rdi,%r9), %xmm3
	vmovlhps	%xmm1, %xmm3, %xmm1
	vcvtph2ps	%xmm1, %ymm1
.Lone_3_1_qall_tmp4890:
	vmovaps	%ymm1, 800(%rsp)
.Lone_3_1_qall_tmp4891:
	vmovsd	24(%rdi,%r9), %xmm1
	vmovsd	8(%rdi,%r9), %xmm3
	vmovlhps	%xmm1, %xmm3, %xmm1
	vcvtph2ps	%xmm1, %ymm1
.Lone_3_1_qall_tmp4892:
	vmovaps	%ymm1, 768(%rsp)
.Lone_3_1_qall_tmp4893:
	vmovdqu	32(%rdi,%r9), %ymm1
	vmovdqu	448(%rdi,%r9), %ymm3
	vpmaddubsw	%ymm0, %ymm1, %ymm4
	vmovdqa	%ymm4, 704(%rsp)
	vmovdqa	32(%rsp), %ymm4
	vpmaddubsw	%ymm4, %ymm1, %ymm1
	vmovdqa	%ymm1, 672(%rsp)
	vpmaddubsw	%ymm0, %ymm3, %ymm1
	vmovdqa	%ymm1, 640(%rsp)
	vpmaddubsw	%ymm4, %ymm3, %ymm1
	vmovdqa	%ymm1, 608(%rsp)
	vmovdqu	864(%rdi,%r9), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm3
	vmovdqa	%ymm3, 576(%rsp)
	vpmaddubsw	%ymm4, %ymm1, %ymm1
.Lone_3_1_qall_tmp4894:
	vmovdqa	%ymm1, 544(%rsp)
	movq	%rdx, %r9
.Lone_3_1_qall_tmp4895:
	movq	%rax, %r10
	vxorps	%xmm7, %xmm7, %xmm7
	vpxor	%xmm3, %xmm3, %xmm3
	xorl	%r11d, %r11d
	jmp	.Lone_3_1_qall_BB50_5
.Lone_3_1_qall_tmp4896:
	.p2align	4
.Lone_3_1_qall_BB50_17:
	vmovdqa	448(%rsp), %ymm7
.Lone_3_1_qall_tmp4897:
	vpsrlw	$8, %ymm7, %ymm12
	vpand	.Lone_3_1_qall_CPI50_10(%rip), %ymm3, %ymm3
.Lone_3_1_qall_tmp4898:
	vpor	%ymm3, %ymm12, %ymm3
.Lone_3_1_qall_tmp4899:
	vpshufb	%ymm3, %ymm6, %ymm3
.Lone_3_1_qall_tmp4900:
	vpaddb	96(%rsp), %ymm3, %ymm3
.Lone_3_1_qall_tmp4901:
	vpunpcklwd	%ymm15, %ymm9, %ymm6
.Lone_3_1_qall_tmp4902:
	vpunpckhwd	%ymm15, %ymm9, %ymm9
.Lone_3_1_qall_tmp4903:
	vpunpcklwd	%ymm11, %ymm4, %ymm15
.Lone_3_1_qall_tmp4904:
	vpunpckhwd	%ymm11, %ymm4, %ymm12
.Lone_3_1_qall_tmp4905:
	vpunpcklwd	%ymm3, %ymm8, %ymm11
.Lone_3_1_qall_tmp4906:
	vpunpckhwd	%ymm3, %ymm8, %ymm3
.Lone_3_1_qall_tmp4907:
	vpbroadcastd	(%r9), %ymm4
.Lone_3_1_qall_tmp4908:
	vmovdqa	64(%rsp), %ymm7
	vpmaddubsw	%ymm4, %ymm7, %ymm7
	vpmaddubsw	%ymm4, %ymm10, %ymm4
.Lone_3_1_qall_tmp4909:
.Lone_3_1_qall_tmp4910:
	vpbroadcastd	4(%r9), %ymm8
.Lone_3_1_qall_tmp4911:
	vmovdqa	(%rsp), %ymm10
.Lone_3_1_qall_tmp4912:
	vpmaddubsw	%ymm8, %ymm10, %ymm10
.Lone_3_1_qall_tmp4913:
	vpaddw	%ymm7, %ymm10, %ymm7
	vpmaddubsw	%ymm8, %ymm14, %ymm8
.Lone_3_1_qall_tmp4914:
.Lone_3_1_qall_tmp4915:
	vpaddw	%ymm4, %ymm8, %ymm4
.Lone_3_1_qall_tmp4916:
.Lone_3_1_qall_tmp4917:
	vpbroadcastd	8(%r9), %ymm8
.Lone_3_1_qall_tmp4918:
	vmovdqa	416(%rsp), %ymm10
.Lone_3_1_qall_tmp4919:
	vpmaddubsw	%ymm8, %ymm10, %ymm10
.Lone_3_1_qall_tmp4920:
	vpaddw	%ymm7, %ymm10, %ymm7
	vpmaddubsw	%ymm8, %ymm13, %ymm8
.Lone_3_1_qall_tmp4921:
.Lone_3_1_qall_tmp4922:
	vpaddw	%ymm4, %ymm8, %ymm4
.Lone_3_1_qall_tmp4923:
.Lone_3_1_qall_tmp4924:
	vpbroadcastd	12(%r9), %ymm8
.Lone_3_1_qall_tmp4925:
	vmovdqa	480(%rsp), %ymm10
.Lone_3_1_qall_tmp4926:
	vpmaddubsw	%ymm8, %ymm10, %ymm10
.Lone_3_1_qall_tmp4927:
	vpaddw	%ymm7, %ymm10, %ymm7
	vpmaddubsw	%ymm8, %ymm1, %ymm1
.Lone_3_1_qall_tmp4928:
.Lone_3_1_qall_tmp4929:
	vpaddw	%ymm4, %ymm1, %ymm1
.Lone_3_1_qall_tmp4930:
	vpbroadcastd	32(%r9), %ymm8
.Lone_3_1_qall_tmp4931:
.Lone_3_1_qall_tmp4932:
.Lone_3_1_qall_tmp4933:
	vpbroadcastw	.Lone_3_1_qall_CPI50_13(%rip), %ymm13
.Lone_3_1_qall_tmp4934:
	vpmaddwd	%ymm7, %ymm13, %ymm4
	vpmaddwd	%ymm1, %ymm13, %ymm1
.Lone_3_1_qall_tmp4935:
	vpaddd	%ymm4, %ymm8, %ymm4
.Lone_3_1_qall_tmp4936:
	vpaddd	%ymm1, %ymm8, %ymm1
.Lone_3_1_qall_tmp4937:
.Lone_3_1_qall_tmp4938:
.Lone_3_1_qall_tmp4939:
	vpbroadcastd	16(%r9), %ymm7
	vmovdqa	512(%rsp), %ymm8
	vpmaddubsw	%ymm7, %ymm8, %ymm8
	vmovdqa	384(%rsp), %ymm10
.Lone_3_1_qall_tmp4940:
	vpmaddubsw	%ymm7, %ymm10, %ymm7
.Lone_3_1_qall_tmp4941:
	vpbroadcastd	20(%r9), %ymm10
.Lone_3_1_qall_tmp4942:
.Lone_3_1_qall_tmp4943:
	vpmaddubsw	%ymm10, %ymm6, %ymm6
.Lone_3_1_qall_tmp4944:
	vpaddw	%ymm6, %ymm8, %ymm6
	vpmaddubsw	%ymm10, %ymm9, %ymm8
.Lone_3_1_qall_tmp4945:
.Lone_3_1_qall_tmp4946:
	vpaddw	%ymm7, %ymm8, %ymm7
.Lone_3_1_qall_tmp4947:
	vpbroadcastd	24(%r9), %ymm8
.Lone_3_1_qall_tmp4948:
.Lone_3_1_qall_tmp4949:
	vpmaddubsw	%ymm8, %ymm15, %ymm9
.Lone_3_1_qall_tmp4950:
	vpaddw	%ymm6, %ymm9, %ymm6
	vpmaddubsw	%ymm8, %ymm12, %ymm8
.Lone_3_1_qall_tmp4951:
.Lone_3_1_qall_tmp4952:
	vpaddw	%ymm7, %ymm8, %ymm7
.Lone_3_1_qall_tmp4953:
	vpbroadcastd	28(%r9), %ymm8
.Lone_3_1_qall_tmp4954:
.Lone_3_1_qall_tmp4955:
	vpmaddubsw	%ymm8, %ymm11, %ymm9
.Lone_3_1_qall_tmp4956:
	vpaddw	%ymm6, %ymm9, %ymm6
	vpmaddubsw	%ymm8, %ymm3, %ymm3
.Lone_3_1_qall_tmp4957:
.Lone_3_1_qall_tmp4958:
	vpaddw	%ymm7, %ymm3, %ymm3
.Lone_3_1_qall_tmp4959:
.Lone_3_1_qall_tmp4960:
	vpmaddwd	%ymm6, %ymm13, %ymm6
.Lone_3_1_qall_tmp4961:
	vpaddd	%ymm4, %ymm6, %ymm4
.Lone_3_1_qall_tmp4962:
.Lone_3_1_qall_tmp4963:
	vpmaddwd	%ymm3, %ymm13, %ymm3
.Lone_3_1_qall_tmp4964:
	vpaddd	%ymm1, %ymm3, %ymm1
.Lone_3_1_qall_tmp4965:
.Lone_3_1_qall_tmp4966:
	vbroadcastss	60(%r9), %ymm3
.Lone_3_1_qall_tmp4967:
	vbroadcastss	.Lone_3_1_qall_CPI50_12(%rip), %ymm6
.Lone_3_1_qall_tmp4968:
	vaddps	%ymm6, %ymm4, %ymm4
.Lone_3_1_qall_tmp4969:
	vmovaps	928(%rsp), %ymm7
	vfmadd231ps	%ymm4, %ymm3, %ymm7
.Lone_3_1_qall_tmp4970:
.Lone_3_1_qall_tmp4971:
	vaddps	%ymm6, %ymm1, %ymm1
.Lone_3_1_qall_tmp4972:
	vmovaps	960(%rsp), %ymm4
	vfmadd231ps	%ymm1, %ymm3, %ymm4
.Lone_3_1_qall_tmp4973:
	vmovaps	%ymm4, %ymm3
.Lone_3_1_qall_tmp4974:
	addq	$1, %r11
.Lone_3_1_qall_tmp4975:
	addq	$96, %r10
	addq	$64, %r9
	cmpq	$4, %r11
	je	.Lone_3_1_qall_BB50_18
.Lone_3_1_qall_tmp4976:
.Lone_3_1_qall_BB50_5:
	vmovdqa	%ymm3, 960(%rsp)
.Lone_3_1_qall_tmp4977:
	vmovdqa	672(%rsp), %ymm1
	vmovdqa	704(%rsp), %ymm12
.Lone_3_1_qall_tmp4978:
	cmpq	$2, %r11
.Lone_3_1_qall_tmp4979:
	jb	.Lone_3_1_qall_BB50_7
.Lone_3_1_qall_tmp4980:
	vmovdqa	704(%rsp), %ymm1
.Lone_3_1_qall_tmp4981:
	vpmaddubsw	%ymm0, %ymm1, %ymm12
.Lone_3_1_qall_tmp4982:
	vmovdqa	672(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm1
.Lone_3_1_qall_tmp4983:
.Lone_3_1_qall_BB50_7:
	vmovdqa	%ymm1, 448(%rsp)
.Lone_3_1_qall_tmp4984:
	vmovdqa	.Lone_3_1_qall_CPI50_3(%rip), %ymm3
	testb	$1, %r11b
	je	.Lone_3_1_qall_BB50_9
.Lone_3_1_qall_tmp4985:
	vmovdqa	.Lone_3_1_qall_CPI50_4(%rip), %ymm3
.Lone_3_1_qall_tmp4986:
.Lone_3_1_qall_BB50_9:
	vmovaps	%ymm7, 928(%rsp)
.Lone_3_1_qall_tmp4987:
	vmovdqa	640(%rsp), %ymm4
	vmovdqa	608(%rsp), %ymm1
.Lone_3_1_qall_tmp4988:
	cmpq	$2, %r11
.Lone_3_1_qall_tmp4989:
	jb	.Lone_3_1_qall_BB50_11
.Lone_3_1_qall_tmp4990:
	vmovdqa	640(%rsp), %ymm1
.Lone_3_1_qall_tmp4991:
	vpmaddubsw	%ymm0, %ymm1, %ymm4
.Lone_3_1_qall_tmp4992:
	vmovdqa	608(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm1
.Lone_3_1_qall_tmp4993:
.Lone_3_1_qall_BB50_11:
	vmovdqa	%ymm1, 480(%rsp)
	vmovdqa	%ymm4, 512(%rsp)
	vmovdqu	-896(%r10), %xmm1
	vmovdqu	-880(%r10), %xmm4
	vinserti128	$1, -864(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm6
	vmovdqa	32(%rsp), %ymm11
	vpmaddubsw	%ymm11, %ymm1, %ymm1
	vpsrlw	$8, %ymm6, %ymm7
	vpand	%ymm2, %ymm1, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vmovdqa	.Lone_3_1_qall_CPI50_3(%rip), %ymm9
	vpshufb	%ymm7, %ymm9, %ymm13
	vmovdqa	.Lone_3_1_qall_CPI50_4(%rip), %ymm10
	vpshufb	%ymm7, %ymm10, %ymm7
	vmovdqa	%ymm7, (%rsp)
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm6, %ymm7
	vpand	%ymm2, %ymm1, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm9, %ymm8
	vpshufb	%ymm7, %ymm10, %ymm7
	vmovdqa	%ymm7, 352(%rsp)
	vpmaddubsw	%ymm5, %ymm6, %ymm6
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm6, %ymm1, %ymm1
	vinserti128	$1, -848(%r10), %ymm4, %ymm4
	vpshufb	%ymm1, %ymm10, %ymm7
	vpmaddubsw	%ymm0, %ymm4, %ymm6
	vpmaddubsw	%ymm11, %ymm4, %ymm14
	vpsrlw	$8, %ymm6, %ymm1
	vpand	%ymm2, %ymm14, %ymm4
	vpor	%ymm1, %ymm4, %ymm1
	vpshufb	%ymm1, %ymm9, %ymm4
	vpshufb	%ymm1, %ymm10, %ymm1
	vmovdqa	%ymm1, 320(%rsp)
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm14, %ymm14
	vpsrlw	$8, %ymm6, %ymm15
	vpand	%ymm2, %ymm14, %ymm1
	vpor	%ymm1, %ymm15, %ymm1
	vpshufb	%ymm1, %ymm9, %ymm15
	vmovdqa	%ymm15, 64(%rsp)
	vpshufb	%ymm1, %ymm10, %ymm1
	vmovdqa	%ymm1, 288(%rsp)
	vpmaddubsw	%ymm5, %ymm6, %ymm1
	vpmaddubsw	%ymm5, %ymm14, %ymm6
	vpsrlw	$8, %ymm1, %ymm1
	vpand	%ymm2, %ymm6, %ymm6
	vpor	%ymm1, %ymm6, %ymm1
	vpshufb	%ymm1, %ymm10, %ymm1
	vmovdqa	%ymm1, 256(%rsp)
	vmovdqu	-832(%r10), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm6
	vpmaddubsw	%ymm11, %ymm1, %ymm1
	vpsrlw	$8, %ymm6, %ymm14
	vpand	%ymm2, %ymm1, %ymm15
	vpor	%ymm14, %ymm15, %ymm14
	vpshufb	%ymm14, %ymm9, %ymm11
	vmovdqa	%ymm11, 96(%rsp)
	vpshufb	%ymm14, %ymm10, %ymm11
	vmovdqa	%ymm11, 224(%rsp)
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm6, %ymm14
	vpand	%ymm2, %ymm1, %ymm15
	vpor	%ymm14, %ymm15, %ymm14
	vpshufb	%ymm14, %ymm9, %ymm9
	vmovdqa	%ymm9, 192(%rsp)
	vpshufb	%ymm14, %ymm10, %ymm9
	vmovdqa	%ymm9, 160(%rsp)
	vpmaddubsw	%ymm5, %ymm6, %ymm6
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm6, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm10, %ymm1
.Lone_3_1_qall_tmp4994:
	vmovdqa	%ymm1, 128(%rsp)
	vmovdqa	.Lone_3_1_qall_CPI50_6(%rip), %ymm6
	testb	$1, %r11b
.Lone_3_1_qall_tmp4995:
	je	.Lone_3_1_qall_BB50_13
.Lone_3_1_qall_tmp4996:
	vmovdqa	.Lone_3_1_qall_CPI50_7(%rip), %ymm6
.Lone_3_1_qall_tmp4997:
.Lone_3_1_qall_BB50_13:
	vpsrlw	$8, %ymm12, %ymm1
	vpand	448(%rsp), %ymm2, %ymm11
	vpor	%ymm1, %ymm11, %ymm1
	vpshufb	%ymm1, %ymm3, %ymm1
.Lone_3_1_qall_tmp4998:
	vmovdqa	%ymm1, 416(%rsp)
	vmovdqu	-480(%r10), %xmm1
.Lone_3_1_qall_tmp4999:
	vinserti128	$1, -448(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm3
	vmovdqa	32(%rsp), %ymm11
	vpmaddubsw	%ymm11, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm12
.Lone_3_1_qall_tmp5000:
	vpand	%ymm2, %ymm1, %ymm14
	vpor	%ymm12, %ymm14, %ymm12
	vmovdqa	.Lone_3_1_qall_CPI50_6(%rip), %ymm10
	vpshufb	%ymm12, %ymm10, %ymm14
	vpaddb	%ymm13, %ymm14, %ymm14
.Lone_3_1_qall_tmp5001:
	vmovdqa	.Lone_3_1_qall_CPI50_7(%rip), %ymm13
	vpshufb	%ymm12, %ymm13, %ymm12
	vpaddb	(%rsp), %ymm12, %ymm9
.Lone_3_1_qall_tmp5002:
	vmovdqa	%ymm9, (%rsp)
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm9
.Lone_3_1_qall_tmp5003:
	vpand	%ymm2, %ymm1, %ymm12
	vpor	%ymm9, %ymm12, %ymm9
	vpshufb	%ymm9, %ymm10, %ymm12
	vpaddb	%ymm8, %ymm12, %ymm8
.Lone_3_1_qall_tmp5004:
	vmovdqa	%ymm8, 384(%rsp)
	vpshufb	%ymm9, %ymm13, %ymm8
.Lone_3_1_qall_tmp5005:
	vpaddb	352(%rsp), %ymm8, %ymm8
.Lone_3_1_qall_tmp5006:
	vmovdqa	%ymm8, 352(%rsp)
	vpmaddubsw	%ymm5, %ymm3, %ymm3
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm3
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm3, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm13, %ymm1
	vpaddb	%ymm7, %ymm1, %ymm1
.Lone_3_1_qall_tmp5007:
	vmovdqa	%ymm1, 896(%rsp)
	vmovdqu	-464(%r10), %xmm1
.Lone_3_1_qall_tmp5008:
	vinserti128	$1, -432(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm3
	vpmaddubsw	%ymm11, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm7
	vpand	%ymm2, %ymm1, %ymm8
.Lone_3_1_qall_tmp5009:
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm10, %ymm8
	vpaddb	%ymm4, %ymm8, %ymm4
.Lone_3_1_qall_tmp5010:
	vmovdqa	%ymm4, 864(%rsp)
	vpshufb	%ymm7, %ymm13, %ymm4
.Lone_3_1_qall_tmp5011:
	vpaddb	320(%rsp), %ymm4, %ymm4
.Lone_3_1_qall_tmp5012:
	vmovdqa	%ymm4, 320(%rsp)
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm4
.Lone_3_1_qall_tmp5013:
	vpand	%ymm2, %ymm1, %ymm7
	vpor	%ymm4, %ymm7, %ymm4
	vpshufb	%ymm4, %ymm10, %ymm7
	vpaddb	64(%rsp), %ymm7, %ymm15
.Lone_3_1_qall_tmp5014:
	vpshufb	%ymm4, %ymm13, %ymm4
	vpaddb	288(%rsp), %ymm4, %ymm4
.Lone_3_1_qall_tmp5015:
	vmovdqa	%ymm4, 288(%rsp)
	vpmaddubsw	%ymm5, %ymm3, %ymm3
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm3
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm3, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm13, %ymm1
	vpaddb	256(%rsp), %ymm1, %ymm1
.Lone_3_1_qall_tmp5016:
	vmovdqa	%ymm1, 256(%rsp)
	vmovdqu	-416(%r10), %ymm1
.Lone_3_1_qall_tmp5017:
	vpmaddubsw	%ymm0, %ymm1, %ymm3
	vpmaddubsw	%ymm11, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm4
.Lone_3_1_qall_tmp5018:
	vpand	%ymm2, %ymm1, %ymm7
	vpor	%ymm4, %ymm7, %ymm4
	vpshufb	%ymm4, %ymm10, %ymm7
	vpaddb	96(%rsp), %ymm7, %ymm11
.Lone_3_1_qall_tmp5019:
	vpshufb	%ymm4, %ymm13, %ymm4
	vpaddb	224(%rsp), %ymm4, %ymm4
.Lone_3_1_qall_tmp5020:
	vmovdqa	%ymm4, 224(%rsp)
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm4
.Lone_3_1_qall_tmp5021:
	vpand	%ymm2, %ymm1, %ymm7
	vpor	%ymm4, %ymm7, %ymm4
	vpshufb	%ymm4, %ymm10, %ymm7
	vpaddb	192(%rsp), %ymm7, %ymm7
.Lone_3_1_qall_tmp5022:
	vmovdqa	%ymm7, 192(%rsp)
	vpshufb	%ymm4, %ymm13, %ymm4
	vpaddb	160(%rsp), %ymm4, %ymm4
.Lone_3_1_qall_tmp5023:
	vmovdqa	%ymm4, 160(%rsp)
	vpmaddubsw	%ymm5, %ymm3, %ymm3
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm3
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm3, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm13, %ymm1
	vpaddb	128(%rsp), %ymm1, %ymm1
.Lone_3_1_qall_tmp5024:
	vmovdqa	%ymm1, 128(%rsp)
	vmovdqa	576(%rsp), %ymm4
	vmovdqa	544(%rsp), %ymm3
.Lone_3_1_qall_tmp5025:
	cmpq	$2, %r11
.Lone_3_1_qall_tmp5026:
	jb	.Lone_3_1_qall_BB50_15
.Lone_3_1_qall_tmp5027:
	vmovdqa	576(%rsp), %ymm1
.Lone_3_1_qall_tmp5028:
	vpmaddubsw	%ymm0, %ymm1, %ymm4
.Lone_3_1_qall_tmp5029:
	vmovdqa	544(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm3
.Lone_3_1_qall_tmp5030:
.Lone_3_1_qall_BB50_15:
	vmovdqa	%ymm4, 448(%rsp)
.Lone_3_1_qall_tmp5031:
	vmovdqa	512(%rsp), %ymm1
	vpsrlw	$8, %ymm1, %ymm1
	vpand	480(%rsp), %ymm2, %ymm4
	vpor	%ymm1, %ymm4, %ymm1
	vpshufb	%ymm1, %ymm6, %ymm1
	vpaddb	416(%rsp), %ymm1, %ymm1
.Lone_3_1_qall_tmp5032:
	vmovdqa	%ymm1, 96(%rsp)
	vmovdqu	-64(%r10), %xmm1
.Lone_3_1_qall_tmp5033:
	vinserti128	$1, -32(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm4
	vmovdqa	32(%rsp), %ymm9
	vpmaddubsw	%ymm9, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm6
	vpand	%ymm2, %ymm1, %ymm7
	vpor	%ymm6, %ymm7, %ymm6
	vmovdqa	.Lone_3_1_qall_CPI50_8(%rip), %ymm12
	vpshufb	%ymm6, %ymm12, %ymm7
	vpaddb	%ymm7, %ymm14, %ymm7
.Lone_3_1_qall_tmp5034:
	vmovdqa	%ymm7, 64(%rsp)
	vmovdqa	.Lone_3_1_qall_CPI50_9(%rip), %ymm7
.Lone_3_1_qall_tmp5035:
	vpshufb	%ymm6, %ymm7, %ymm6
	vpaddb	(%rsp), %ymm6, %ymm6
.Lone_3_1_qall_tmp5036:
	vmovdqa	%ymm6, (%rsp)
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm6
.Lone_3_1_qall_tmp5037:
	vpand	%ymm2, %ymm1, %ymm8
	vpor	%ymm6, %ymm8, %ymm6
	vpshufb	%ymm6, %ymm12, %ymm8
	vpaddb	384(%rsp), %ymm8, %ymm8
.Lone_3_1_qall_tmp5038:
	vmovdqa	%ymm8, 416(%rsp)
.Lone_3_1_qall_tmp5039:
	vpshufb	%ymm6, %ymm7, %ymm6
	vpaddb	352(%rsp), %ymm6, %ymm6
.Lone_3_1_qall_tmp5040:
	vmovdqa	%ymm6, 480(%rsp)
.Lone_3_1_qall_tmp5041:
	vpmaddubsw	%ymm5, %ymm4, %ymm4
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm4
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm4, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm7, %ymm1
	vpaddb	896(%rsp), %ymm1, %ymm1
.Lone_3_1_qall_tmp5042:
	vmovdqa	%ymm1, 512(%rsp)
.Lone_3_1_qall_tmp5043:
	vmovdqu	-48(%r10), %xmm1
.Lone_3_1_qall_tmp5044:
	vinserti128	$1, -16(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm4
	vpmaddubsw	%ymm9, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm6
.Lone_3_1_qall_tmp5045:
	vpand	%ymm2, %ymm1, %ymm8
.Lone_3_1_qall_tmp5046:
	vpor	%ymm6, %ymm8, %ymm6
	vpshufb	%ymm6, %ymm12, %ymm8
	vpaddb	864(%rsp), %ymm8, %ymm10
.Lone_3_1_qall_tmp5047:
	vpshufb	%ymm6, %ymm7, %ymm6
	vpaddb	320(%rsp), %ymm6, %ymm14
.Lone_3_1_qall_tmp5048:
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm1, %ymm6
	vpsrlw	$8, %ymm4, %ymm1
	vpand	%ymm2, %ymm6, %ymm8
	vpor	%ymm1, %ymm8, %ymm1
	vpshufb	%ymm1, %ymm12, %ymm8
	vpaddb	%ymm15, %ymm8, %ymm13
.Lone_3_1_qall_tmp5049:
	vpshufb	%ymm1, %ymm7, %ymm1
	vpaddb	288(%rsp), %ymm1, %ymm1
.Lone_3_1_qall_tmp5050:
	vpmaddubsw	%ymm5, %ymm4, %ymm4
	vpmaddubsw	%ymm5, %ymm6, %ymm6
	vpsrlw	$8, %ymm4, %ymm4
	vpand	%ymm2, %ymm6, %ymm6
	vpor	%ymm4, %ymm6, %ymm4
	vpshufb	%ymm4, %ymm7, %ymm4
	vpaddb	256(%rsp), %ymm4, %ymm4
.Lone_3_1_qall_tmp5051:
	vmovdqa	%ymm4, 384(%rsp)
	vmovdqu	(%r10), %ymm4
.Lone_3_1_qall_tmp5052:
	vpmaddubsw	%ymm0, %ymm4, %ymm6
	vpmaddubsw	%ymm9, %ymm4, %ymm4
	vpsrlw	$8, %ymm6, %ymm8
	vpand	%ymm2, %ymm4, %ymm9
	vpor	%ymm8, %ymm9, %ymm8
	vpshufb	%ymm8, %ymm12, %ymm9
	vpaddb	%ymm9, %ymm11, %ymm9
.Lone_3_1_qall_tmp5053:
	vpshufb	%ymm8, %ymm7, %ymm8
	vpaddb	224(%rsp), %ymm8, %ymm15
.Lone_3_1_qall_tmp5054:
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm4, %ymm8
	vpsrlw	$8, %ymm6, %ymm4
	vpand	%ymm2, %ymm8, %ymm11
	vpor	%ymm4, %ymm11, %ymm11
	vpshufb	%ymm11, %ymm12, %ymm4
	vpaddb	192(%rsp), %ymm4, %ymm4
.Lone_3_1_qall_tmp5055:
	vpshufb	%ymm11, %ymm7, %ymm11
	vpaddb	160(%rsp), %ymm11, %ymm11
.Lone_3_1_qall_tmp5056:
	vpmaddubsw	%ymm5, %ymm6, %ymm6
	vpmaddubsw	%ymm5, %ymm8, %ymm8
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm8, %ymm8
	vpor	%ymm6, %ymm8, %ymm6
	vpshufb	%ymm6, %ymm7, %ymm6
	vpaddb	128(%rsp), %ymm6, %ymm8
.Lone_3_1_qall_tmp5057:
	vmovdqa	%ymm12, %ymm6
	testb	$1, %r11b
.Lone_3_1_qall_tmp5058:
	je	.Lone_3_1_qall_BB50_17
.Lone_3_1_qall_tmp5059:
	vmovdqa	.Lone_3_1_qall_CPI50_9(%rip), %ymm6
	jmp	.Lone_3_1_qall_BB50_17
.Lone_3_1_qall_tmp5060:
.Lone_3_1_qall_BB50_19:
	movq	%rbp, %rsp
	popq	%rbp
	jmp	.Lone_3_1_qall_BB50_2
.Lone_3_1_qall_tmp5061:
.Lone_3_1_qall_BB50_1:
	vpxor	%xmm1, %xmm1, %xmm1
.Lone_3_1_qall_tmp5062:
	vxorps	%xmm4, %xmm4, %xmm4
.Lone_3_1_qall_tmp5063:
.Lone_3_1_qall_BB50_2:
	vinserti128	$1, %xmm4, %ymm1, %ymm0
	vmovdqu	%ymm0, (%rcx)
	vperm2i128	$49, %ymm4, %ymm1, %ymm0
	vmovdqu	%ymm0, 32(%rcx)
.Lone_3_1_qall_tmp5064:
	vzeroupper
.Lone_3_1_qall_tmp5065:
	retq
.Lone_3_1_qall_tmp5066:
.Lone_3_1_qall_func_end50:
	.p2align 5
.Lone_3_1_qall_CPI50_0:
	.byte	9
	.byte	0
	.p2align 5
.Lone_3_1_qall_CPI50_1:
	.byte	0
	.byte	9
	.p2align 5
.Lone_3_1_qall_CPI50_10:
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.p2align 5
.Lone_3_1_qall_CPI50_12:
	.long	0xcb400000
	.p2align 5
.Lone_3_1_qall_CPI50_13:
	.short	1
	.p2align 5
.Lone_3_1_qall_CPI50_2:
	.byte	0
	.byte	255
	.p2align 5
.Lone_3_1_qall_CPI50_3:
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	9
	.byte	9
	.byte	18
	.byte	18
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	9
	.byte	9
	.byte	18
	.byte	18
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qall_CPI50_4:
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qall_CPI50_5:
	.byte	3
	.byte	0
	.p2align 5
.Lone_3_1_qall_CPI50_6:
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	3
	.byte	3
	.byte	6
	.byte	6
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	3
	.byte	3
	.byte	6
	.byte	6
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qall_CPI50_7:
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qall_CPI50_8:
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qall_CPI50_9:
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 6
	.globl one_3_1_qn1
one_3_1_qn1:
.Lone_3_1_qn1_func_begin50:
	testq	%rsi, %rsi
.Lone_3_1_qn1_tmp4821:
	jle	.Lone_3_1_qn1_BB50_1
.Lone_3_1_qn1_tmp4822:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$992, %rsp
	leaq	960(%rdi), %rax
	vxorps	%xmm3, %xmm3, %xmm3
	vpbroadcastw	.Lone_3_1_qn1_CPI50_0(%rip), %ymm0
	vpbroadcastw	.Lone_3_1_qn1_CPI50_1(%rip), %ymm1
	vmovdqa	%ymm1, 64(%rsp)
	xorl	%r8d, %r8d
	vpbroadcastw	.Lone_3_1_qn1_CPI50_2(%rip), %ymm2
	vpbroadcastw	.Lone_3_1_qn1_CPI50_5(%rip), %ymm5
	vxorps	%xmm6, %xmm6, %xmm6
	jmp	.Lone_3_1_qn1_BB50_4
.Lone_3_1_qn1_tmp4823:
.Lone_3_1_qn1_tmp4824:
	.p2align	4
.Lone_3_1_qn1_BB50_18:
	vmovaps	800(%rsp), %ymm1
.Lone_3_1_qn1_tmp4825:
	vfmadd213ps	832(%rsp), %ymm7, %ymm1
.Lone_3_1_qn1_tmp4826:
	vmovaps	768(%rsp), %ymm4
	vfmadd213ps	736(%rsp), %ymm3, %ymm4
.Lone_3_1_qn1_tmp4827:
	addq	$1, %r8
.Lone_3_1_qn1_tmp4828:
	addq	$1280, %rax
	addq	$256, %rdx
	vmovaps	%ymm1, %ymm3
	vmovaps	%ymm4, %ymm6
.Lone_3_1_qn1_tmp4829:
	cmpq	%rsi, %r8
.Lone_3_1_qn1_tmp4830:
	je	.Lone_3_1_qn1_BB50_19
.Lone_3_1_qn1_tmp4831:
.Lone_3_1_qn1_BB50_4:
	vmovaps	%ymm6, 736(%rsp)
.Lone_3_1_qn1_tmp4832:
	vmovaps	%ymm3, 832(%rsp)
.Lone_3_1_qn1_tmp4833:
	leaq	(%r8,%r8,4), %r9
	shlq	$8, %r9
.Lone_3_1_qn1_tmp4834:
	vmovsd	16(%rdi,%r9), %xmm1
	vmovsd	(%rdi,%r9), %xmm3
	vmovlhps	%xmm1, %xmm3, %xmm1
	vcvtph2ps	%xmm1, %ymm1
.Lone_3_1_qn1_tmp4835:
	vmovaps	%ymm1, 800(%rsp)
.Lone_3_1_qn1_tmp4836:
	vmovsd	24(%rdi,%r9), %xmm1
	vmovsd	8(%rdi,%r9), %xmm3
	vmovlhps	%xmm1, %xmm3, %xmm1
	vcvtph2ps	%xmm1, %ymm1
.Lone_3_1_qn1_tmp4837:
	vmovaps	%ymm1, 768(%rsp)
.Lone_3_1_qn1_tmp4838:
	vmovdqu	32(%rdi,%r9), %ymm1
	vmovdqu	448(%rdi,%r9), %ymm3
	vpmaddubsw	%ymm0, %ymm1, %ymm4
	vmovdqa	%ymm4, 704(%rsp)
	vmovdqa	64(%rsp), %ymm4
	vpmaddubsw	%ymm4, %ymm1, %ymm1
	vmovdqa	%ymm1, 672(%rsp)
	vpmaddubsw	%ymm0, %ymm3, %ymm1
	vmovdqa	%ymm1, 640(%rsp)
	vpmaddubsw	%ymm4, %ymm3, %ymm1
	vmovdqa	%ymm1, 608(%rsp)
	vmovdqu	864(%rdi,%r9), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm3
	vmovdqa	%ymm3, 576(%rsp)
	vpmaddubsw	%ymm4, %ymm1, %ymm1
.Lone_3_1_qn1_tmp4839:
	vmovdqa	%ymm1, 544(%rsp)
	movq	%rdx, %r9
.Lone_3_1_qn1_tmp4840:
	movq	%rax, %r10
	vxorps	%xmm7, %xmm7, %xmm7
	vpxor	%xmm3, %xmm3, %xmm3
	xorl	%r11d, %r11d
	jmp	.Lone_3_1_qn1_BB50_5
.Lone_3_1_qn1_tmp4841:
	.p2align	4
.Lone_3_1_qn1_BB50_17:
	vmovdqa	448(%rsp), %ymm10
.Lone_3_1_qn1_tmp4842:
	vpsrlw	$8, %ymm10, %ymm11
	vpand	.Lone_3_1_qn1_CPI50_10(%rip), %ymm12, %ymm12
.Lone_3_1_qn1_tmp4843:
	vpor	%ymm11, %ymm12, %ymm11
.Lone_3_1_qn1_tmp4844:
	vpshufb	%ymm11, %ymm8, %ymm8
.Lone_3_1_qn1_tmp4845:
	vpaddb	480(%rsp), %ymm8, %ymm10
.Lone_3_1_qn1_tmp4846:
	vpunpcklwd	%ymm7, %ymm4, %ymm8
.Lone_3_1_qn1_tmp4847:
	vpunpckhwd	%ymm7, %ymm4, %ymm7
.Lone_3_1_qn1_tmp4848:
	vpunpcklwd	%ymm6, %ymm3, %ymm4
.Lone_3_1_qn1_tmp4849:
	vpunpckhwd	%ymm6, %ymm3, %ymm12
.Lone_3_1_qn1_tmp4850:
	vpunpcklwd	%ymm10, %ymm1, %ymm11
.Lone_3_1_qn1_tmp4851:
	vpunpckhwd	%ymm10, %ymm1, %ymm3
.Lone_3_1_qn1_tmp4852:
	vpbroadcastd	(%r9), %ymm1
.Lone_3_1_qn1_tmp4853:
	vmovdqa	96(%rsp), %ymm6
.Lone_3_1_qn1_tmp4854:
	vpmaddubsw	%ymm1, %ymm6, %ymm6
	vpmaddubsw	%ymm1, %ymm9, %ymm1
.Lone_3_1_qn1_tmp4855:
	vpbroadcastd	4(%r9), %ymm9
.Lone_3_1_qn1_tmp4856:
	vmovdqa	32(%rsp), %ymm10
.Lone_3_1_qn1_tmp4857:
	vpmaddubsw	%ymm9, %ymm10, %ymm10
.Lone_3_1_qn1_tmp4858:
	vpaddw	%ymm6, %ymm10, %ymm6
.Lone_3_1_qn1_tmp4859:
	vpmaddubsw	%ymm9, %ymm14, %ymm9
.Lone_3_1_qn1_tmp4860:
	vpaddw	%ymm1, %ymm9, %ymm1
.Lone_3_1_qn1_tmp4861:
	vpbroadcastd	8(%r9), %ymm9
.Lone_3_1_qn1_tmp4862:
	vmovdqa	384(%rsp), %ymm10
.Lone_3_1_qn1_tmp4863:
	vpmaddubsw	%ymm9, %ymm10, %ymm10
	vpaddw	%ymm6, %ymm10, %ymm6
	vpmaddubsw	%ymm9, %ymm15, %ymm9
.Lone_3_1_qn1_tmp4864:
	vpaddw	%ymm1, %ymm9, %ymm1
.Lone_3_1_qn1_tmp4865:
	vpbroadcastd	12(%r9), %ymm9
.Lone_3_1_qn1_tmp4866:
	vmovdqa	416(%rsp), %ymm10
.Lone_3_1_qn1_tmp4867:
	vpmaddubsw	%ymm9, %ymm10, %ymm10
	vpaddw	%ymm6, %ymm10, %ymm6
	vpmaddubsw	%ymm9, %ymm13, %ymm9
.Lone_3_1_qn1_tmp4868:
	vpaddw	%ymm1, %ymm9, %ymm1
.Lone_3_1_qn1_tmp4869:
	vpbroadcastd	32(%r9), %ymm9
.Lone_3_1_qn1_tmp4870:
	vpbroadcastw	.Lone_3_1_qn1_CPI50_13(%rip), %ymm14
.Lone_3_1_qn1_tmp4871:
	vpmaddwd	%ymm6, %ymm14, %ymm6
	vpmaddwd	%ymm1, %ymm14, %ymm1
.Lone_3_1_qn1_tmp4872:
	vpaddd	%ymm6, %ymm9, %ymm6
.Lone_3_1_qn1_tmp4873:
	vpaddd	%ymm1, %ymm9, %ymm1
.Lone_3_1_qn1_tmp4874:
	vpbroadcastd	16(%r9), %ymm9
	vmovdqa	512(%rsp), %ymm10
.Lone_3_1_qn1_tmp4875:
	vpmaddubsw	%ymm9, %ymm10, %ymm10
	vmovdqa	(%rsp), %ymm13
.Lone_3_1_qn1_tmp4876:
	vpmaddubsw	%ymm9, %ymm13, %ymm9
.Lone_3_1_qn1_tmp4877:
	vpbroadcastd	20(%r9), %ymm13
	vpmaddubsw	%ymm13, %ymm8, %ymm8
.Lone_3_1_qn1_tmp4878:
	vpmaddubsw	%ymm13, %ymm7, %ymm7
.Lone_3_1_qn1_tmp4879:
	vpbroadcastd	24(%r9), %ymm13
.Lone_3_1_qn1_tmp4880:
	vpmaddubsw	%ymm13, %ymm4, %ymm4
.Lone_3_1_qn1_tmp4881:
	vpaddw	%ymm4, %ymm8, %ymm4
	vpmaddubsw	%ymm13, %ymm12, %ymm8
.Lone_3_1_qn1_tmp4882:
	vpaddw	%ymm7, %ymm8, %ymm7
.Lone_3_1_qn1_tmp4883:
	vpbroadcastd	28(%r9), %ymm8
.Lone_3_1_qn1_tmp4884:
	vpmaddubsw	%ymm8, %ymm11, %ymm11
.Lone_3_1_qn1_tmp4885:
	vpaddw	%ymm4, %ymm11, %ymm4
	vpaddw	%ymm4, %ymm10, %ymm4
	vpmaddubsw	%ymm8, %ymm3, %ymm3
.Lone_3_1_qn1_tmp4886:
	vpaddw	%ymm7, %ymm3, %ymm3
.Lone_3_1_qn1_tmp4887:
	vpaddw	%ymm3, %ymm9, %ymm3
.Lone_3_1_qn1_tmp4888:
.Lone_3_1_qn1_tmp4889:
	vpmaddwd	%ymm4, %ymm14, %ymm4
	vpaddd	%ymm6, %ymm4, %ymm4
.Lone_3_1_qn1_tmp4890:
	vpmaddwd	%ymm3, %ymm14, %ymm3
.Lone_3_1_qn1_tmp4891:
	vpaddd	%ymm1, %ymm3, %ymm1
.Lone_3_1_qn1_tmp4892:
.Lone_3_1_qn1_tmp4893:
	vbroadcastss	60(%r9), %ymm3
.Lone_3_1_qn1_tmp4894:
	vbroadcastss	.Lone_3_1_qn1_CPI50_12(%rip), %ymm6
.Lone_3_1_qn1_tmp4895:
	vaddps	%ymm6, %ymm4, %ymm4
.Lone_3_1_qn1_tmp4896:
	vmovaps	896(%rsp), %ymm7
	vfmadd231ps	%ymm4, %ymm3, %ymm7
.Lone_3_1_qn1_tmp4897:
.Lone_3_1_qn1_tmp4898:
	vaddps	%ymm6, %ymm1, %ymm1
.Lone_3_1_qn1_tmp4899:
	vmovaps	928(%rsp), %ymm4
	vfmadd231ps	%ymm1, %ymm3, %ymm4
.Lone_3_1_qn1_tmp4900:
	vmovaps	%ymm4, %ymm3
.Lone_3_1_qn1_tmp4901:
	addq	$1, %r11
.Lone_3_1_qn1_tmp4902:
	addq	$96, %r10
	addq	$64, %r9
	cmpq	$4, %r11
	je	.Lone_3_1_qn1_BB50_18
.Lone_3_1_qn1_tmp4903:
.Lone_3_1_qn1_BB50_5:
	vmovdqa	%ymm3, 928(%rsp)
.Lone_3_1_qn1_tmp4904:
	vmovdqa	672(%rsp), %ymm1
	vmovdqa	704(%rsp), %ymm12
.Lone_3_1_qn1_tmp4905:
	cmpq	$2, %r11
.Lone_3_1_qn1_tmp4906:
	jb	.Lone_3_1_qn1_BB50_7
.Lone_3_1_qn1_tmp4907:
	vmovdqa	704(%rsp), %ymm1
.Lone_3_1_qn1_tmp4908:
	vpmaddubsw	%ymm0, %ymm1, %ymm12
.Lone_3_1_qn1_tmp4909:
	vmovdqa	672(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm1
.Lone_3_1_qn1_tmp4910:
.Lone_3_1_qn1_BB50_7:
	vmovdqa	%ymm1, 448(%rsp)
.Lone_3_1_qn1_tmp4911:
	vmovdqa	.Lone_3_1_qn1_CPI50_3(%rip), %ymm3
	testb	$1, %r11b
	je	.Lone_3_1_qn1_BB50_9
.Lone_3_1_qn1_tmp4912:
	vmovdqa	.Lone_3_1_qn1_CPI50_4(%rip), %ymm3
.Lone_3_1_qn1_tmp4913:
.Lone_3_1_qn1_BB50_9:
	vmovaps	%ymm7, 896(%rsp)
.Lone_3_1_qn1_tmp4914:
	vmovdqa	640(%rsp), %ymm4
	vmovdqa	608(%rsp), %ymm1
.Lone_3_1_qn1_tmp4915:
	cmpq	$2, %r11
.Lone_3_1_qn1_tmp4916:
	jb	.Lone_3_1_qn1_BB50_11
.Lone_3_1_qn1_tmp4917:
	vmovdqa	640(%rsp), %ymm1
.Lone_3_1_qn1_tmp4918:
	vpmaddubsw	%ymm0, %ymm1, %ymm4
.Lone_3_1_qn1_tmp4919:
	vmovdqa	608(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm1
.Lone_3_1_qn1_tmp4920:
.Lone_3_1_qn1_BB50_11:
	vmovdqa	%ymm1, 480(%rsp)
	vmovdqa	%ymm4, 512(%rsp)
	vmovdqu	-896(%r10), %xmm1
	vmovdqu	-880(%r10), %xmm4
	vinserti128	$1, -864(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm6
	vmovdqa	64(%rsp), %ymm9
	vpmaddubsw	%ymm9, %ymm1, %ymm1
	vpsrlw	$8, %ymm6, %ymm7
	vpand	%ymm2, %ymm1, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vmovdqa	.Lone_3_1_qn1_CPI50_3(%rip), %ymm11
	vpshufb	%ymm7, %ymm11, %ymm14
	vmovdqa	.Lone_3_1_qn1_CPI50_4(%rip), %ymm10
	vpshufb	%ymm7, %ymm10, %ymm7
	vmovdqa	%ymm7, 32(%rsp)
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm6, %ymm7
	vpand	%ymm2, %ymm1, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm11, %ymm8
	vpshufb	%ymm7, %ymm10, %ymm7
	vmovdqa	%ymm7, (%rsp)
	vpmaddubsw	%ymm5, %ymm6, %ymm6
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm6, %ymm1, %ymm1
	vinserti128	$1, -848(%r10), %ymm4, %ymm4
	vpshufb	%ymm1, %ymm10, %ymm13
	vpmaddubsw	%ymm0, %ymm4, %ymm1
	vpmaddubsw	%ymm9, %ymm4, %ymm6
	vpsrlw	$8, %ymm1, %ymm4
	vpand	%ymm2, %ymm6, %ymm7
	vpor	%ymm4, %ymm7, %ymm4
	vpshufb	%ymm4, %ymm11, %ymm7
	vpshufb	%ymm4, %ymm10, %ymm4
	vmovdqa	%ymm4, 352(%rsp)
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpsrlw	$8, %ymm1, %ymm15
	vpand	%ymm2, %ymm6, %ymm4
	vpor	%ymm4, %ymm15, %ymm4
	vpshufb	%ymm4, %ymm11, %ymm15
	vmovdqa	%ymm15, 96(%rsp)
	vpshufb	%ymm4, %ymm10, %ymm4
	vmovdqa	%ymm4, 320(%rsp)
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpmaddubsw	%ymm5, %ymm6, %ymm4
	vpsrlw	$8, %ymm1, %ymm1
	vpand	%ymm2, %ymm4, %ymm4
	vpor	%ymm1, %ymm4, %ymm1
	vpshufb	%ymm1, %ymm10, %ymm1
	vmovdqa	%ymm1, 288(%rsp)
	vmovdqu	-832(%r10), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm4
	vpmaddubsw	%ymm9, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm6
	vpand	%ymm2, %ymm1, %ymm15
	vpor	%ymm6, %ymm15, %ymm6
	vpshufb	%ymm6, %ymm11, %ymm9
	vmovdqa	%ymm9, 256(%rsp)
	vpshufb	%ymm6, %ymm10, %ymm6
	vmovdqa	%ymm6, 224(%rsp)
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm6
	vpand	%ymm2, %ymm1, %ymm15
	vpor	%ymm6, %ymm15, %ymm6
	vpshufb	%ymm6, %ymm11, %ymm9
	vmovdqa	%ymm9, 192(%rsp)
	vpshufb	%ymm6, %ymm10, %ymm6
	vmovdqa	%ymm6, 160(%rsp)
	vpmaddubsw	%ymm5, %ymm4, %ymm4
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm4
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm4, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm10, %ymm1
.Lone_3_1_qn1_tmp4921:
	vmovdqa	%ymm1, 128(%rsp)
	vmovdqa	.Lone_3_1_qn1_CPI50_6(%rip), %ymm6
	testb	$1, %r11b
.Lone_3_1_qn1_tmp4922:
	je	.Lone_3_1_qn1_BB50_13
.Lone_3_1_qn1_tmp4923:
	vmovdqa	.Lone_3_1_qn1_CPI50_7(%rip), %ymm6
.Lone_3_1_qn1_tmp4924:
.Lone_3_1_qn1_BB50_13:
	vpsrlw	$8, %ymm12, %ymm1
	vpand	448(%rsp), %ymm2, %ymm4
	vpor	%ymm1, %ymm4, %ymm1
	vpshufb	%ymm1, %ymm3, %ymm1
.Lone_3_1_qn1_tmp4925:
	vmovdqa	%ymm1, 416(%rsp)
	vmovdqu	-480(%r10), %xmm1
.Lone_3_1_qn1_tmp4926:
	vinserti128	$1, -448(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm4
	vmovdqa	64(%rsp), %ymm3
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm11
	vpand	%ymm2, %ymm1, %ymm12
.Lone_3_1_qn1_tmp4927:
	vpor	%ymm11, %ymm12, %ymm11
	vmovdqa	.Lone_3_1_qn1_CPI50_6(%rip), %ymm15
	vpshufb	%ymm11, %ymm15, %ymm12
	vpaddb	%ymm14, %ymm12, %ymm14
.Lone_3_1_qn1_tmp4928:
	vmovdqa	.Lone_3_1_qn1_CPI50_7(%rip), %ymm12
	vpshufb	%ymm11, %ymm12, %ymm11
	vpaddb	32(%rsp), %ymm11, %ymm9
.Lone_3_1_qn1_tmp4929:
	vmovdqa	%ymm9, 32(%rsp)
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm10
	vpand	%ymm2, %ymm1, %ymm11
	vpor	%ymm10, %ymm11, %ymm10
	vpshufb	%ymm10, %ymm15, %ymm11
	vpaddb	%ymm8, %ymm11, %ymm8
.Lone_3_1_qn1_tmp4930:
	vmovdqa	%ymm8, 384(%rsp)
	vpshufb	%ymm10, %ymm12, %ymm9
.Lone_3_1_qn1_tmp4931:
	vpaddb	(%rsp), %ymm9, %ymm8
.Lone_3_1_qn1_tmp4932:
	vmovdqa	%ymm8, (%rsp)
	vpmaddubsw	%ymm5, %ymm4, %ymm4
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm4
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm4, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm12, %ymm1
	vpaddb	%ymm1, %ymm13, %ymm1
.Lone_3_1_qn1_tmp4933:
	vmovdqa	%ymm1, 864(%rsp)
	vmovdqu	-464(%r10), %xmm1
.Lone_3_1_qn1_tmp4934:
	vinserti128	$1, -432(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm4
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm8
.Lone_3_1_qn1_tmp4935:
	vpand	%ymm2, %ymm1, %ymm9
	vpor	%ymm8, %ymm9, %ymm8
	vpshufb	%ymm8, %ymm15, %ymm9
	vpaddb	%ymm7, %ymm9, %ymm9
.Lone_3_1_qn1_tmp4936:
	vpshufb	%ymm8, %ymm12, %ymm7
	vpaddb	352(%rsp), %ymm7, %ymm7
.Lone_3_1_qn1_tmp4937:
	vmovdqa	%ymm7, 352(%rsp)
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm7
.Lone_3_1_qn1_tmp4938:
	vpand	%ymm2, %ymm1, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm15, %ymm8
	vpaddb	96(%rsp), %ymm8, %ymm13
.Lone_3_1_qn1_tmp4939:
	vpshufb	%ymm7, %ymm12, %ymm7
	vpaddb	320(%rsp), %ymm7, %ymm7
.Lone_3_1_qn1_tmp4940:
	vmovdqa	%ymm7, 320(%rsp)
	vpmaddubsw	%ymm5, %ymm4, %ymm4
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm4
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm4, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm12, %ymm1
	vpaddb	288(%rsp), %ymm1, %ymm1
.Lone_3_1_qn1_tmp4941:
	vmovdqa	%ymm1, 288(%rsp)
	vmovdqu	-416(%r10), %ymm1
.Lone_3_1_qn1_tmp4942:
	vpmaddubsw	%ymm0, %ymm1, %ymm4
	vpmaddubsw	%ymm3, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm7
.Lone_3_1_qn1_tmp4943:
	vpand	%ymm2, %ymm1, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm15, %ymm8
	vpaddb	256(%rsp), %ymm8, %ymm3
.Lone_3_1_qn1_tmp4944:
	vmovdqa	%ymm3, 256(%rsp)
	vpshufb	%ymm7, %ymm12, %ymm7
	vpaddb	224(%rsp), %ymm7, %ymm3
.Lone_3_1_qn1_tmp4945:
	vmovdqa	%ymm3, 224(%rsp)
	vpmaddubsw	%ymm0, %ymm4, %ymm4
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm7
	vpand	%ymm2, %ymm1, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm15, %ymm8
	vpaddb	192(%rsp), %ymm8, %ymm3
.Lone_3_1_qn1_tmp4946:
	vmovdqa	%ymm3, 192(%rsp)
	vpshufb	%ymm7, %ymm12, %ymm7
	vpaddb	160(%rsp), %ymm7, %ymm3
.Lone_3_1_qn1_tmp4947:
	vmovdqa	%ymm3, 160(%rsp)
	vpmaddubsw	%ymm5, %ymm4, %ymm4
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm4, %ymm4
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm4, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm12, %ymm1
	vpaddb	128(%rsp), %ymm1, %ymm1
.Lone_3_1_qn1_tmp4948:
	vmovdqa	%ymm1, 128(%rsp)
	vmovdqa	576(%rsp), %ymm3
	vmovdqa	544(%rsp), %ymm12
.Lone_3_1_qn1_tmp4949:
	cmpq	$2, %r11
.Lone_3_1_qn1_tmp4950:
	jb	.Lone_3_1_qn1_BB50_15
.Lone_3_1_qn1_tmp4951:
	vmovdqa	576(%rsp), %ymm1
.Lone_3_1_qn1_tmp4952:
	vpmaddubsw	%ymm0, %ymm1, %ymm3
.Lone_3_1_qn1_tmp4953:
	vmovdqa	544(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm12
.Lone_3_1_qn1_tmp4954:
.Lone_3_1_qn1_BB50_15:
	vmovdqa	%ymm3, 448(%rsp)
.Lone_3_1_qn1_tmp4955:
	vmovdqa	512(%rsp), %ymm1
	vpsrlw	$8, %ymm1, %ymm1
	vpand	480(%rsp), %ymm2, %ymm4
	vpor	%ymm1, %ymm4, %ymm1
	vpshufb	%ymm1, %ymm6, %ymm1
	vpaddb	416(%rsp), %ymm1, %ymm1
.Lone_3_1_qn1_tmp4956:
	vmovdqa	%ymm1, 480(%rsp)
.Lone_3_1_qn1_tmp4957:
	vmovdqu	-64(%r10), %xmm1
.Lone_3_1_qn1_tmp4958:
	vinserti128	$1, -32(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm3
	vmovdqa	64(%rsp), %ymm7
	vpmaddubsw	%ymm7, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm4
	vpand	%ymm2, %ymm1, %ymm6
	vpor	%ymm4, %ymm6, %ymm4
	vmovdqa	.Lone_3_1_qn1_CPI50_8(%rip), %ymm10
	vpshufb	%ymm4, %ymm10, %ymm6
	vpaddb	%ymm6, %ymm14, %ymm6
.Lone_3_1_qn1_tmp4959:
	vmovdqa	%ymm6, 96(%rsp)
	vmovdqa	.Lone_3_1_qn1_CPI50_9(%rip), %ymm11
	vpshufb	%ymm4, %ymm11, %ymm4
	vpaddb	32(%rsp), %ymm4, %ymm4
.Lone_3_1_qn1_tmp4960:
	vmovdqa	%ymm4, 32(%rsp)
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm4
.Lone_3_1_qn1_tmp4961:
	vpand	%ymm2, %ymm1, %ymm6
.Lone_3_1_qn1_tmp4962:
	vpor	%ymm4, %ymm6, %ymm4
	vpshufb	%ymm4, %ymm10, %ymm6
	vpaddb	384(%rsp), %ymm6, %ymm6
.Lone_3_1_qn1_tmp4963:
	vmovdqa	%ymm6, 384(%rsp)
	vpshufb	%ymm4, %ymm11, %ymm4
	vpaddb	(%rsp), %ymm4, %ymm4
.Lone_3_1_qn1_tmp4964:
	vmovdqa	%ymm4, 416(%rsp)
.Lone_3_1_qn1_tmp4965:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm3
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm3, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm11, %ymm1
	vpaddb	864(%rsp), %ymm1, %ymm1
.Lone_3_1_qn1_tmp4966:
	vmovdqa	%ymm1, 512(%rsp)
.Lone_3_1_qn1_tmp4967:
	vmovdqu	-48(%r10), %xmm1
.Lone_3_1_qn1_tmp4968:
	vinserti128	$1, -16(%r10), %ymm1, %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm3
	vpmaddubsw	%ymm7, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm4
.Lone_3_1_qn1_tmp4969:
	vpand	%ymm2, %ymm1, %ymm6
.Lone_3_1_qn1_tmp4970:
	vpor	%ymm4, %ymm6, %ymm4
	vpshufb	%ymm4, %ymm10, %ymm6
	vpaddb	%ymm6, %ymm9, %ymm9
.Lone_3_1_qn1_tmp4971:
	vpshufb	%ymm4, %ymm11, %ymm4
	vpaddb	352(%rsp), %ymm4, %ymm14
.Lone_3_1_qn1_tmp4972:
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm4
	vpand	%ymm2, %ymm1, %ymm6
	vpor	%ymm4, %ymm6, %ymm4
	vpshufb	%ymm4, %ymm10, %ymm6
	vpaddb	%ymm6, %ymm13, %ymm15
.Lone_3_1_qn1_tmp4973:
	vpshufb	%ymm4, %ymm11, %ymm4
	vpaddb	320(%rsp), %ymm4, %ymm13
.Lone_3_1_qn1_tmp4974:
	vpmaddubsw	%ymm5, %ymm3, %ymm3
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm3
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm3, %ymm1, %ymm1
	vpshufb	%ymm1, %ymm11, %ymm1
	vpaddb	288(%rsp), %ymm1, %ymm1
.Lone_3_1_qn1_tmp4975:
	vmovdqa	%ymm1, (%rsp)
	vmovdqu	(%r10), %ymm1
.Lone_3_1_qn1_tmp4976:
	vpmaddubsw	%ymm0, %ymm1, %ymm3
	vpmaddubsw	%ymm7, %ymm1, %ymm1
	vpsrlw	$8, %ymm3, %ymm4
	vpand	%ymm2, %ymm1, %ymm6
	vpor	%ymm4, %ymm6, %ymm6
	vpshufb	%ymm6, %ymm10, %ymm4
	vpaddb	256(%rsp), %ymm4, %ymm4
.Lone_3_1_qn1_tmp4977:
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	224(%rsp), %ymm6, %ymm7
.Lone_3_1_qn1_tmp4978:
	vpmaddubsw	%ymm0, %ymm3, %ymm8
	vpmaddubsw	%ymm0, %ymm1, %ymm1
	vpsrlw	$8, %ymm8, %ymm3
	vpand	%ymm2, %ymm1, %ymm6
	vpor	%ymm3, %ymm6, %ymm6
	vpshufb	%ymm6, %ymm10, %ymm3
	vpaddb	192(%rsp), %ymm3, %ymm3
.Lone_3_1_qn1_tmp4979:
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	160(%rsp), %ymm6, %ymm6
.Lone_3_1_qn1_tmp4980:
	vpmaddubsw	%ymm5, %ymm8, %ymm8
	vpmaddubsw	%ymm5, %ymm1, %ymm1
	vpsrlw	$8, %ymm8, %ymm8
	vpand	%ymm2, %ymm1, %ymm1
	vpor	%ymm1, %ymm8, %ymm1
	vpshufb	%ymm1, %ymm11, %ymm1
	vpaddb	128(%rsp), %ymm1, %ymm1
.Lone_3_1_qn1_tmp4981:
	vmovdqa	%ymm10, %ymm8
	testb	$1, %r11b
.Lone_3_1_qn1_tmp4982:
	je	.Lone_3_1_qn1_BB50_17
.Lone_3_1_qn1_tmp4983:
	vmovdqa	.Lone_3_1_qn1_CPI50_9(%rip), %ymm8
	jmp	.Lone_3_1_qn1_BB50_17
.Lone_3_1_qn1_tmp4984:
.Lone_3_1_qn1_BB50_19:
	movq	%rbp, %rsp
	popq	%rbp
	jmp	.Lone_3_1_qn1_BB50_2
.Lone_3_1_qn1_tmp4985:
.Lone_3_1_qn1_BB50_1:
	vpxor	%xmm1, %xmm1, %xmm1
.Lone_3_1_qn1_tmp4986:
	vxorps	%xmm4, %xmm4, %xmm4
.Lone_3_1_qn1_tmp4987:
.Lone_3_1_qn1_BB50_2:
	vinserti128	$1, %xmm4, %ymm1, %ymm0
	vmovdqu	%ymm0, (%rcx)
	vperm2i128	$49, %ymm4, %ymm1, %ymm0
	vmovdqu	%ymm0, 32(%rcx)
.Lone_3_1_qn1_tmp4988:
	vzeroupper
.Lone_3_1_qn1_tmp4989:
	retq
.Lone_3_1_qn1_tmp4990:
.Lone_3_1_qn1_func_end50:
	.p2align 5
.Lone_3_1_qn1_CPI50_0:
	.byte	9
	.byte	0
	.p2align 5
.Lone_3_1_qn1_CPI50_1:
	.byte	0
	.byte	9
	.p2align 5
.Lone_3_1_qn1_CPI50_10:
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.p2align 5
.Lone_3_1_qn1_CPI50_12:
	.long	0xcb400000
	.p2align 5
.Lone_3_1_qn1_CPI50_13:
	.short	1
	.p2align 5
.Lone_3_1_qn1_CPI50_2:
	.byte	0
	.byte	255
	.p2align 5
.Lone_3_1_qn1_CPI50_3:
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	9
	.byte	9
	.byte	18
	.byte	18
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	9
	.byte	9
	.byte	18
	.byte	18
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qn1_CPI50_4:
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qn1_CPI50_5:
	.byte	3
	.byte	0
	.p2align 5
.Lone_3_1_qn1_CPI50_6:
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	3
	.byte	3
	.byte	6
	.byte	6
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	3
	.byte	3
	.byte	6
	.byte	6
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qn1_CPI50_7:
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qn1_CPI50_8:
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_3_1_qn1_CPI50_9:
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 6
	.globl one_4_1_qall
one_4_1_qall:
.Lone_4_1_qall_func_begin63:
	testq	%rsi, %rsi
.Lone_4_1_qall_tmp6951:
	jle	.Lone_4_1_qall_BB63_1
.Lone_4_1_qall_tmp6952:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$1152, %rsp
	leaq	1376(%rdi), %rax
	vxorps	%xmm3, %xmm3, %xmm3
	vpbroadcastw	.Lone_4_1_qall_CPI63_0(%rip), %ymm0
	vpbroadcastw	.Lone_4_1_qall_CPI63_1(%rip), %ymm1
	vmovdqa	%ymm1, 608(%rsp)
	vpbroadcastw	.Lone_4_1_qall_CPI63_2(%rip), %ymm2
	xorl	%r8d, %r8d
	vpbroadcastw	.Lone_4_1_qall_CPI63_5(%rip), %ymm4
	vxorps	%xmm6, %xmm6, %xmm6
	jmp	.Lone_4_1_qall_BB63_4
.Lone_4_1_qall_tmp6953:
.Lone_4_1_qall_tmp6954:
	.p2align	4
.Lone_4_1_qall_BB63_22:
	vmovaps	960(%rsp), %ymm1
.Lone_4_1_qall_tmp6955:
	vfmadd213ps	992(%rsp), %ymm7, %ymm1
.Lone_4_1_qall_tmp6956:
	vmovaps	928(%rsp), %ymm5
	vfmadd213ps	896(%rsp), %ymm3, %ymm5
.Lone_4_1_qall_tmp6957:
	addq	$1, %r8
.Lone_4_1_qall_tmp6958:
	addq	$1728, %rax
	addq	$256, %rdx
	vmovaps	%ymm1, %ymm3
	vmovaps	%ymm5, %ymm6
.Lone_4_1_qall_tmp6959:
	cmpq	%rsi, %r8
.Lone_4_1_qall_tmp6960:
	je	.Lone_4_1_qall_BB63_23
.Lone_4_1_qall_tmp6961:
.Lone_4_1_qall_BB63_4:
	vmovaps	%ymm6, 896(%rsp)
.Lone_4_1_qall_tmp6962:
	vmovaps	%ymm3, 992(%rsp)
.Lone_4_1_qall_tmp6963:
	imulq	$1728, %r8, %r9
.Lone_4_1_qall_tmp6964:
	vmovsd	16(%rdi,%r9), %xmm3
	vmovsd	(%rdi,%r9), %xmm5
	vmovlhps	%xmm3, %xmm5, %xmm3
	vcvtph2ps	%xmm3, %ymm1
.Lone_4_1_qall_tmp6965:
	vmovaps	%ymm1, 960(%rsp)
.Lone_4_1_qall_tmp6966:
	vmovsd	24(%rdi,%r9), %xmm3
	vmovsd	8(%rdi,%r9), %xmm5
	vmovlhps	%xmm3, %xmm5, %xmm3
	vcvtph2ps	%xmm3, %ymm1
.Lone_4_1_qall_tmp6967:
	vmovaps	%ymm1, 928(%rsp)
.Lone_4_1_qall_tmp6968:
	vmovdqu	32(%rdi,%r9), %ymm3
	vmovdqu	448(%rdi,%r9), %ymm5
	vpmaddubsw	%ymm0, %ymm3, %ymm1
	vmovdqa	%ymm1, 864(%rsp)
	vmovdqa	608(%rsp), %ymm6
	vpmaddubsw	%ymm6, %ymm3, %ymm1
	vmovdqa	%ymm1, 832(%rsp)
	vpmaddubsw	%ymm0, %ymm5, %ymm1
	vmovdqa	%ymm1, 800(%rsp)
	vpmaddubsw	%ymm6, %ymm5, %ymm1
	vmovdqa	%ymm1, 768(%rsp)
	vmovdqu	864(%rdi,%r9), %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm1
	vmovdqa	%ymm1, 736(%rsp)
	vpmaddubsw	%ymm6, %ymm3, %ymm1
	vmovdqa	%ymm1, 704(%rsp)
	vmovdqu	1280(%rdi,%r9), %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm1
	vmovdqa	%ymm1, 672(%rsp)
	vpmaddubsw	%ymm6, %ymm3, %ymm1
.Lone_4_1_qall_tmp6969:
	vmovdqa	%ymm1, 640(%rsp)
	movq	%rdx, %r9
.Lone_4_1_qall_tmp6970:
	movq	%rax, %r10
	vxorps	%xmm7, %xmm7, %xmm7
	vpxor	%xmm3, %xmm3, %xmm3
	xorl	%r11d, %r11d
	jmp	.Lone_4_1_qall_BB63_5
.Lone_4_1_qall_tmp6971:
	.p2align	4
.Lone_4_1_qall_BB63_21:
	vpsrlw	$8, %ymm7, %ymm7
.Lone_4_1_qall_tmp6972:
	vpand	.Lone_4_1_qall_CPI63_12(%rip), %ymm8, %ymm8
.Lone_4_1_qall_tmp6973:
	vpor	%ymm7, %ymm8, %ymm7
.Lone_4_1_qall_tmp6974:
	vpshufb	%ymm7, %ymm14, %ymm3
.Lone_4_1_qall_tmp6975:
	vpaddb	96(%rsp), %ymm3, %ymm8
.Lone_4_1_qall_tmp6976:
	vpunpcklwd	%ymm9, %ymm6, %ymm3
.Lone_4_1_qall_tmp6977:
	vpunpckhwd	%ymm9, %ymm6, %ymm6
.Lone_4_1_qall_tmp6978:
	vpunpcklwd	%ymm15, %ymm10, %ymm9
.Lone_4_1_qall_tmp6979:
	vpunpckhwd	%ymm15, %ymm10, %ymm10
.Lone_4_1_qall_tmp6980:
	vpunpcklwd	%ymm8, %ymm13, %ymm7
.Lone_4_1_qall_tmp6981:
	vpunpckhwd	%ymm8, %ymm13, %ymm8
.Lone_4_1_qall_tmp6982:
	vpbroadcastd	(%r9), %ymm13
.Lone_4_1_qall_tmp6983:
	vmovdqa	64(%rsp), %ymm1
	vpmaddubsw	%ymm13, %ymm1, %ymm14
	vpmaddubsw	%ymm13, %ymm11, %ymm11
.Lone_4_1_qall_tmp6984:
.Lone_4_1_qall_tmp6985:
.Lone_4_1_qall_tmp6986:
	vpbroadcastw	.Lone_4_1_qall_CPI63_15(%rip), %ymm1
	vpmaddwd	%ymm1, %ymm14, %ymm13
.Lone_4_1_qall_tmp6987:
	vpmaddwd	%ymm1, %ymm11, %ymm11
	vpbroadcastd	32(%r9), %ymm14
.Lone_4_1_qall_tmp6988:
	vpaddd	%ymm14, %ymm13, %ymm13
.Lone_4_1_qall_tmp6989:
	vpaddd	%ymm14, %ymm11, %ymm11
.Lone_4_1_qall_tmp6990:
	vpbroadcastd	4(%r9), %ymm14
	vmovdqa	224(%rsp), %ymm12
	vpmaddubsw	%ymm14, %ymm12, %ymm15
.Lone_4_1_qall_tmp6991:
	vpmaddubsw	%ymm14, %ymm5, %ymm5
.Lone_4_1_qall_tmp6992:
.Lone_4_1_qall_tmp6993:
.Lone_4_1_qall_tmp6994:
.Lone_4_1_qall_tmp6995:
	vpmaddwd	%ymm1, %ymm15, %ymm14
.Lone_4_1_qall_tmp6996:
	vpaddd	%ymm13, %ymm14, %ymm13
.Lone_4_1_qall_tmp6997:
.Lone_4_1_qall_tmp6998:
	vpmaddwd	%ymm1, %ymm5, %ymm5
.Lone_4_1_qall_tmp6999:
	vpaddd	%ymm5, %ymm11, %ymm5
.Lone_4_1_qall_tmp7000:
	vpbroadcastd	8(%r9), %ymm11
	vmovdqa	288(%rsp), %ymm12
	vpmaddubsw	%ymm11, %ymm12, %ymm14
	vmovdqa	(%rsp), %ymm12
	vpmaddubsw	%ymm11, %ymm12, %ymm11
.Lone_4_1_qall_tmp7001:
.Lone_4_1_qall_tmp7002:
.Lone_4_1_qall_tmp7003:
.Lone_4_1_qall_tmp7004:
	vpmaddwd	%ymm1, %ymm14, %ymm12
.Lone_4_1_qall_tmp7005:
	vpaddd	%ymm13, %ymm12, %ymm12
.Lone_4_1_qall_tmp7006:
.Lone_4_1_qall_tmp7007:
	vpmaddwd	%ymm1, %ymm11, %ymm11
.Lone_4_1_qall_tmp7008:
	vpaddd	%ymm5, %ymm11, %ymm5
.Lone_4_1_qall_tmp7009:
	vpbroadcastd	12(%r9), %ymm11
	vmovdqa	544(%rsp), %ymm13
	vpmaddubsw	%ymm11, %ymm13, %ymm13
	vmovdqa	32(%rsp), %ymm14
	vpmaddubsw	%ymm11, %ymm14, %ymm11
.Lone_4_1_qall_tmp7010:
.Lone_4_1_qall_tmp7011:
.Lone_4_1_qall_tmp7012:
.Lone_4_1_qall_tmp7013:
	vpmaddwd	%ymm1, %ymm13, %ymm13
.Lone_4_1_qall_tmp7014:
	vpaddd	%ymm12, %ymm13, %ymm12
.Lone_4_1_qall_tmp7015:
.Lone_4_1_qall_tmp7016:
	vpmaddwd	%ymm1, %ymm11, %ymm11
.Lone_4_1_qall_tmp7017:
	vpaddd	%ymm5, %ymm11, %ymm5
.Lone_4_1_qall_tmp7018:
	vpbroadcastd	16(%r9), %ymm11
	vmovdqa	576(%rsp), %ymm13
	vpmaddubsw	%ymm11, %ymm13, %ymm13
	vmovdqa	256(%rsp), %ymm14
	vpmaddubsw	%ymm11, %ymm14, %ymm11
.Lone_4_1_qall_tmp7019:
.Lone_4_1_qall_tmp7020:
.Lone_4_1_qall_tmp7021:
.Lone_4_1_qall_tmp7022:
	vpmaddwd	%ymm1, %ymm13, %ymm13
.Lone_4_1_qall_tmp7023:
	vpaddd	%ymm12, %ymm13, %ymm12
.Lone_4_1_qall_tmp7024:
.Lone_4_1_qall_tmp7025:
	vpmaddwd	%ymm1, %ymm11, %ymm11
.Lone_4_1_qall_tmp7026:
	vpaddd	%ymm5, %ymm11, %ymm5
.Lone_4_1_qall_tmp7027:
	vpbroadcastd	20(%r9), %ymm11
	vpmaddubsw	%ymm11, %ymm3, %ymm3
.Lone_4_1_qall_tmp7028:
	vpmaddubsw	%ymm11, %ymm6, %ymm6
.Lone_4_1_qall_tmp7029:
.Lone_4_1_qall_tmp7030:
.Lone_4_1_qall_tmp7031:
.Lone_4_1_qall_tmp7032:
	vpmaddwd	%ymm1, %ymm3, %ymm3
.Lone_4_1_qall_tmp7033:
	vpaddd	%ymm3, %ymm12, %ymm3
.Lone_4_1_qall_tmp7034:
.Lone_4_1_qall_tmp7035:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qall_tmp7036:
	vpaddd	%ymm5, %ymm6, %ymm5
.Lone_4_1_qall_tmp7037:
	vpbroadcastd	24(%r9), %ymm6
	vpmaddubsw	%ymm6, %ymm9, %ymm9
.Lone_4_1_qall_tmp7038:
	vpmaddubsw	%ymm6, %ymm10, %ymm6
.Lone_4_1_qall_tmp7039:
.Lone_4_1_qall_tmp7040:
.Lone_4_1_qall_tmp7041:
.Lone_4_1_qall_tmp7042:
	vpmaddwd	%ymm1, %ymm9, %ymm9
.Lone_4_1_qall_tmp7043:
	vpaddd	%ymm3, %ymm9, %ymm3
.Lone_4_1_qall_tmp7044:
.Lone_4_1_qall_tmp7045:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qall_tmp7046:
	vpaddd	%ymm5, %ymm6, %ymm5
.Lone_4_1_qall_tmp7047:
	vpbroadcastd	28(%r9), %ymm6
	vpmaddubsw	%ymm6, %ymm7, %ymm7
.Lone_4_1_qall_tmp7048:
	vpmaddubsw	%ymm6, %ymm8, %ymm6
.Lone_4_1_qall_tmp7049:
.Lone_4_1_qall_tmp7050:
.Lone_4_1_qall_tmp7051:
.Lone_4_1_qall_tmp7052:
	vpmaddwd	%ymm1, %ymm7, %ymm7
.Lone_4_1_qall_tmp7053:
	vpaddd	%ymm3, %ymm7, %ymm3
.Lone_4_1_qall_tmp7054:
.Lone_4_1_qall_tmp7055:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qall_tmp7056:
	vpaddd	%ymm5, %ymm6, %ymm5
.Lone_4_1_qall_tmp7057:
.Lone_4_1_qall_tmp7058:
	vbroadcastss	60(%r9), %ymm6
.Lone_4_1_qall_tmp7059:
	vbroadcastss	.Lone_4_1_qall_CPI63_14(%rip), %ymm1
.Lone_4_1_qall_tmp7060:
	vaddps	%ymm1, %ymm3, %ymm3
.Lone_4_1_qall_tmp7061:
	vmovaps	1056(%rsp), %ymm7
	vfmadd231ps	%ymm3, %ymm6, %ymm7
.Lone_4_1_qall_tmp7062:
.Lone_4_1_qall_tmp7063:
	vaddps	%ymm1, %ymm5, %ymm3
.Lone_4_1_qall_tmp7064:
	vmovaps	1088(%rsp), %ymm1
	vfmadd231ps	%ymm3, %ymm6, %ymm1
.Lone_4_1_qall_tmp7065:
	vmovaps	%ymm1, %ymm3
.Lone_4_1_qall_tmp7066:
	addq	$1, %r11
.Lone_4_1_qall_tmp7067:
	addq	$96, %r10
	addq	$64, %r9
	cmpq	$4, %r11
	je	.Lone_4_1_qall_BB63_22
.Lone_4_1_qall_tmp7068:
.Lone_4_1_qall_BB63_5:
	vmovdqa	832(%rsp), %ymm1
	vmovdqa	864(%rsp), %ymm5
.Lone_4_1_qall_tmp7069:
	cmpq	$2, %r11
.Lone_4_1_qall_tmp7070:
	jb	.Lone_4_1_qall_BB63_7
.Lone_4_1_qall_tmp7071:
	vmovdqa	864(%rsp), %ymm1
.Lone_4_1_qall_tmp7072:
	vpmaddubsw	%ymm0, %ymm1, %ymm5
.Lone_4_1_qall_tmp7073:
	vmovdqa	832(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm1
.Lone_4_1_qall_tmp7074:
.Lone_4_1_qall_BB63_7:
	vmovdqa	%ymm1, 32(%rsp)
.Lone_4_1_qall_tmp7075:
	vmovdqa	.Lone_4_1_qall_CPI63_3(%rip), %ymm9
	testb	$1, %r11b
	je	.Lone_4_1_qall_BB63_9
.Lone_4_1_qall_tmp7076:
	vmovdqa	.Lone_4_1_qall_CPI63_4(%rip), %ymm9
.Lone_4_1_qall_tmp7077:
.Lone_4_1_qall_BB63_9:
	vmovdqa	%ymm3, 1088(%rsp)
.Lone_4_1_qall_tmp7078:
	vmovdqa	800(%rsp), %ymm3
	vmovdqa	768(%rsp), %ymm1
.Lone_4_1_qall_tmp7079:
	cmpq	$2, %r11
.Lone_4_1_qall_tmp7080:
	jb	.Lone_4_1_qall_BB63_11
.Lone_4_1_qall_tmp7081:
	vmovdqa	800(%rsp), %ymm1
.Lone_4_1_qall_tmp7082:
	vpmaddubsw	%ymm0, %ymm1, %ymm3
.Lone_4_1_qall_tmp7083:
	vmovdqa	768(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm1
.Lone_4_1_qall_tmp7084:
.Lone_4_1_qall_BB63_11:
	vmovdqa	%ymm5, (%rsp)
.Lone_4_1_qall_tmp7085:
	vmovdqa	%ymm1, 256(%rsp)
.Lone_4_1_qall_tmp7086:
	vmovdqa	%ymm3, 288(%rsp)
.Lone_4_1_qall_tmp7087:
	vmovaps	%ymm7, 1056(%rsp)
.Lone_4_1_qall_tmp7088:
	vmovaps	.Lone_4_1_qall_CPI63_6(%rip), %ymm3
	testb	$1, %r11b
	vmovdqa	608(%rsp), %ymm14
.Lone_4_1_qall_tmp7089:
	je	.Lone_4_1_qall_BB63_13
.Lone_4_1_qall_tmp7090:
	vmovaps	.Lone_4_1_qall_CPI63_7(%rip), %ymm3
.Lone_4_1_qall_tmp7091:
.Lone_4_1_qall_BB63_13:
	vmovaps	%ymm3, 224(%rsp)
	vmovdqu	-1312(%r10), %xmm3
	vmovdqu	-1296(%r10), %xmm6
	vinserti128	$1, -1280(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm7
	vpmaddubsw	%ymm14, %ymm3, %ymm8
	vpsrlw	$8, %ymm7, %ymm3
	vpand	%ymm2, %ymm8, %ymm10
	vpor	%ymm3, %ymm10, %ymm10
	vmovdqa	.Lone_4_1_qall_CPI63_3(%rip), %ymm11
	vpshufb	%ymm10, %ymm11, %ymm3
	vmovdqa	.Lone_4_1_qall_CPI63_4(%rip), %ymm1
	vpshufb	%ymm10, %ymm1, %ymm15
	vpmaddubsw	%ymm0, %ymm7, %ymm7
	vpmaddubsw	%ymm0, %ymm8, %ymm10
	vpsrlw	$8, %ymm7, %ymm8
	vpand	%ymm2, %ymm10, %ymm12
	vpor	%ymm8, %ymm12, %ymm8
	vpshufb	%ymm8, %ymm11, %ymm5
	vmovdqa	%ymm5, 192(%rsp)
	vpshufb	%ymm8, %ymm1, %ymm8
	vpmaddubsw	%ymm4, %ymm7, %ymm7
	vpmaddubsw	%ymm4, %ymm10, %ymm10
	vpsrlw	$8, %ymm7, %ymm7
	vpand	%ymm2, %ymm10, %ymm10
	vpor	%ymm7, %ymm10, %ymm7
	vpshufb	%ymm7, %ymm1, %ymm7
	vinserti128	$1, -1264(%r10), %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm6, %ymm12
	vpmaddubsw	%ymm14, %ymm6, %ymm13
	vpsrlw	$8, %ymm12, %ymm6
	vpand	%ymm2, %ymm13, %ymm10
	vpor	%ymm6, %ymm10, %ymm10
	vpshufb	%ymm10, %ymm11, %ymm5
	vmovdqa	%ymm5, 160(%rsp)
	vpshufb	%ymm10, %ymm1, %ymm5
	vmovdqa	%ymm5, 320(%rsp)
	vpmaddubsw	%ymm0, %ymm12, %ymm12
	vpmaddubsw	%ymm0, %ymm13, %ymm13
	vpsrlw	$8, %ymm12, %ymm5
	vpand	%ymm2, %ymm13, %ymm10
	vpor	%ymm5, %ymm10, %ymm5
	vpshufb	%ymm5, %ymm11, %ymm6
	vmovdqa	%ymm6, 64(%rsp)
	vpshufb	%ymm5, %ymm1, %ymm5
	vmovdqa	%ymm5, 96(%rsp)
	vpmaddubsw	%ymm4, %ymm12, %ymm5
	vpmaddubsw	%ymm4, %ymm13, %ymm10
	vpsrlw	$8, %ymm5, %ymm5
	vpand	%ymm2, %ymm10, %ymm10
	vpor	%ymm5, %ymm10, %ymm5
	vpshufb	%ymm5, %ymm1, %ymm5
	vmovdqa	%ymm5, 128(%rsp)
	vmovdqu	-1248(%r10), %ymm5
	vpmaddubsw	%ymm0, %ymm5, %ymm10
	vmovdqa	%ymm14, %ymm6
	vpmaddubsw	%ymm14, %ymm5, %ymm5
	vpsrlw	$8, %ymm10, %ymm12
	vpand	%ymm2, %ymm5, %ymm13
	vpor	%ymm12, %ymm13, %ymm12
	vpshufb	%ymm12, %ymm11, %ymm14
	vpshufb	%ymm12, %ymm1, %ymm12
	vmovdqa	%ymm12, 416(%rsp)
	vpmaddubsw	%ymm0, %ymm10, %ymm10
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpsrlw	$8, %ymm10, %ymm12
	vpand	%ymm2, %ymm5, %ymm13
	vpor	%ymm12, %ymm13, %ymm12
	vpshufb	%ymm12, %ymm11, %ymm11
	vmovdqa	%ymm11, 448(%rsp)
	vpshufb	%ymm12, %ymm1, %ymm11
	vmovdqa	%ymm11, 480(%rsp)
	vpmaddubsw	%ymm4, %ymm10, %ymm10
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpsrlw	$8, %ymm10, %ymm10
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm5, %ymm10, %ymm5
	vpshufb	%ymm5, %ymm1, %ymm1
.Lone_4_1_qall_tmp7092:
	vmovdqa	%ymm1, 512(%rsp)
	vmovdqa	736(%rsp), %ymm5
	vmovdqa	704(%rsp), %ymm1
.Lone_4_1_qall_tmp7093:
	cmpq	$2, %r11
.Lone_4_1_qall_tmp7094:
	jb	.Lone_4_1_qall_BB63_15
.Lone_4_1_qall_tmp7095:
	vmovdqa	736(%rsp), %ymm1
.Lone_4_1_qall_tmp7096:
	vpmaddubsw	%ymm0, %ymm1, %ymm5
.Lone_4_1_qall_tmp7097:
	vmovdqa	704(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm1
.Lone_4_1_qall_tmp7098:
.Lone_4_1_qall_BB63_15:
	vmovdqa	%ymm1, 544(%rsp)
	vmovdqa	%ymm5, 576(%rsp)
	vmovdqa	(%rsp), %ymm1
	vpsrlw	$8, %ymm1, %ymm5
	vpand	32(%rsp), %ymm2, %ymm10
	vpor	%ymm5, %ymm10, %ymm5
	vpshufb	%ymm5, %ymm9, %ymm1
.Lone_4_1_qall_tmp7099:
	vmovdqa	%ymm1, 32(%rsp)
.Lone_4_1_qall_tmp7100:
	vmovdqu	-896(%r10), %xmm5
	vinserti128	$1, -864(%r10), %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm5, %ymm10
	vmovdqa	%ymm6, %ymm1
.Lone_4_1_qall_tmp7101:
	vpmaddubsw	%ymm6, %ymm5, %ymm5
	vpsrlw	$8, %ymm10, %ymm11
	vpand	%ymm2, %ymm5, %ymm12
	vpor	%ymm11, %ymm12, %ymm12
	vmovdqa	.Lone_4_1_qall_CPI63_6(%rip), %ymm9
	vpshufb	%ymm12, %ymm9, %ymm11
	vpaddb	%ymm3, %ymm11, %ymm3
	vmovdqa	%ymm3, (%rsp)
.Lone_4_1_qall_tmp7102:
	vmovdqa	.Lone_4_1_qall_CPI63_7(%rip), %ymm11
	vpshufb	%ymm12, %ymm11, %ymm3
	vpaddb	%ymm3, %ymm15, %ymm15
	vpmaddubsw	%ymm0, %ymm10, %ymm3
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpsrlw	$8, %ymm3, %ymm10
	vpand	%ymm2, %ymm5, %ymm12
	vpor	%ymm10, %ymm12, %ymm10
	vpshufb	%ymm10, %ymm9, %ymm12
	vpaddb	192(%rsp), %ymm12, %ymm6
	vmovdqa	%ymm6, 192(%rsp)
	vpshufb	%ymm10, %ymm11, %ymm10
	vpaddb	%ymm8, %ymm10, %ymm6
	vmovdqa	%ymm6, 384(%rsp)
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpsrlw	$8, %ymm3, %ymm3
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm3, %ymm5, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	%ymm7, %ymm3, %ymm3
	vmovdqa	%ymm3, 352(%rsp)
	vmovdqu	-880(%r10), %xmm3
	vinserti128	$1, -848(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm5
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm7
	vpand	%ymm2, %ymm3, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm9, %ymm8
	vpaddb	160(%rsp), %ymm8, %ymm6
	vmovdqa	%ymm6, 160(%rsp)
	vpshufb	%ymm7, %ymm11, %ymm6
	vpaddb	320(%rsp), %ymm6, %ymm10
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm6
	vpand	%ymm2, %ymm3, %ymm7
	vpor	%ymm6, %ymm7, %ymm6
	vpshufb	%ymm6, %ymm9, %ymm7
	vpaddb	64(%rsp), %ymm7, %ymm12
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	96(%rsp), %ymm6, %ymm13
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm5
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm5, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	128(%rsp), %ymm3, %ymm3
	vmovdqa	%ymm3, 128(%rsp)
	vmovdqu	-832(%r10), %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm5
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm6
	vpand	%ymm2, %ymm3, %ymm7
	vpor	%ymm6, %ymm7, %ymm6
	vpshufb	%ymm6, %ymm9, %ymm7
	vpaddb	%ymm7, %ymm14, %ymm14
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	416(%rsp), %ymm6, %ymm6
	vmovdqa	%ymm6, 96(%rsp)
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm6
	vpand	%ymm2, %ymm3, %ymm7
	vpor	%ymm6, %ymm7, %ymm6
	vpshufb	%ymm6, %ymm9, %ymm7
	vpaddb	448(%rsp), %ymm7, %ymm7
	vmovdqa	%ymm7, 64(%rsp)
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	480(%rsp), %ymm6, %ymm6
	vmovdqa	%ymm6, 320(%rsp)
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm5
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm5, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	512(%rsp), %ymm3, %ymm3
.Lone_4_1_qall_tmp7103:
	vmovdqa	%ymm3, 1024(%rsp)
	vmovdqa	.Lone_4_1_qall_CPI63_8(%rip), %ymm5
	testb	$1, %r11b
.Lone_4_1_qall_tmp7104:
	je	.Lone_4_1_qall_BB63_17
.Lone_4_1_qall_tmp7105:
	vmovdqa	.Lone_4_1_qall_CPI63_9(%rip), %ymm5
.Lone_4_1_qall_tmp7106:
.Lone_4_1_qall_BB63_17:
	vmovdqa	288(%rsp), %ymm3
	vpsrlw	$8, %ymm3, %ymm3
	vpand	256(%rsp), %ymm2, %ymm6
	vpor	%ymm3, %ymm6, %ymm3
	vmovdqa	224(%rsp), %ymm6
	vpshufb	%ymm3, %ymm6, %ymm3
	vpaddb	32(%rsp), %ymm3, %ymm3
.Lone_4_1_qall_tmp7107:
	vmovdqa	%ymm3, 288(%rsp)
.Lone_4_1_qall_tmp7108:
	vmovdqu	-480(%r10), %xmm3
.Lone_4_1_qall_tmp7109:
	vinserti128	$1, -448(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm6
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm7
	vpand	%ymm2, %ymm3, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vmovdqa	.Lone_4_1_qall_CPI63_8(%rip), %ymm9
	vpshufb	%ymm7, %ymm9, %ymm8
	vpaddb	(%rsp), %ymm8, %ymm8
.Lone_4_1_qall_tmp7110:
	vmovdqa	%ymm8, 256(%rsp)
.Lone_4_1_qall_tmp7111:
	vmovdqa	.Lone_4_1_qall_CPI63_9(%rip), %ymm11
	vpshufb	%ymm7, %ymm11, %ymm7
	vpaddb	%ymm7, %ymm15, %ymm7
.Lone_4_1_qall_tmp7112:
	vmovdqa	%ymm7, 224(%rsp)
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm7
.Lone_4_1_qall_tmp7113:
	vpand	%ymm2, %ymm3, %ymm8
.Lone_4_1_qall_tmp7114:
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm9, %ymm8
	vpaddb	192(%rsp), %ymm8, %ymm15
.Lone_4_1_qall_tmp7115:
	vpshufb	%ymm7, %ymm11, %ymm7
	vpaddb	384(%rsp), %ymm7, %ymm7
.Lone_4_1_qall_tmp7116:
	vmovdqa	%ymm7, 32(%rsp)
.Lone_4_1_qall_tmp7117:
	vpmaddubsw	%ymm4, %ymm6, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm6, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	352(%rsp), %ymm3, %ymm3
.Lone_4_1_qall_tmp7118:
	vmovdqa	%ymm3, (%rsp)
	vmovdqu	-464(%r10), %xmm3
.Lone_4_1_qall_tmp7119:
	vinserti128	$1, -432(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm7
.Lone_4_1_qall_tmp7120:
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm7, %ymm8
	vpand	%ymm2, %ymm3, %ymm6
	vpor	%ymm6, %ymm8, %ymm6
	vpshufb	%ymm6, %ymm9, %ymm8
	vpaddb	160(%rsp), %ymm8, %ymm8
.Lone_4_1_qall_tmp7121:
	vmovdqa	%ymm8, 512(%rsp)
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	%ymm6, %ymm10, %ymm10
.Lone_4_1_qall_tmp7122:
	vpmaddubsw	%ymm0, %ymm7, %ymm6
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm7
	vpand	%ymm2, %ymm3, %ymm8
.Lone_4_1_qall_tmp7123:
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm9, %ymm8
	vpaddb	%ymm12, %ymm8, %ymm8
.Lone_4_1_qall_tmp7124:
	vmovdqa	%ymm8, 480(%rsp)
	vpshufb	%ymm7, %ymm11, %ymm7
	vpaddb	%ymm7, %ymm13, %ymm7
.Lone_4_1_qall_tmp7125:
	vmovdqa	%ymm7, 448(%rsp)
	vpmaddubsw	%ymm4, %ymm6, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm6, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	128(%rsp), %ymm3, %ymm3
.Lone_4_1_qall_tmp7126:
	vmovdqa	%ymm3, 416(%rsp)
	vmovdqu	-416(%r10), %ymm3
.Lone_4_1_qall_tmp7127:
	vpmaddubsw	%ymm0, %ymm3, %ymm6
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm7
.Lone_4_1_qall_tmp7128:
	vpand	%ymm2, %ymm3, %ymm8
.Lone_4_1_qall_tmp7129:
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm9, %ymm8
	vpaddb	%ymm8, %ymm14, %ymm8
.Lone_4_1_qall_tmp7130:
	vmovdqa	%ymm8, 192(%rsp)
	vpshufb	%ymm7, %ymm11, %ymm7
	vpaddb	96(%rsp), %ymm7, %ymm7
.Lone_4_1_qall_tmp7131:
	vmovdqa	%ymm7, 384(%rsp)
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm7
.Lone_4_1_qall_tmp7132:
	vpand	%ymm2, %ymm3, %ymm8
.Lone_4_1_qall_tmp7133:
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm9, %ymm8
	vpaddb	64(%rsp), %ymm8, %ymm8
.Lone_4_1_qall_tmp7134:
	vmovdqa	%ymm8, 352(%rsp)
	vpshufb	%ymm7, %ymm11, %ymm7
	vpaddb	320(%rsp), %ymm7, %ymm7
.Lone_4_1_qall_tmp7135:
	vmovdqa	%ymm7, 160(%rsp)
	vpmaddubsw	%ymm4, %ymm6, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm6, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	1024(%rsp), %ymm3, %ymm3
.Lone_4_1_qall_tmp7136:
	vmovdqa	%ymm3, 128(%rsp)
	vmovdqa	672(%rsp), %ymm7
	vmovdqa	640(%rsp), %ymm8
.Lone_4_1_qall_tmp7137:
	cmpq	$2, %r11
.Lone_4_1_qall_tmp7138:
	jb	.Lone_4_1_qall_BB63_19
.Lone_4_1_qall_tmp7139:
	vmovdqa	%ymm1, %ymm3
	vmovdqa	672(%rsp), %ymm1
.Lone_4_1_qall_tmp7140:
	vpmaddubsw	%ymm0, %ymm1, %ymm7
.Lone_4_1_qall_tmp7141:
	vmovdqa	640(%rsp), %ymm1
	vpmaddubsw	%ymm0, %ymm1, %ymm8
.Lone_4_1_qall_tmp7142:
	vmovdqa	%ymm3, %ymm1
.Lone_4_1_qall_tmp7143:
.Lone_4_1_qall_BB63_19:
	vmovdqa	576(%rsp), %ymm3
	vpsrlw	$8, %ymm3, %ymm3
	vpand	544(%rsp), %ymm2, %ymm6
	vpor	%ymm3, %ymm6, %ymm3
	vpshufb	%ymm3, %ymm5, %ymm3
	vpaddb	288(%rsp), %ymm3, %ymm3
.Lone_4_1_qall_tmp7144:
	vmovdqa	%ymm3, 96(%rsp)
	vmovdqu	-64(%r10), %xmm3
.Lone_4_1_qall_tmp7145:
	vinserti128	$1, -32(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm5
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm6
	vpand	%ymm2, %ymm3, %ymm13
	vpor	%ymm6, %ymm13, %ymm6
	vmovdqa	.Lone_4_1_qall_CPI63_10(%rip), %ymm14
	vpshufb	%ymm6, %ymm14, %ymm13
	vpaddb	256(%rsp), %ymm13, %ymm9
.Lone_4_1_qall_tmp7146:
	vmovdqa	%ymm9, 64(%rsp)
	vmovdqa	.Lone_4_1_qall_CPI63_11(%rip), %ymm12
	vpshufb	%ymm6, %ymm12, %ymm6
	vpaddb	224(%rsp), %ymm6, %ymm6
.Lone_4_1_qall_tmp7147:
	vmovdqa	%ymm6, 224(%rsp)
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm6
.Lone_4_1_qall_tmp7148:
	vpand	%ymm2, %ymm3, %ymm9
.Lone_4_1_qall_tmp7149:
	vpor	%ymm6, %ymm9, %ymm6
	vpshufb	%ymm6, %ymm14, %ymm9
	vpaddb	%ymm15, %ymm9, %ymm9
.Lone_4_1_qall_tmp7150:
	vmovdqa	%ymm9, 288(%rsp)
	vpshufb	%ymm6, %ymm12, %ymm6
	vpaddb	32(%rsp), %ymm6, %ymm6
.Lone_4_1_qall_tmp7151:
	vmovdqa	%ymm6, 544(%rsp)
.Lone_4_1_qall_tmp7152:
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm5
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm5, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm12, %ymm3
	vpaddb	(%rsp), %ymm3, %ymm3
.Lone_4_1_qall_tmp7153:
	vmovdqa	%ymm3, 576(%rsp)
.Lone_4_1_qall_tmp7154:
	vmovdqu	-48(%r10), %xmm3
.Lone_4_1_qall_tmp7155:
	vinserti128	$1, -16(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm6
.Lone_4_1_qall_tmp7156:
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm5
	vpand	%ymm2, %ymm3, %ymm9
.Lone_4_1_qall_tmp7157:
	vpor	%ymm5, %ymm9, %ymm5
	vpshufb	%ymm5, %ymm14, %ymm9
	vpaddb	512(%rsp), %ymm9, %ymm11
.Lone_4_1_qall_tmp7158:
	vpshufb	%ymm5, %ymm12, %ymm5
	vpaddb	%ymm5, %ymm10, %ymm5
.Lone_4_1_qall_tmp7159:
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm9
	vpand	%ymm2, %ymm3, %ymm10
	vpor	%ymm9, %ymm10, %ymm9
	vpshufb	%ymm9, %ymm14, %ymm10
	vpaddb	480(%rsp), %ymm10, %ymm10
.Lone_4_1_qall_tmp7160:
	vmovdqa	%ymm10, (%rsp)
	vpshufb	%ymm9, %ymm12, %ymm9
	vpaddb	448(%rsp), %ymm9, %ymm9
.Lone_4_1_qall_tmp7161:
	vmovdqa	%ymm9, 32(%rsp)
	vpmaddubsw	%ymm4, %ymm6, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm6, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm12, %ymm3
	vpaddb	416(%rsp), %ymm3, %ymm3
.Lone_4_1_qall_tmp7162:
	vmovdqa	%ymm3, 256(%rsp)
	vmovdqu	(%r10), %ymm3
.Lone_4_1_qall_tmp7163:
	vpmaddubsw	%ymm0, %ymm3, %ymm10
.Lone_4_1_qall_tmp7164:
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm10, %ymm6
	vpand	%ymm2, %ymm3, %ymm9
.Lone_4_1_qall_tmp7165:
	vpor	%ymm6, %ymm9, %ymm9
	vpshufb	%ymm9, %ymm14, %ymm6
	vpaddb	192(%rsp), %ymm6, %ymm6
.Lone_4_1_qall_tmp7166:
	vpshufb	%ymm9, %ymm12, %ymm9
	vpaddb	384(%rsp), %ymm9, %ymm9
.Lone_4_1_qall_tmp7167:
	vpmaddubsw	%ymm0, %ymm10, %ymm13
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm13, %ymm10
	vpand	%ymm2, %ymm3, %ymm15
	vpor	%ymm10, %ymm15, %ymm15
	vpshufb	%ymm15, %ymm14, %ymm10
	vpaddb	352(%rsp), %ymm10, %ymm10
.Lone_4_1_qall_tmp7168:
	vpshufb	%ymm15, %ymm12, %ymm15
	vpaddb	160(%rsp), %ymm15, %ymm15
.Lone_4_1_qall_tmp7169:
	vpmaddubsw	%ymm4, %ymm13, %ymm13
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm13, %ymm13
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm3, %ymm13, %ymm3
	vpshufb	%ymm3, %ymm12, %ymm3
	vpaddb	128(%rsp), %ymm3, %ymm13
.Lone_4_1_qall_tmp7170:
	testb	$1, %r11b
.Lone_4_1_qall_tmp7171:
	je	.Lone_4_1_qall_BB63_21
.Lone_4_1_qall_tmp7172:
	vmovdqa	.Lone_4_1_qall_CPI63_11(%rip), %ymm14
	jmp	.Lone_4_1_qall_BB63_21
.Lone_4_1_qall_tmp7173:
.Lone_4_1_qall_BB63_23:
	movq	%rbp, %rsp
	popq	%rbp
	jmp	.Lone_4_1_qall_BB63_2
.Lone_4_1_qall_tmp7174:
.Lone_4_1_qall_BB63_1:
	vpxor	%xmm1, %xmm1, %xmm1
.Lone_4_1_qall_tmp7175:
	vxorps	%xmm5, %xmm5, %xmm5
.Lone_4_1_qall_tmp7176:
.Lone_4_1_qall_BB63_2:
	vinserti128	$1, %xmm5, %ymm1, %ymm0
	vmovdqu	%ymm0, (%rcx)
	vperm2i128	$49, %ymm5, %ymm1, %ymm0
	vmovdqu	%ymm0, 32(%rcx)
.Lone_4_1_qall_tmp7177:
	vzeroupper
.Lone_4_1_qall_tmp7178:
	retq
.Lone_4_1_qall_tmp7179:
.Lone_4_1_qall_func_end63:
	.p2align 5
.Lone_4_1_qall_CPI63_0:
	.byte	9
	.byte	0
	.p2align 5
.Lone_4_1_qall_CPI63_1:
	.byte	0
	.byte	9
	.p2align 5
.Lone_4_1_qall_CPI63_10:
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qall_CPI63_11:
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qall_CPI63_12:
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.p2align 5
.Lone_4_1_qall_CPI63_14:
	.long	0xcb400000
	.p2align 5
.Lone_4_1_qall_CPI63_15:
	.short	1
	.p2align 5
.Lone_4_1_qall_CPI63_2:
	.byte	0
	.byte	255
	.p2align 5
.Lone_4_1_qall_CPI63_3:
	.byte	0
	.byte	0
	.byte	0
	.byte	27
	.byte	27
	.byte	27
	.byte	54
	.byte	54
	.byte	54
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	27
	.byte	27
	.byte	27
	.byte	54
	.byte	54
	.byte	54
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qall_CPI63_4:
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qall_CPI63_5:
	.byte	3
	.byte	0
	.p2align 5
.Lone_4_1_qall_CPI63_6:
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	9
	.byte	9
	.byte	18
	.byte	18
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	9
	.byte	9
	.byte	18
	.byte	18
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qall_CPI63_7:
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qall_CPI63_8:
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	3
	.byte	3
	.byte	6
	.byte	6
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	3
	.byte	3
	.byte	6
	.byte	6
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qall_CPI63_9:
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 6
	.globl one_4_1_qn1
one_4_1_qn1:
.Lone_4_1_qn1_func_begin63:
	testq	%rsi, %rsi
.Lone_4_1_qn1_tmp6856:
	jle	.Lone_4_1_qn1_BB63_1
.Lone_4_1_qn1_tmp6857:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$1184, %rsp
	leaq	1376(%rdi), %rax
	vxorps	%xmm3, %xmm3, %xmm3
	vpbroadcastw	.Lone_4_1_qn1_CPI63_0(%rip), %ymm0
	vpbroadcastw	.Lone_4_1_qn1_CPI63_1(%rip), %ymm1
	vpbroadcastw	.Lone_4_1_qn1_CPI63_2(%rip), %ymm2
	xorl	%r8d, %r8d
	vpbroadcastw	.Lone_4_1_qn1_CPI63_5(%rip), %ymm4
	vxorps	%xmm7, %xmm7, %xmm7
	vmovdqa	%ymm1, 1024(%rsp)
	jmp	.Lone_4_1_qn1_BB63_4
.Lone_4_1_qn1_tmp6858:
.Lone_4_1_qn1_tmp6859:
	.p2align	4
.Lone_4_1_qn1_BB63_22:
	vmovaps	960(%rsp), %ymm5
.Lone_4_1_qn1_tmp6860:
	vfmadd213ps	992(%rsp), %ymm7, %ymm5
.Lone_4_1_qn1_tmp6861:
	vmovaps	928(%rsp), %ymm6
	vfmadd213ps	896(%rsp), %ymm3, %ymm6
.Lone_4_1_qn1_tmp6862:
	addq	$1, %r8
.Lone_4_1_qn1_tmp6863:
	addq	$1728, %rax
	addq	$256, %rdx
	vmovaps	%ymm5, %ymm3
	vmovaps	%ymm6, %ymm7
.Lone_4_1_qn1_tmp6864:
	cmpq	%rsi, %r8
.Lone_4_1_qn1_tmp6865:
	je	.Lone_4_1_qn1_BB63_23
.Lone_4_1_qn1_tmp6866:
.Lone_4_1_qn1_BB63_4:
	vmovaps	%ymm7, 896(%rsp)
.Lone_4_1_qn1_tmp6867:
	vmovaps	%ymm3, 992(%rsp)
.Lone_4_1_qn1_tmp6868:
	imulq	$1728, %r8, %r9
.Lone_4_1_qn1_tmp6869:
	vmovsd	16(%rdi,%r9), %xmm3
	vmovsd	(%rdi,%r9), %xmm5
	vmovlhps	%xmm3, %xmm5, %xmm3
	vcvtph2ps	%xmm3, %ymm3
.Lone_4_1_qn1_tmp6870:
	vmovaps	%ymm3, 960(%rsp)
.Lone_4_1_qn1_tmp6871:
	vmovsd	24(%rdi,%r9), %xmm3
	vmovsd	8(%rdi,%r9), %xmm5
	vmovlhps	%xmm3, %xmm5, %xmm3
	vcvtph2ps	%xmm3, %ymm3
.Lone_4_1_qn1_tmp6872:
	vmovaps	%ymm3, 928(%rsp)
.Lone_4_1_qn1_tmp6873:
	vmovdqu	32(%rdi,%r9), %ymm3
	vmovdqu	448(%rdi,%r9), %ymm5
	vpmaddubsw	%ymm0, %ymm3, %ymm6
	vmovdqa	%ymm6, 864(%rsp)
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vmovdqa	%ymm3, 832(%rsp)
	vpmaddubsw	%ymm0, %ymm5, %ymm3
	vmovdqa	%ymm3, 800(%rsp)
	vpmaddubsw	%ymm1, %ymm5, %ymm3
	vmovdqa	%ymm3, 768(%rsp)
	vmovdqu	864(%rdi,%r9), %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm5
	vmovdqa	%ymm5, 736(%rsp)
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vmovdqa	%ymm3, 704(%rsp)
	vmovdqu	1280(%rdi,%r9), %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm5
	vmovdqa	%ymm5, 672(%rsp)
	vpmaddubsw	%ymm1, %ymm3, %ymm3
.Lone_4_1_qn1_tmp6874:
	vmovdqa	%ymm3, 640(%rsp)
	movq	%rdx, %r9
.Lone_4_1_qn1_tmp6875:
	movq	%rax, %r10
	vxorps	%xmm7, %xmm7, %xmm7
	vpxor	%xmm3, %xmm3, %xmm3
	xorl	%r11d, %r11d
	jmp	.Lone_4_1_qn1_BB63_5
.Lone_4_1_qn1_tmp6876:
	.p2align	4
.Lone_4_1_qn1_BB63_21:
	vpsrlw	$8, %ymm7, %ymm7
.Lone_4_1_qn1_tmp6877:
	vpand	.Lone_4_1_qn1_CPI63_12(%rip), %ymm8, %ymm8
.Lone_4_1_qn1_tmp6878:
	vpor	%ymm7, %ymm8, %ymm7
.Lone_4_1_qn1_tmp6879:
	vpshufb	%ymm7, %ymm12, %ymm5
.Lone_4_1_qn1_tmp6880:
	vpaddb	64(%rsp), %ymm5, %ymm8
.Lone_4_1_qn1_tmp6881:
	vpunpcklwd	%ymm15, %ymm11, %ymm5
.Lone_4_1_qn1_tmp6882:
	vpunpckhwd	%ymm15, %ymm11, %ymm11
.Lone_4_1_qn1_tmp6883:
	vpunpcklwd	%ymm10, %ymm3, %ymm12
.Lone_4_1_qn1_tmp6884:
	vpunpckhwd	%ymm10, %ymm3, %ymm15
.Lone_4_1_qn1_tmp6885:
	vpunpcklwd	%ymm8, %ymm13, %ymm7
.Lone_4_1_qn1_tmp6886:
	vpunpckhwd	%ymm8, %ymm13, %ymm8
.Lone_4_1_qn1_tmp6887:
	vpbroadcastd	(%r9), %ymm3
.Lone_4_1_qn1_tmp6888:
	vmovdqa	32(%rsp), %ymm1
	vpmaddubsw	%ymm3, %ymm1, %ymm10
.Lone_4_1_qn1_tmp6889:
	vpmaddubsw	%ymm3, %ymm9, %ymm3
.Lone_4_1_qn1_tmp6890:
	vpbroadcastw	.Lone_4_1_qn1_CPI63_15(%rip), %ymm1
	vpmaddwd	%ymm1, %ymm10, %ymm9
.Lone_4_1_qn1_tmp6891:
	vpmaddwd	%ymm1, %ymm3, %ymm3
	vpbroadcastd	32(%r9), %ymm10
.Lone_4_1_qn1_tmp6892:
	vpaddd	%ymm10, %ymm9, %ymm9
.Lone_4_1_qn1_tmp6893:
	vpaddd	%ymm3, %ymm10, %ymm3
.Lone_4_1_qn1_tmp6894:
	vpbroadcastd	4(%r9), %ymm10
	vmovdqa	192(%rsp), %ymm13
.Lone_4_1_qn1_tmp6895:
	vpmaddubsw	%ymm10, %ymm13, %ymm13
	vpmaddubsw	%ymm10, %ymm6, %ymm6
.Lone_4_1_qn1_tmp6896:
.Lone_4_1_qn1_tmp6897:
	vpmaddwd	%ymm1, %ymm13, %ymm10
	vpaddd	%ymm9, %ymm10, %ymm9
.Lone_4_1_qn1_tmp6898:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qn1_tmp6899:
	vpaddd	%ymm3, %ymm6, %ymm3
.Lone_4_1_qn1_tmp6900:
	vpbroadcastd	8(%r9), %ymm6
	vmovdqa	224(%rsp), %ymm10
	vpmaddubsw	%ymm6, %ymm10, %ymm10
	vpmaddubsw	%ymm6, %ymm14, %ymm6
.Lone_4_1_qn1_tmp6901:
.Lone_4_1_qn1_tmp6902:
	vpmaddwd	%ymm1, %ymm10, %ymm10
	vpaddd	%ymm9, %ymm10, %ymm9
.Lone_4_1_qn1_tmp6903:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qn1_tmp6904:
	vpaddd	%ymm3, %ymm6, %ymm3
.Lone_4_1_qn1_tmp6905:
	vpbroadcastd	12(%r9), %ymm6
	vmovdqa	576(%rsp), %ymm10
	vpmaddubsw	%ymm6, %ymm10, %ymm10
	vmovdqa	(%rsp), %ymm13
	vpmaddubsw	%ymm6, %ymm13, %ymm6
.Lone_4_1_qn1_tmp6906:
.Lone_4_1_qn1_tmp6907:
	vpmaddwd	%ymm1, %ymm10, %ymm10
	vpaddd	%ymm9, %ymm10, %ymm9
.Lone_4_1_qn1_tmp6908:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qn1_tmp6909:
	vpaddd	%ymm3, %ymm6, %ymm3
.Lone_4_1_qn1_tmp6910:
	vpbroadcastd	16(%r9), %ymm6
	vmovdqa	608(%rsp), %ymm10
	vpmaddubsw	%ymm6, %ymm10, %ymm10
	vmovdqa	160(%rsp), %ymm13
	vpmaddubsw	%ymm6, %ymm13, %ymm6
.Lone_4_1_qn1_tmp6911:
.Lone_4_1_qn1_tmp6912:
	vpmaddwd	%ymm1, %ymm10, %ymm10
	vpaddd	%ymm9, %ymm10, %ymm9
.Lone_4_1_qn1_tmp6913:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qn1_tmp6914:
	vpaddd	%ymm3, %ymm6, %ymm3
.Lone_4_1_qn1_tmp6915:
	vpbroadcastd	20(%r9), %ymm6
	vpmaddubsw	%ymm6, %ymm5, %ymm5
.Lone_4_1_qn1_tmp6916:
	vpmaddubsw	%ymm6, %ymm11, %ymm6
.Lone_4_1_qn1_tmp6917:
.Lone_4_1_qn1_tmp6918:
	vpmaddwd	%ymm1, %ymm5, %ymm5
	vpaddd	%ymm5, %ymm9, %ymm5
.Lone_4_1_qn1_tmp6919:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qn1_tmp6920:
	vpaddd	%ymm3, %ymm6, %ymm3
.Lone_4_1_qn1_tmp6921:
	vpbroadcastd	24(%r9), %ymm6
	vpmaddubsw	%ymm6, %ymm12, %ymm9
	vpmaddubsw	%ymm6, %ymm15, %ymm6
.Lone_4_1_qn1_tmp6922:
.Lone_4_1_qn1_tmp6923:
	vpmaddwd	%ymm1, %ymm9, %ymm9
	vpaddd	%ymm5, %ymm9, %ymm5
.Lone_4_1_qn1_tmp6924:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qn1_tmp6925:
	vpaddd	%ymm3, %ymm6, %ymm3
.Lone_4_1_qn1_tmp6926:
	vpbroadcastd	28(%r9), %ymm6
	vpmaddubsw	%ymm6, %ymm7, %ymm7
.Lone_4_1_qn1_tmp6927:
	vpmaddubsw	%ymm6, %ymm8, %ymm6
.Lone_4_1_qn1_tmp6928:
.Lone_4_1_qn1_tmp6929:
	vpmaddwd	%ymm1, %ymm7, %ymm7
	vpaddd	%ymm5, %ymm7, %ymm5
.Lone_4_1_qn1_tmp6930:
	vpmaddwd	%ymm1, %ymm6, %ymm6
.Lone_4_1_qn1_tmp6931:
	vpaddd	%ymm3, %ymm6, %ymm3
.Lone_4_1_qn1_tmp6932:
.Lone_4_1_qn1_tmp6933:
	vbroadcastss	60(%r9), %ymm6
.Lone_4_1_qn1_tmp6934:
	vbroadcastss	.Lone_4_1_qn1_CPI63_14(%rip), %ymm1
.Lone_4_1_qn1_tmp6935:
	vaddps	%ymm1, %ymm5, %ymm5
.Lone_4_1_qn1_tmp6936:
	vmovaps	1088(%rsp), %ymm7
	vfmadd231ps	%ymm5, %ymm6, %ymm7
.Lone_4_1_qn1_tmp6937:
.Lone_4_1_qn1_tmp6938:
	vaddps	%ymm1, %ymm3, %ymm3
.Lone_4_1_qn1_tmp6939:
	vmovaps	1120(%rsp), %ymm1
	vfmadd231ps	%ymm3, %ymm6, %ymm1
.Lone_4_1_qn1_tmp6940:
	vmovaps	%ymm1, %ymm3
.Lone_4_1_qn1_tmp6941:
	addq	$1, %r11
.Lone_4_1_qn1_tmp6942:
	addq	$96, %r10
	addq	$64, %r9
	cmpq	$4, %r11
	vmovdqa	1024(%rsp), %ymm1
.Lone_4_1_qn1_tmp6943:
	je	.Lone_4_1_qn1_BB63_22
.Lone_4_1_qn1_tmp6944:
.Lone_4_1_qn1_BB63_5:
	vmovdqa	%ymm3, 1120(%rsp)
.Lone_4_1_qn1_tmp6945:
	vmovdqa	832(%rsp), %ymm3
	vmovdqa	864(%rsp), %ymm5
.Lone_4_1_qn1_tmp6946:
	cmpq	$2, %r11
.Lone_4_1_qn1_tmp6947:
	jb	.Lone_4_1_qn1_BB63_7
.Lone_4_1_qn1_tmp6948:
	vmovdqa	864(%rsp), %ymm3
.Lone_4_1_qn1_tmp6949:
	vpmaddubsw	%ymm0, %ymm3, %ymm5
.Lone_4_1_qn1_tmp6950:
	vmovdqa	832(%rsp), %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm3
.Lone_4_1_qn1_tmp6951:
.Lone_4_1_qn1_BB63_7:
	vmovdqa	%ymm5, 128(%rsp)
.Lone_4_1_qn1_tmp6952:
	vmovdqa	%ymm3, (%rsp)
.Lone_4_1_qn1_tmp6953:
	vmovdqa	.Lone_4_1_qn1_CPI63_3(%rip), %ymm9
	testb	$1, %r11b
	je	.Lone_4_1_qn1_BB63_9
.Lone_4_1_qn1_tmp6954:
	vmovdqa	.Lone_4_1_qn1_CPI63_4(%rip), %ymm9
.Lone_4_1_qn1_tmp6955:
.Lone_4_1_qn1_BB63_9:
	vmovdqa	800(%rsp), %ymm5
	vmovdqa	768(%rsp), %ymm3
.Lone_4_1_qn1_tmp6956:
	cmpq	$2, %r11
.Lone_4_1_qn1_tmp6957:
	jb	.Lone_4_1_qn1_BB63_11
.Lone_4_1_qn1_tmp6958:
	vmovdqa	800(%rsp), %ymm3
.Lone_4_1_qn1_tmp6959:
	vpmaddubsw	%ymm0, %ymm3, %ymm5
.Lone_4_1_qn1_tmp6960:
	vmovdqa	768(%rsp), %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm3
.Lone_4_1_qn1_tmp6961:
.Lone_4_1_qn1_BB63_11:
	vmovdqa	%ymm3, 192(%rsp)
.Lone_4_1_qn1_tmp6962:
	vmovdqa	%ymm5, 224(%rsp)
.Lone_4_1_qn1_tmp6963:
	vmovaps	%ymm7, 1088(%rsp)
.Lone_4_1_qn1_tmp6964:
	vmovaps	.Lone_4_1_qn1_CPI63_6(%rip), %ymm3
	testb	$1, %r11b
.Lone_4_1_qn1_tmp6965:
	je	.Lone_4_1_qn1_BB63_13
.Lone_4_1_qn1_tmp6966:
	vmovaps	.Lone_4_1_qn1_CPI63_7(%rip), %ymm3
.Lone_4_1_qn1_tmp6967:
.Lone_4_1_qn1_BB63_13:
	vmovaps	%ymm3, 160(%rsp)
	vmovdqu	-1312(%r10), %xmm3
	vmovdqu	-1296(%r10), %xmm6
	vinserti128	$1, -1280(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm7
	vpmaddubsw	%ymm1, %ymm3, %ymm8
	vpsrlw	$8, %ymm7, %ymm3
	vpand	%ymm2, %ymm8, %ymm10
	vpor	%ymm3, %ymm10, %ymm10
	vmovdqa	.Lone_4_1_qn1_CPI63_3(%rip), %ymm11
	vpshufb	%ymm10, %ymm11, %ymm3
	vmovdqa	.Lone_4_1_qn1_CPI63_4(%rip), %ymm14
	vpshufb	%ymm10, %ymm14, %ymm15
	vpmaddubsw	%ymm0, %ymm7, %ymm7
	vpmaddubsw	%ymm0, %ymm8, %ymm10
	vpsrlw	$8, %ymm7, %ymm8
	vpand	%ymm2, %ymm10, %ymm12
	vpor	%ymm8, %ymm12, %ymm8
	vpshufb	%ymm8, %ymm11, %ymm5
	vmovdqa	%ymm5, 96(%rsp)
	vpshufb	%ymm8, %ymm14, %ymm8
	vpmaddubsw	%ymm4, %ymm7, %ymm7
	vpmaddubsw	%ymm4, %ymm10, %ymm10
	vpsrlw	$8, %ymm7, %ymm7
	vpand	%ymm2, %ymm10, %ymm10
	vpor	%ymm7, %ymm10, %ymm7
	vpshufb	%ymm7, %ymm14, %ymm7
	vinserti128	$1, -1264(%r10), %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm6, %ymm12
	vpmaddubsw	%ymm1, %ymm6, %ymm13
	vpsrlw	$8, %ymm12, %ymm6
	vpand	%ymm2, %ymm13, %ymm10
	vpor	%ymm6, %ymm10, %ymm10
	vpshufb	%ymm10, %ymm11, %ymm6
	vpshufb	%ymm10, %ymm14, %ymm5
	vmovdqa	%ymm5, 256(%rsp)
	vpmaddubsw	%ymm0, %ymm12, %ymm12
	vpmaddubsw	%ymm0, %ymm13, %ymm13
	vpsrlw	$8, %ymm12, %ymm5
	vpand	%ymm2, %ymm13, %ymm10
	vpor	%ymm5, %ymm10, %ymm5
	vpshufb	%ymm5, %ymm11, %ymm10
	vmovdqa	%ymm10, 288(%rsp)
	vpshufb	%ymm5, %ymm14, %ymm5
	vmovdqa	%ymm5, 32(%rsp)
	vpmaddubsw	%ymm4, %ymm12, %ymm5
	vpmaddubsw	%ymm4, %ymm13, %ymm10
	vpsrlw	$8, %ymm5, %ymm5
	vpand	%ymm2, %ymm10, %ymm10
	vpor	%ymm5, %ymm10, %ymm5
	vpshufb	%ymm5, %ymm14, %ymm5
	vmovdqa	%ymm5, 64(%rsp)
	vmovdqu	-1248(%r10), %ymm5
	vpmaddubsw	%ymm0, %ymm5, %ymm10
	vpmaddubsw	%ymm1, %ymm5, %ymm5
	vpsrlw	$8, %ymm10, %ymm12
	vpand	%ymm2, %ymm5, %ymm13
	vpor	%ymm12, %ymm13, %ymm12
	vpshufb	%ymm12, %ymm11, %ymm13
	vmovdqa	%ymm13, 416(%rsp)
	vpshufb	%ymm12, %ymm14, %ymm12
	vmovdqa	%ymm12, 448(%rsp)
	vpmaddubsw	%ymm0, %ymm10, %ymm10
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpsrlw	$8, %ymm10, %ymm12
	vpand	%ymm2, %ymm5, %ymm13
	vpor	%ymm12, %ymm13, %ymm12
	vpshufb	%ymm12, %ymm11, %ymm11
	vmovdqa	%ymm11, 480(%rsp)
	vpshufb	%ymm12, %ymm14, %ymm11
	vmovdqa	%ymm11, 512(%rsp)
	vpmaddubsw	%ymm4, %ymm10, %ymm10
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpsrlw	$8, %ymm10, %ymm10
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm5, %ymm10, %ymm5
	vpshufb	%ymm5, %ymm14, %ymm5
.Lone_4_1_qn1_tmp6968:
	vmovdqa	%ymm5, 544(%rsp)
	vmovdqa	736(%rsp), %ymm10
	vmovdqa	704(%rsp), %ymm5
.Lone_4_1_qn1_tmp6969:
	cmpq	$2, %r11
.Lone_4_1_qn1_tmp6970:
	jb	.Lone_4_1_qn1_BB63_15
.Lone_4_1_qn1_tmp6971:
	vmovdqa	736(%rsp), %ymm5
.Lone_4_1_qn1_tmp6972:
	vpmaddubsw	%ymm0, %ymm5, %ymm10
.Lone_4_1_qn1_tmp6973:
	vmovdqa	704(%rsp), %ymm5
	vpmaddubsw	%ymm0, %ymm5, %ymm5
.Lone_4_1_qn1_tmp6974:
.Lone_4_1_qn1_BB63_15:
	vmovdqa	%ymm5, 576(%rsp)
	vmovdqa	%ymm10, 608(%rsp)
	vmovdqa	128(%rsp), %ymm5
	vpsrlw	$8, %ymm5, %ymm5
	vpand	(%rsp), %ymm2, %ymm10
	vpor	%ymm5, %ymm10, %ymm5
	vpshufb	%ymm5, %ymm9, %ymm5
.Lone_4_1_qn1_tmp6975:
	vmovdqa	%ymm5, (%rsp)
.Lone_4_1_qn1_tmp6976:
	vmovdqu	-896(%r10), %xmm5
.Lone_4_1_qn1_tmp6977:
	vinserti128	$1, -864(%r10), %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm5, %ymm10
	vpmaddubsw	%ymm1, %ymm5, %ymm5
	vpsrlw	$8, %ymm10, %ymm11
	vpand	%ymm2, %ymm5, %ymm12
	vpor	%ymm11, %ymm12, %ymm12
	vmovdqa	.Lone_4_1_qn1_CPI63_6(%rip), %ymm9
	vpshufb	%ymm12, %ymm9, %ymm11
	vpaddb	%ymm3, %ymm11, %ymm3
	vmovdqa	%ymm3, 128(%rsp)
.Lone_4_1_qn1_tmp6978:
	vmovdqa	.Lone_4_1_qn1_CPI63_7(%rip), %ymm11
	vpshufb	%ymm12, %ymm11, %ymm3
	vpaddb	%ymm3, %ymm15, %ymm15
	vpmaddubsw	%ymm0, %ymm10, %ymm3
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpsrlw	$8, %ymm3, %ymm10
	vpand	%ymm2, %ymm5, %ymm12
	vpor	%ymm10, %ymm12, %ymm10
	vpshufb	%ymm10, %ymm9, %ymm12
	vpaddb	96(%rsp), %ymm12, %ymm12
	vmovdqa	%ymm12, 96(%rsp)
	vpshufb	%ymm10, %ymm11, %ymm10
	vpaddb	%ymm8, %ymm10, %ymm8
	vmovdqa	%ymm8, 384(%rsp)
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpsrlw	$8, %ymm3, %ymm3
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm3, %ymm5, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	%ymm7, %ymm3, %ymm3
	vmovdqa	%ymm3, 352(%rsp)
	vmovdqu	-880(%r10), %xmm3
	vinserti128	$1, -848(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm5
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm7
	vpand	%ymm2, %ymm3, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm9, %ymm8
	vpaddb	%ymm6, %ymm8, %ymm6
	vmovdqa	%ymm6, 320(%rsp)
	vpshufb	%ymm7, %ymm11, %ymm6
	vpaddb	256(%rsp), %ymm6, %ymm10
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm6
	vpand	%ymm2, %ymm3, %ymm7
	vpor	%ymm6, %ymm7, %ymm6
	vpshufb	%ymm6, %ymm9, %ymm7
	vpaddb	288(%rsp), %ymm7, %ymm12
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	32(%rsp), %ymm6, %ymm13
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm5
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm5, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	64(%rsp), %ymm3, %ymm3
	vmovdqa	%ymm3, 64(%rsp)
	vmovdqu	-832(%r10), %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm5
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm6
	vpand	%ymm2, %ymm3, %ymm7
	vpor	%ymm6, %ymm7, %ymm6
	vpshufb	%ymm6, %ymm9, %ymm7
	vpaddb	416(%rsp), %ymm7, %ymm14
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	448(%rsp), %ymm6, %ymm6
	vmovdqa	%ymm6, 32(%rsp)
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm6
	vpand	%ymm2, %ymm3, %ymm7
	vpor	%ymm6, %ymm7, %ymm6
	vpshufb	%ymm6, %ymm9, %ymm7
	vpaddb	480(%rsp), %ymm7, %ymm7
	vmovdqa	%ymm7, 288(%rsp)
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	512(%rsp), %ymm6, %ymm6
	vmovdqa	%ymm6, 256(%rsp)
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm5
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm5, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	544(%rsp), %ymm3, %ymm3
.Lone_4_1_qn1_tmp6979:
	vmovdqa	%ymm3, 1056(%rsp)
	vmovdqa	.Lone_4_1_qn1_CPI63_8(%rip), %ymm5
	testb	$1, %r11b
.Lone_4_1_qn1_tmp6980:
	je	.Lone_4_1_qn1_BB63_17
.Lone_4_1_qn1_tmp6981:
	vmovdqa	.Lone_4_1_qn1_CPI63_9(%rip), %ymm5
.Lone_4_1_qn1_tmp6982:
.Lone_4_1_qn1_BB63_17:
	vmovdqa	224(%rsp), %ymm3
	vpsrlw	$8, %ymm3, %ymm3
	vpand	192(%rsp), %ymm2, %ymm6
	vpor	%ymm3, %ymm6, %ymm3
	vmovdqa	160(%rsp), %ymm6
	vpshufb	%ymm3, %ymm6, %ymm3
	vpaddb	(%rsp), %ymm3, %ymm3
.Lone_4_1_qn1_tmp6983:
	vmovdqa	%ymm3, 224(%rsp)
.Lone_4_1_qn1_tmp6984:
	vmovdqu	-480(%r10), %xmm3
.Lone_4_1_qn1_tmp6985:
	vinserti128	$1, -448(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm6
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm7
	vpand	%ymm2, %ymm3, %ymm8
	vpor	%ymm7, %ymm8, %ymm7
	vmovdqa	.Lone_4_1_qn1_CPI63_8(%rip), %ymm9
	vpshufb	%ymm7, %ymm9, %ymm8
	vpaddb	128(%rsp), %ymm8, %ymm8
.Lone_4_1_qn1_tmp6986:
	vmovdqa	%ymm8, 192(%rsp)
.Lone_4_1_qn1_tmp6987:
	vmovdqa	.Lone_4_1_qn1_CPI63_9(%rip), %ymm11
	vpshufb	%ymm7, %ymm11, %ymm7
	vpaddb	%ymm7, %ymm15, %ymm7
.Lone_4_1_qn1_tmp6988:
	vmovdqa	%ymm7, 160(%rsp)
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm7
.Lone_4_1_qn1_tmp6989:
	vpand	%ymm2, %ymm3, %ymm8
.Lone_4_1_qn1_tmp6990:
	vpor	%ymm7, %ymm8, %ymm7
	vpshufb	%ymm7, %ymm9, %ymm8
	vpaddb	96(%rsp), %ymm8, %ymm8
.Lone_4_1_qn1_tmp6991:
	vmovdqa	%ymm8, (%rsp)
.Lone_4_1_qn1_tmp6992:
	vpshufb	%ymm7, %ymm11, %ymm7
	vpaddb	384(%rsp), %ymm7, %ymm7
.Lone_4_1_qn1_tmp6993:
	vmovdqa	%ymm7, 128(%rsp)
	vpmaddubsw	%ymm4, %ymm6, %ymm6
	vpmaddubsw	%ymm4, %ymm3, %ymm3
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm3, %ymm3
	vpor	%ymm6, %ymm3, %ymm3
	vpshufb	%ymm3, %ymm11, %ymm3
	vpaddb	352(%rsp), %ymm3, %ymm3
.Lone_4_1_qn1_tmp6994:
	vmovdqa	%ymm3, 544(%rsp)
	vmovdqu	-464(%r10), %xmm3
.Lone_4_1_qn1_tmp6995:
	vinserti128	$1, -432(%r10), %ymm3, %ymm3
	vpmaddubsw	%ymm0, %ymm3, %ymm7
.Lone_4_1_qn1_tmp6996:
	vpmaddubsw	%ymm1, %ymm3, %ymm3
	vpsrlw	$8, %ymm7, %ymm8
.Lone_4_1_qn1_tmp6997:
	vpand	%ymm2, %ymm3, %ymm6
	vpor	%ymm6, %ymm8, %ymm6
	vpshufb	%ymm6, %ymm9, %ymm8
	vpaddb	320(%rsp), %ymm8, %ymm8
.Lone_4_1_qn1_tmp6998:
	vmovdqa	%ymm8, 512(%rsp)
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	%ymm6, %ymm10, %ymm10
.Lone_4_1_qn1_tmp6999:
	vpmaddubsw	%ymm0, %ymm7, %ymm6
	vpmaddubsw	%ymm0, %ymm3, %ymm7
	vpsrlw	$8, %ymm6, %ymm3
	vpand	%ymm2, %ymm7, %ymm8
.Lone_4_1_qn1_tmp7000:
	vpor	%ymm3, %ymm8, %ymm8
	vpshufb	%ymm8, %ymm9, %ymm3
	vpaddb	%ymm3, %ymm12, %ymm3
.Lone_4_1_qn1_tmp7001:
	vpshufb	%ymm8, %ymm11, %ymm8
	vpaddb	%ymm13, %ymm8, %ymm8
.Lone_4_1_qn1_tmp7002:
	vmovdqa	%ymm8, 480(%rsp)
	vpmaddubsw	%ymm4, %ymm6, %ymm6
	vpmaddubsw	%ymm4, %ymm7, %ymm7
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm7, %ymm7
	vpor	%ymm6, %ymm7, %ymm6
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	64(%rsp), %ymm6, %ymm6
.Lone_4_1_qn1_tmp7003:
	vmovdqa	%ymm6, 448(%rsp)
	vmovdqu	-416(%r10), %ymm6
.Lone_4_1_qn1_tmp7004:
	vpmaddubsw	%ymm0, %ymm6, %ymm7
	vpmaddubsw	%ymm1, %ymm6, %ymm6
	vpsrlw	$8, %ymm7, %ymm8
.Lone_4_1_qn1_tmp7005:
	vpand	%ymm2, %ymm6, %ymm12
	vpor	%ymm8, %ymm12, %ymm8
	vpshufb	%ymm8, %ymm9, %ymm12
	vpaddb	%ymm12, %ymm14, %ymm12
.Lone_4_1_qn1_tmp7006:
	vmovdqa	%ymm12, 416(%rsp)
	vpshufb	%ymm8, %ymm11, %ymm8
	vpaddb	32(%rsp), %ymm8, %ymm8
.Lone_4_1_qn1_tmp7007:
	vmovdqa	%ymm8, 96(%rsp)
	vpmaddubsw	%ymm0, %ymm7, %ymm7
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpsrlw	$8, %ymm7, %ymm8
.Lone_4_1_qn1_tmp7008:
	vpand	%ymm2, %ymm6, %ymm12
.Lone_4_1_qn1_tmp7009:
	vpor	%ymm8, %ymm12, %ymm8
	vpshufb	%ymm8, %ymm9, %ymm12
	vpaddb	288(%rsp), %ymm12, %ymm9
.Lone_4_1_qn1_tmp7010:
	vmovdqa	%ymm9, 384(%rsp)
	vpshufb	%ymm8, %ymm11, %ymm8
	vpaddb	256(%rsp), %ymm8, %ymm8
.Lone_4_1_qn1_tmp7011:
	vmovdqa	%ymm8, 352(%rsp)
	vpmaddubsw	%ymm4, %ymm7, %ymm7
	vpmaddubsw	%ymm4, %ymm6, %ymm6
	vpsrlw	$8, %ymm7, %ymm7
	vpand	%ymm2, %ymm6, %ymm6
	vpor	%ymm7, %ymm6, %ymm6
	vpshufb	%ymm6, %ymm11, %ymm6
	vpaddb	1056(%rsp), %ymm6, %ymm6
.Lone_4_1_qn1_tmp7012:
	vmovdqa	%ymm6, 320(%rsp)
	vmovdqa	672(%rsp), %ymm7
	vmovdqa	640(%rsp), %ymm8
.Lone_4_1_qn1_tmp7013:
	cmpq	$2, %r11
.Lone_4_1_qn1_tmp7014:
	jb	.Lone_4_1_qn1_BB63_19
.Lone_4_1_qn1_tmp7015:
	vmovdqa	672(%rsp), %ymm6
.Lone_4_1_qn1_tmp7016:
	vpmaddubsw	%ymm0, %ymm6, %ymm7
.Lone_4_1_qn1_tmp7017:
	vmovdqa	640(%rsp), %ymm6
	vpmaddubsw	%ymm0, %ymm6, %ymm8
.Lone_4_1_qn1_tmp7018:
.Lone_4_1_qn1_BB63_19:
	vmovdqa	608(%rsp), %ymm6
	vpsrlw	$8, %ymm6, %ymm6
	vpand	576(%rsp), %ymm2, %ymm12
	vpor	%ymm6, %ymm12, %ymm6
	vpshufb	%ymm6, %ymm5, %ymm5
	vpaddb	224(%rsp), %ymm5, %ymm5
.Lone_4_1_qn1_tmp7019:
	vmovdqa	%ymm5, 64(%rsp)
	vmovdqu	-64(%r10), %xmm5
.Lone_4_1_qn1_tmp7020:
	vinserti128	$1, -32(%r10), %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm5, %ymm6
	vpmaddubsw	%ymm1, %ymm5, %ymm5
	vpsrlw	$8, %ymm6, %ymm13
	vpand	%ymm2, %ymm5, %ymm14
	vpor	%ymm13, %ymm14, %ymm13
	vmovdqa	.Lone_4_1_qn1_CPI63_10(%rip), %ymm12
	vpshufb	%ymm13, %ymm12, %ymm14
	vpaddb	192(%rsp), %ymm14, %ymm9
.Lone_4_1_qn1_tmp7021:
	vmovdqa	%ymm9, 32(%rsp)
	vmovdqa	%ymm1, %ymm15
	vmovdqa	.Lone_4_1_qn1_CPI63_11(%rip), %ymm1
	vpshufb	%ymm13, %ymm1, %ymm9
.Lone_4_1_qn1_tmp7022:
	vpaddb	160(%rsp), %ymm9, %ymm9
.Lone_4_1_qn1_tmp7023:
	vmovdqa	%ymm9, 192(%rsp)
	vpmaddubsw	%ymm0, %ymm6, %ymm6
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpsrlw	$8, %ymm6, %ymm9
.Lone_4_1_qn1_tmp7024:
	vpand	%ymm2, %ymm5, %ymm11
	vpor	%ymm9, %ymm11, %ymm9
	vpshufb	%ymm9, %ymm12, %ymm11
	vpaddb	(%rsp), %ymm11, %ymm11
.Lone_4_1_qn1_tmp7025:
	vmovdqa	%ymm11, 224(%rsp)
	vpshufb	%ymm9, %ymm1, %ymm9
	vpaddb	128(%rsp), %ymm9, %ymm9
.Lone_4_1_qn1_tmp7026:
	vmovdqa	%ymm9, 576(%rsp)
.Lone_4_1_qn1_tmp7027:
	vpmaddubsw	%ymm4, %ymm6, %ymm6
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpsrlw	$8, %ymm6, %ymm6
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm6, %ymm5, %ymm5
	vpshufb	%ymm5, %ymm1, %ymm5
	vpaddb	544(%rsp), %ymm5, %ymm5
.Lone_4_1_qn1_tmp7028:
	vmovdqa	%ymm5, 608(%rsp)
.Lone_4_1_qn1_tmp7029:
	vmovdqu	-48(%r10), %xmm5
.Lone_4_1_qn1_tmp7030:
	vinserti128	$1, -16(%r10), %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm5, %ymm11
.Lone_4_1_qn1_tmp7031:
	vpmaddubsw	%ymm15, %ymm5, %ymm5
	vpsrlw	$8, %ymm11, %ymm6
	vpand	%ymm2, %ymm5, %ymm9
.Lone_4_1_qn1_tmp7032:
	vpor	%ymm6, %ymm9, %ymm6
	vpshufb	%ymm6, %ymm12, %ymm9
	vpaddb	512(%rsp), %ymm9, %ymm9
.Lone_4_1_qn1_tmp7033:
	vpshufb	%ymm6, %ymm1, %ymm6
	vpaddb	%ymm6, %ymm10, %ymm6
.Lone_4_1_qn1_tmp7034:
	vpmaddubsw	%ymm0, %ymm11, %ymm10
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpsrlw	$8, %ymm10, %ymm11
	vpand	%ymm2, %ymm5, %ymm13
	vpor	%ymm11, %ymm13, %ymm11
	vpshufb	%ymm11, %ymm12, %ymm13
	vpaddb	%ymm3, %ymm13, %ymm14
.Lone_4_1_qn1_tmp7035:
	vpshufb	%ymm11, %ymm1, %ymm3
	vpaddb	480(%rsp), %ymm3, %ymm3
.Lone_4_1_qn1_tmp7036:
	vmovdqa	%ymm3, (%rsp)
	vpmaddubsw	%ymm4, %ymm10, %ymm3
.Lone_4_1_qn1_tmp7037:
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpsrlw	$8, %ymm3, %ymm3
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm3, %ymm5, %ymm3
	vpshufb	%ymm3, %ymm1, %ymm3
	vpaddb	448(%rsp), %ymm3, %ymm3
.Lone_4_1_qn1_tmp7038:
	vmovdqa	%ymm3, 160(%rsp)
	vmovdqu	(%r10), %ymm3
.Lone_4_1_qn1_tmp7039:
	vpmaddubsw	%ymm0, %ymm3, %ymm5
	vpmaddubsw	%ymm15, %ymm3, %ymm3
	vpsrlw	$8, %ymm5, %ymm10
	vpand	%ymm2, %ymm3, %ymm11
	vpor	%ymm10, %ymm11, %ymm10
	vpshufb	%ymm10, %ymm12, %ymm11
	vpaddb	416(%rsp), %ymm11, %ymm11
.Lone_4_1_qn1_tmp7040:
	vpshufb	%ymm10, %ymm1, %ymm10
	vpaddb	96(%rsp), %ymm10, %ymm15
.Lone_4_1_qn1_tmp7041:
	vpmaddubsw	%ymm0, %ymm5, %ymm5
	vpmaddubsw	%ymm0, %ymm3, %ymm13
	vpsrlw	$8, %ymm5, %ymm3
	vpand	%ymm2, %ymm13, %ymm10
	vpor	%ymm3, %ymm10, %ymm10
	vpshufb	%ymm10, %ymm12, %ymm3
	vpaddb	384(%rsp), %ymm3, %ymm3
.Lone_4_1_qn1_tmp7042:
	vpshufb	%ymm10, %ymm1, %ymm10
	vpaddb	352(%rsp), %ymm10, %ymm10
.Lone_4_1_qn1_tmp7043:
	vpmaddubsw	%ymm4, %ymm5, %ymm5
	vpmaddubsw	%ymm4, %ymm13, %ymm13
	vpsrlw	$8, %ymm5, %ymm5
	vpand	%ymm2, %ymm13, %ymm13
	vpor	%ymm5, %ymm13, %ymm5
	vpshufb	%ymm5, %ymm1, %ymm5
	vpaddb	320(%rsp), %ymm5, %ymm13
.Lone_4_1_qn1_tmp7044:
	testb	$1, %r11b
.Lone_4_1_qn1_tmp7045:
	je	.Lone_4_1_qn1_BB63_21
.Lone_4_1_qn1_tmp7046:
	vmovdqa	.Lone_4_1_qn1_CPI63_11(%rip), %ymm12
	jmp	.Lone_4_1_qn1_BB63_21
.Lone_4_1_qn1_tmp7047:
.Lone_4_1_qn1_BB63_23:
	movq	%rbp, %rsp
	popq	%rbp
	jmp	.Lone_4_1_qn1_BB63_2
.Lone_4_1_qn1_tmp7048:
.Lone_4_1_qn1_BB63_1:
	vxorps	%xmm5, %xmm5, %xmm5
.Lone_4_1_qn1_tmp7049:
	vxorps	%xmm6, %xmm6, %xmm6
.Lone_4_1_qn1_tmp7050:
.Lone_4_1_qn1_BB63_2:
	vinsertf128	$1, %xmm6, %ymm5, %ymm0
	vmovups	%ymm0, (%rcx)
	vperm2f128	$49, %ymm6, %ymm5, %ymm0
	vmovups	%ymm0, 32(%rcx)
.Lone_4_1_qn1_tmp7051:
	vzeroupper
.Lone_4_1_qn1_tmp7052:
	retq
.Lone_4_1_qn1_tmp7053:
.Lone_4_1_qn1_func_end63:
	.p2align 5
.Lone_4_1_qn1_CPI63_0:
	.byte	9
	.byte	0
	.p2align 5
.Lone_4_1_qn1_CPI63_1:
	.byte	0
	.byte	9
	.p2align 5
.Lone_4_1_qn1_CPI63_10:
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	1
	.byte	1
	.byte	2
	.byte	2
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qn1_CPI63_11:
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	1
	.byte	2
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qn1_CPI63_12:
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.byte	0
	.byte	255
	.p2align 5
.Lone_4_1_qn1_CPI63_14:
	.long	0xcb400000
	.p2align 5
.Lone_4_1_qn1_CPI63_15:
	.short	1
	.p2align 5
.Lone_4_1_qn1_CPI63_2:
	.byte	0
	.byte	255
	.p2align 5
.Lone_4_1_qn1_CPI63_3:
	.byte	0
	.byte	0
	.byte	0
	.byte	27
	.byte	27
	.byte	27
	.byte	54
	.byte	54
	.byte	54
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	27
	.byte	27
	.byte	27
	.byte	54
	.byte	54
	.byte	54
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qn1_CPI63_4:
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	27
	.byte	54
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qn1_CPI63_5:
	.byte	3
	.byte	0
	.p2align 5
.Lone_4_1_qn1_CPI63_6:
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	9
	.byte	9
	.byte	18
	.byte	18
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	9
	.byte	9
	.byte	18
	.byte	18
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qn1_CPI63_7:
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	9
	.byte	18
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qn1_CPI63_8:
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	3
	.byte	3
	.byte	6
	.byte	6
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	3
	.byte	3
	.byte	6
	.byte	6
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 5
.Lone_4_1_qn1_CPI63_9:
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	3
	.byte	6
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.byte	0
	.p2align 6
	.globl one_5_1_qall
one_5_1_qall:
.Lone_5_1_qall_func_begin78:
	testq	%rsi, %rsi
.Lone_5_1_qall_tmp9313:
	jle	.Lone_5_1_qall_BB78_1
.Lone_5_1_qall_tmp9314:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$448, %rsp
	leaq	336(%rdi), %rax
	vxorps	%xmm0, %xmm0, %xmm0
	xorl	%r8d, %r8d
	vmovdqa	.Lone_5_1_qall_CPI78_0(%rip), %ymm14
	vpbroadcastq	.Lone_5_1_qall_CPI78_1(%rip), %ymm8
	vpbroadcastq	.Lone_5_1_qall_CPI78_2(%rip), %ymm1
	vxorps	%xmm4, %xmm4, %xmm4
.Lone_5_1_qall_tmp9315:
.Lone_5_1_qall_tmp9316:
	.p2align	4
.Lone_5_1_qall_BB78_4:
	vmovaps	%ymm4, 160(%rsp)
.Lone_5_1_qall_tmp9317:
	vmovaps	%ymm0, 224(%rsp)
.Lone_5_1_qall_tmp9318:
	imulq	$1312, %r8, %r9
.Lone_5_1_qall_tmp9319:
	vmovsd	16(%rdi,%r9), %xmm3
	vmovsd	(%rdi,%r9), %xmm4
	vmovlhps	%xmm3, %xmm4, %xmm3
	vcvtph2ps	%xmm3, %ymm0
.Lone_5_1_qall_tmp9320:
	vmovaps	%ymm0, 256(%rsp)
.Lone_5_1_qall_tmp9321:
	vmovsd	24(%rdi,%r9), %xmm3
	vmovsd	8(%rdi,%r9), %xmm4
	vmovlhps	%xmm3, %xmm4, %xmm3
	vcvtph2ps	%xmm3, %ymm0
.Lone_5_1_qall_tmp9322:
	vmovaps	%ymm0, 192(%rsp)
.Lone_5_1_qall_tmp9323:
	movq	%rax, %r9
.Lone_5_1_qall_tmp9324:
	xorl	%r10d, %r10d
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm0, %xmm0, %xmm0
.Lone_5_1_qall_tmp9325:
	.p2align	4
.Lone_5_1_qall_BB78_5:
	vmovaps	%ymm4, 384(%rsp)
.Lone_5_1_qall_tmp9326:
	vmovaps	%ymm0, 128(%rsp)
.Lone_5_1_qall_tmp9327:
	vmovups	-48(%r9), %xmm4
.Lone_5_1_qall_tmp9328:
	vmovups	-32(%r9), %xmm0
	vmovaps	%ymm0, 96(%rsp)
	vinsertf128	$1, -16(%r9), %ymm4, %ymm5
.Lone_5_1_qall_tmp9329:
.Lone_5_1_qall_tmp9330:
	vbroadcasti128	-304(%r9), %ymm4
	vpsrlvq	%ymm14, %ymm4, %ymm4
.Lone_5_1_qall_tmp9331:
	vpand	%ymm4, %ymm8, %ymm0
.Lone_5_1_qall_tmp9332:
	vmovdqa	%ymm0, 64(%rsp)
	vbroadcasti128	-272(%r9), %ymm6
	vpsrlvq	%ymm14, %ymm6, %ymm6
.Lone_5_1_qall_tmp9333:
	vpsllw	$4, %ymm5, %ymm0
.Lone_5_1_qall_tmp9334:
	vpand	%ymm6, %ymm8, %ymm2
.Lone_5_1_qall_tmp9335:
	vmovdqa	%ymm2, 32(%rsp)
	vbroadcasti128	-240(%r9), %ymm7
	vmovdqa	%ymm8, %ymm2
	vmovdqa	%ymm14, %ymm8
	vpsllw	$3, %ymm5, %ymm10
	vpsrlvq	%ymm14, %ymm7, %ymm7
.Lone_5_1_qall_tmp9336:
	vbroadcasti128	-208(%r9), %ymm9
	vpsllw	$2, %ymm5, %ymm12
	vpand	%ymm2, %ymm7, %ymm3
	vmovdqa	%ymm3, (%rsp)
	vpsrlvq	%ymm14, %ymm9, %ymm11
.Lone_5_1_qall_tmp9337:
	vpaddw	%ymm5, %ymm5, %ymm13
	vpand	%ymm1, %ymm0, %ymm9
	vpand	%ymm2, %ymm11, %ymm0
.Lone_5_1_qall_tmp9338:
	vmovdqa	%ymm0, 288(%rsp)
	vbroadcasti128	-176(%r9), %ymm14
	vpand	%ymm1, %ymm10, %ymm11
.Lone_5_1_qall_tmp9339:
	vpsrlvq	%ymm8, %ymm14, %ymm10
.Lone_5_1_qall_tmp9340:
	vpand	%ymm2, %ymm10, %ymm3
	vpand	%ymm1, %ymm5, %ymm14
.Lone_5_1_qall_tmp9341:
	vpand	%ymm1, %ymm12, %ymm12
	vbroadcasti128	-144(%r9), %ymm15
	vpsrlvq	%ymm8, %ymm15, %ymm15
.Lone_5_1_qall_tmp9342:
	vpand	%ymm1, %ymm13, %ymm13
	vpsrlw	$1, %ymm5, %ymm0
.Lone_5_1_qall_tmp9343:
	vmovdqa	%ymm1, %ymm10
	vbroadcasti128	-112(%r9), %ymm1
	vpor	%ymm3, %ymm14, %ymm3
.Lone_5_1_qall_tmp9344:
	vmovdqa	%ymm3, 352(%rsp)
	vpand	%ymm2, %ymm15, %ymm14
	vpsrlvq	%ymm8, %ymm1, %ymm1
.Lone_5_1_qall_tmp9345:
	vpsrlw	$2, %ymm5, %ymm15
	vpand	%ymm0, %ymm10, %ymm6
	vpand	%ymm2, %ymm1, %ymm7
.Lone_5_1_qall_tmp9346:
	vbroadcasti128	-80(%r9), %ymm1
.Lone_5_1_qall_tmp9347:
	vpand	%ymm10, %ymm15, %ymm3
.Lone_5_1_qall_tmp9348:
	vpsrlvq	%ymm8, %ymm1, %ymm1
.Lone_5_1_qall_tmp9349:
	vpsrlw	$3, %ymm5, %ymm5
.Lone_5_1_qall_tmp9350:
	vpand	%ymm2, %ymm1, %ymm4
	vpand	%ymm5, %ymm10, %ymm1
.Lone_5_1_qall_tmp9351:
	vmovaps	96(%rsp), %ymm0
.Lone_5_1_qall_tmp9352:
	vinsertf128	$1, (%r9), %ymm0, %ymm15
.Lone_5_1_qall_tmp9353:
.Lone_5_1_qall_tmp9354:
	vpor	64(%rsp), %ymm9, %ymm9
.Lone_5_1_qall_tmp9355:
	vbroadcasti128	-288(%r9), %ymm5
	vpsrlvq	%ymm8, %ymm5, %ymm0
.Lone_5_1_qall_tmp9356:
	vpor	32(%rsp), %ymm11, %ymm5
.Lone_5_1_qall_tmp9357:
	vpsllw	$4, %ymm15, %ymm11
	vpand	%ymm2, %ymm0, %ymm0
.Lone_5_1_qall_tmp9358:
	vpand	%ymm10, %ymm11, %ymm11
.Lone_5_1_qall_tmp9359:
	vpor	(%rsp), %ymm12, %ymm12
.Lone_5_1_qall_tmp9360:
	vmovdqa	%ymm12, 320(%rsp)
	vbroadcasti128	-256(%r9), %ymm12
.Lone_5_1_qall_tmp9361:
	vpsrlvq	%ymm8, %ymm12, %ymm12
.Lone_5_1_qall_tmp9362:
	vpor	288(%rsp), %ymm13, %ymm13
.Lone_5_1_qall_tmp9363:
	vmovdqa	%ymm13, (%rsp)
	vpsllw	$3, %ymm15, %ymm13
.Lone_5_1_qall_tmp9364:
	vpand	%ymm2, %ymm12, %ymm12
.Lone_5_1_qall_tmp9365:
	vpand	%ymm10, %ymm13, %ymm13
.Lone_5_1_qall_tmp9366:
	vpor	%ymm6, %ymm14, %ymm6
.Lone_5_1_qall_tmp9367:
	vmovdqa	%ymm6, 32(%rsp)
	vbroadcasti128	-224(%r9), %ymm6
.Lone_5_1_qall_tmp9368:
	vpsrlvq	%ymm8, %ymm6, %ymm6
.Lone_5_1_qall_tmp9369:
	vpor	%ymm3, %ymm7, %ymm3
.Lone_5_1_qall_tmp9370:
	vmovdqa	%ymm3, 64(%rsp)
	vmovdqa	%ymm8, %ymm14
	vmovdqa	%ymm2, %ymm8
	vpsllw	$2, %ymm15, %ymm3
.Lone_5_1_qall_tmp9371:
	vpand	%ymm2, %ymm6, %ymm6
.Lone_5_1_qall_tmp9372:
	vpand	%ymm3, %ymm10, %ymm3
.Lone_5_1_qall_tmp9373:
	vpor	%ymm1, %ymm4, %ymm1
.Lone_5_1_qall_tmp9374:
	vmovdqa	%ymm1, 96(%rsp)
	vbroadcasti128	-192(%r9), %ymm1
.Lone_5_1_qall_tmp9375:
	vpsrlvq	%ymm14, %ymm1, %ymm1
.Lone_5_1_qall_tmp9376:
	vpor	%ymm0, %ymm11, %ymm2
.Lone_5_1_qall_tmp9377:
	vpaddw	%ymm15, %ymm15, %ymm0
	vpand	%ymm1, %ymm8, %ymm4
	vpand	%ymm0, %ymm10, %ymm0
.Lone_5_1_qall_tmp9378:
	vpor	%ymm13, %ymm12, %ymm13
.Lone_5_1_qall_tmp9379:
	vbroadcasti128	-160(%r9), %ymm1
.Lone_5_1_qall_tmp9380:
	vpsrlvq	%ymm14, %ymm1, %ymm1
.Lone_5_1_qall_tmp9381:
	vpor	%ymm3, %ymm6, %ymm12
.Lone_5_1_qall_tmp9382:
	vpand	%ymm1, %ymm8, %ymm1
.Lone_5_1_qall_tmp9383:
	vpand	%ymm10, %ymm15, %ymm3
	vpor	%ymm3, %ymm1, %ymm1
.Lone_5_1_qall_tmp9384:
	vpor	%ymm0, %ymm4, %ymm11
.Lone_5_1_qall_tmp9385:
	vbroadcasti128	-128(%r9), %ymm0
	vpsrlvq	%ymm14, %ymm0, %ymm0
.Lone_5_1_qall_tmp9386:
	vpsrlw	$1, %ymm15, %ymm3
	vpand	%ymm0, %ymm8, %ymm0
.Lone_5_1_qall_tmp9387:
	vpand	%ymm3, %ymm10, %ymm3
.Lone_5_1_qall_tmp9388:
	vbroadcasti128	-96(%r9), %ymm4
	vpor	%ymm3, %ymm0, %ymm6
.Lone_5_1_qall_tmp9389:
	vpsrlvq	%ymm14, %ymm4, %ymm0
.Lone_5_1_qall_tmp9390:
	vpand	%ymm0, %ymm8, %ymm0
.Lone_5_1_qall_tmp9391:
	vpsrlw	$2, %ymm15, %ymm3
	vpand	%ymm3, %ymm10, %ymm3
	vpor	%ymm3, %ymm0, %ymm0
.Lone_5_1_qall_tmp9392:
	vbroadcasti128	-64(%r9), %ymm3
	vpsrlvq	%ymm14, %ymm3, %ymm3
.Lone_5_1_qall_tmp9393:
	vpsrlw	$3, %ymm15, %ymm4
	vpand	%ymm3, %ymm8, %ymm3
.Lone_5_1_qall_tmp9394:
	vpand	%ymm4, %ymm10, %ymm4
	vpor	%ymm4, %ymm3, %ymm15
.Lone_5_1_qall_tmp9395:
	vpbroadcastd	(%rdx,%r10), %ymm3
	vpmaddubsw	%ymm3, %ymm9, %ymm4
	vpmaddubsw	%ymm3, %ymm2, %ymm3
.Lone_5_1_qall_tmp9396:
	vpbroadcastw	.Lone_5_1_qall_CPI78_5(%rip), %ymm2
.Lone_5_1_qall_tmp9397:
.Lone_5_1_qall_tmp9398:
	vpbroadcastd	4(%rdx,%r10), %ymm9
.Lone_5_1_qall_tmp9399:
	vpmaddubsw	%ymm9, %ymm5, %ymm5
.Lone_5_1_qall_tmp9400:
	vpaddw	%ymm4, %ymm5, %ymm4
	vpmaddubsw	%ymm9, %ymm13, %ymm5
.Lone_5_1_qall_tmp9401:
.Lone_5_1_qall_tmp9402:
	vpaddw	%ymm3, %ymm5, %ymm3
.Lone_5_1_qall_tmp9403:
	vpbroadcastd	8(%rdx,%r10), %ymm5
.Lone_5_1_qall_tmp9404:
.Lone_5_1_qall_tmp9405:
	vmovdqa	320(%rsp), %ymm7
	vpmaddubsw	%ymm5, %ymm7, %ymm7
.Lone_5_1_qall_tmp9406:
	vpaddw	%ymm4, %ymm7, %ymm4
	vpmaddubsw	%ymm5, %ymm12, %ymm5
.Lone_5_1_qall_tmp9407:
.Lone_5_1_qall_tmp9408:
	vpaddw	%ymm3, %ymm5, %ymm3
.Lone_5_1_qall_tmp9409:
	vpbroadcastd	12(%rdx,%r10), %ymm5
.Lone_5_1_qall_tmp9410:
.Lone_5_1_qall_tmp9411:
	vmovdqa	(%rsp), %ymm7
.Lone_5_1_qall_tmp9412:
	vpmaddubsw	%ymm5, %ymm7, %ymm7
.Lone_5_1_qall_tmp9413:
	vpaddw	%ymm4, %ymm7, %ymm4
	vpmaddubsw	%ymm5, %ymm11, %ymm5
.Lone_5_1_qall_tmp9414:
.Lone_5_1_qall_tmp9415:
	vpaddw	%ymm3, %ymm5, %ymm3
.Lone_5_1_qall_tmp9416:
	vpbroadcastd	32(%rdx,%r10), %ymm5
.Lone_5_1_qall_tmp9417:
.Lone_5_1_qall_tmp9418:
.Lone_5_1_qall_tmp9419:
	vpmaddwd	%ymm2, %ymm4, %ymm4
	vpmaddwd	%ymm2, %ymm3, %ymm3
.Lone_5_1_qall_tmp9420:
	vpaddd	%ymm5, %ymm4, %ymm4
	vpaddd	%ymm5, %ymm3, %ymm3
.Lone_5_1_qall_tmp9421:
	vpbroadcastd	16(%rdx,%r10), %ymm5
.Lone_5_1_qall_tmp9422:
.Lone_5_1_qall_tmp9423:
.Lone_5_1_qall_tmp9424:
	vmovdqa	352(%rsp), %ymm7
.Lone_5_1_qall_tmp9425:
	vpmaddubsw	%ymm5, %ymm7, %ymm7
	vpmaddubsw	%ymm5, %ymm1, %ymm1
.Lone_5_1_qall_tmp9426:
.Lone_5_1_qall_tmp9427:
	vpbroadcastd	20(%rdx,%r10), %ymm5
.Lone_5_1_qall_tmp9428:
	vmovdqa	32(%rsp), %ymm9
	vpmaddubsw	%ymm5, %ymm9, %ymm9
.Lone_5_1_qall_tmp9429:
	vpaddw	%ymm7, %ymm9, %ymm7
	vpmaddubsw	%ymm5, %ymm6, %ymm5
.Lone_5_1_qall_tmp9430:
.Lone_5_1_qall_tmp9431:
	vpaddw	%ymm1, %ymm5, %ymm1
.Lone_5_1_qall_tmp9432:
.Lone_5_1_qall_tmp9433:
	vpbroadcastd	24(%rdx,%r10), %ymm5
.Lone_5_1_qall_tmp9434:
	vmovdqa	64(%rsp), %ymm6
.Lone_5_1_qall_tmp9435:
	vpmaddubsw	%ymm5, %ymm6, %ymm6
.Lone_5_1_qall_tmp9436:
	vpaddw	%ymm7, %ymm6, %ymm6
	vpmaddubsw	%ymm5, %ymm0, %ymm0
.Lone_5_1_qall_tmp9437:
.Lone_5_1_qall_tmp9438:
	vpaddw	%ymm1, %ymm0, %ymm0
.Lone_5_1_qall_tmp9439:
.Lone_5_1_qall_tmp9440:
	vpbroadcastd	28(%rdx,%r10), %ymm1
	vmovdqa	96(%rsp), %ymm5
.Lone_5_1_qall_tmp9441:
	vpmaddubsw	%ymm1, %ymm5, %ymm5
.Lone_5_1_qall_tmp9442:
	vpaddw	%ymm6, %ymm5, %ymm5
	vpmaddubsw	%ymm1, %ymm15, %ymm1
.Lone_5_1_qall_tmp9443:
.Lone_5_1_qall_tmp9444:
	vpaddw	%ymm0, %ymm1, %ymm0
.Lone_5_1_qall_tmp9445:
.Lone_5_1_qall_tmp9446:
	vpmaddwd	%ymm2, %ymm5, %ymm1
.Lone_5_1_qall_tmp9447:
	vpaddd	%ymm4, %ymm1, %ymm1
	vmovaps	384(%rsp), %ymm4
.Lone_5_1_qall_tmp9448:
.Lone_5_1_qall_tmp9449:
	vpmaddwd	%ymm2, %ymm0, %ymm0
.Lone_5_1_qall_tmp9450:
	vbroadcastss	.Lone_5_1_qall_CPI78_4(%rip), %ymm2
.Lone_5_1_qall_tmp9451:
	vpaddd	%ymm3, %ymm0, %ymm0
.Lone_5_1_qall_tmp9452:
	vbroadcastss	60(%rdx,%r10), %ymm3
.Lone_5_1_qall_tmp9453:
.Lone_5_1_qall_tmp9454:
	vaddps	%ymm2, %ymm1, %ymm1
.Lone_5_1_qall_tmp9455:
	vfmadd231ps	%ymm1, %ymm3, %ymm4
.Lone_5_1_qall_tmp9456:
	vmovdqa	%ymm10, %ymm1
.Lone_5_1_qall_tmp9457:
.Lone_5_1_qall_tmp9458:
	vaddps	%ymm2, %ymm0, %ymm0
.Lone_5_1_qall_tmp9459:
	vmovaps	128(%rsp), %ymm2
	vfmadd231ps	%ymm0, %ymm3, %ymm2
.Lone_5_1_qall_tmp9460:
	vmovaps	%ymm2, 128(%rsp)
.Lone_5_1_qall_tmp9461:
	vmovaps	128(%rsp), %ymm0
.Lone_5_1_qall_tmp9462:
	addq	$64, %r10
.Lone_5_1_qall_tmp9463:
	addq	$320, %r9
	cmpq	$256, %r10
	jne	.Lone_5_1_qall_BB78_5
.Lone_5_1_qall_tmp9464:
	vmovaps	256(%rsp), %ymm2
.Lone_5_1_qall_tmp9465:
	vfmadd213ps	224(%rsp), %ymm4, %ymm2
.Lone_5_1_qall_tmp9466:
	vmovaps	192(%rsp), %ymm3
	vfmadd213ps	160(%rsp), %ymm0, %ymm3
.Lone_5_1_qall_tmp9467:
	addq	$1, %r8
.Lone_5_1_qall_tmp9468:
	addq	$1312, %rax
	addq	$256, %rdx
	vmovaps	%ymm2, %ymm0
	vmovaps	%ymm3, %ymm4
.Lone_5_1_qall_tmp9469:
	cmpq	%rsi, %r8
.Lone_5_1_qall_tmp9470:
	jne	.Lone_5_1_qall_BB78_4
.Lone_5_1_qall_tmp9471:
	movq	%rbp, %rsp
	popq	%rbp
	jmp	.Lone_5_1_qall_BB78_2
.Lone_5_1_qall_tmp9472:
.Lone_5_1_qall_BB78_1:
	vxorps	%xmm2, %xmm2, %xmm2
.Lone_5_1_qall_tmp9473:
	vxorps	%xmm3, %xmm3, %xmm3
.Lone_5_1_qall_tmp9474:
.Lone_5_1_qall_BB78_2:
	vinsertf128	$1, %xmm3, %ymm2, %ymm0
	vmovups	%ymm0, (%rcx)
	vperm2f128	$49, %ymm3, %ymm2, %ymm0
	vmovups	%ymm0, 32(%rcx)
.Lone_5_1_qall_tmp9475:
	vzeroupper
.Lone_5_1_qall_tmp9476:
	retq
.Lone_5_1_qall_tmp9477:
.Lone_5_1_qall_func_end78:
	.p2align 5
.Lone_5_1_qall_CPI78_0:
	.quad	0
	.quad	0
	.quad	4
	.quad	4
	.p2align 5
.Lone_5_1_qall_CPI78_1:
	.quad	1085102592571150095
	.p2align 5
.Lone_5_1_qall_CPI78_2:
	.quad	1157442765409226768
	.p2align 5
.Lone_5_1_qall_CPI78_4:
	.long	0xcb400000
	.p2align 5
.Lone_5_1_qall_CPI78_5:
	.short	1
	.p2align 6
	.globl one_5_1_qn1
one_5_1_qn1:
.Lone_5_1_qn1_func_begin78:
	testq	%rsi, %rsi
.Lone_5_1_qn1_tmp9046:
	jle	.Lone_5_1_qn1_BB78_1
.Lone_5_1_qn1_tmp9047:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$416, %rsp
	leaq	336(%rdi), %rax
	vxorps	%xmm4, %xmm4, %xmm4
	xorl	%r8d, %r8d
	vmovdqa	.Lone_5_1_qn1_CPI78_0(%rip), %ymm0
	vpbroadcastq	.Lone_5_1_qn1_CPI78_1(%rip), %ymm1
	vpbroadcastq	.Lone_5_1_qn1_CPI78_2(%rip), %ymm2
	vpbroadcastw	.Lone_5_1_qn1_CPI78_5(%rip), %ymm14
	vxorps	%xmm6, %xmm6, %xmm6
.Lone_5_1_qn1_tmp9048:
.Lone_5_1_qn1_tmp9049:
	.p2align	4
.Lone_5_1_qn1_BB78_4:
	vmovaps	%ymm6, (%rsp)
.Lone_5_1_qn1_tmp9050:
	vmovaps	%ymm4, 64(%rsp)
.Lone_5_1_qn1_tmp9051:
	imulq	$1312, %r8, %r9
.Lone_5_1_qn1_tmp9052:
	vmovsd	16(%rdi,%r9), %xmm3
	vmovsd	(%rdi,%r9), %xmm4
	vmovlhps	%xmm3, %xmm4, %xmm3
	vcvtph2ps	%xmm3, %ymm3
.Lone_5_1_qn1_tmp9053:
	vmovaps	%ymm3, 96(%rsp)
.Lone_5_1_qn1_tmp9054:
	vmovsd	24(%rdi,%r9), %xmm3
	vmovsd	8(%rdi,%r9), %xmm4
	vmovlhps	%xmm3, %xmm4, %xmm3
	vcvtph2ps	%xmm3, %ymm3
.Lone_5_1_qn1_tmp9055:
	vmovaps	%ymm3, 32(%rsp)
.Lone_5_1_qn1_tmp9056:
	movq	%rax, %r9
.Lone_5_1_qn1_tmp9057:
	xorl	%r10d, %r10d
	vxorps	%xmm10, %xmm10, %xmm10
	vxorps	%xmm8, %xmm8, %xmm8
.Lone_5_1_qn1_tmp9058:
	.p2align	4
.Lone_5_1_qn1_BB78_5:
	vmovups	-48(%r9), %xmm3
.Lone_5_1_qn1_tmp9059:
	vmovups	-32(%r9), %xmm15
	vinsertf128	$1, -16(%r9), %ymm3, %ymm3
.Lone_5_1_qn1_tmp9060:
.Lone_5_1_qn1_tmp9061:
	vbroadcasti128	-304(%r9), %ymm4
	vpsrlvq	%ymm0, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9062:
	vpsllw	$4, %ymm3, %ymm5
.Lone_5_1_qn1_tmp9063:
	vpand	%ymm1, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9064:
	vpand	%ymm2, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9065:
	vbroadcasti128	-272(%r9), %ymm6
	vpor	%ymm4, %ymm5, %ymm12
.Lone_5_1_qn1_tmp9066:
	vpsrlvq	%ymm0, %ymm6, %ymm4
.Lone_5_1_qn1_tmp9067:
	vpsllw	$3, %ymm3, %ymm5
	vpand	%ymm1, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9068:
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm5, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9069:
	vmovdqa	%ymm4, 224(%rsp)
.Lone_5_1_qn1_tmp9070:
	vbroadcasti128	-240(%r9), %ymm4
	vpsrlvq	%ymm0, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9071:
	vpsllw	$2, %ymm3, %ymm5
	vpand	%ymm1, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9072:
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm5, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9073:
	vmovdqa	%ymm4, 192(%rsp)
.Lone_5_1_qn1_tmp9074:
	vbroadcasti128	-208(%r9), %ymm4
	vpsrlvq	%ymm0, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9075:
	vpaddw	%ymm3, %ymm3, %ymm5
	vpand	%ymm1, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9076:
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm5, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9077:
	vmovdqa	%ymm4, 160(%rsp)
.Lone_5_1_qn1_tmp9078:
	vbroadcasti128	-176(%r9), %ymm4
	vpsrlvq	%ymm0, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9079:
	vpand	%ymm1, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9080:
	vpand	%ymm2, %ymm3, %ymm5
	vpor	%ymm5, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9081:
	vmovdqa	%ymm4, 352(%rsp)
.Lone_5_1_qn1_tmp9082:
	vbroadcasti128	-144(%r9), %ymm4
	vpsrlvq	%ymm0, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9083:
	vpsrlw	$1, %ymm3, %ymm5
	vpand	%ymm1, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9084:
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm5, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9085:
	vmovdqa	%ymm4, 320(%rsp)
.Lone_5_1_qn1_tmp9086:
	vbroadcasti128	-112(%r9), %ymm4
	vpsrlvq	%ymm0, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9087:
	vpsrlw	$2, %ymm3, %ymm5
	vpand	%ymm1, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9088:
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm5, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9089:
	vmovdqa	%ymm4, 288(%rsp)
.Lone_5_1_qn1_tmp9090:
	vbroadcasti128	-80(%r9), %ymm4
	vpsrlvq	%ymm0, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9091:
	vpsrlw	$3, %ymm3, %ymm3
.Lone_5_1_qn1_tmp9092:
	vpand	%ymm1, %ymm4, %ymm5
	vpand	%ymm2, %ymm3, %ymm3
.Lone_5_1_qn1_tmp9093:
	vinsertf128	$1, (%r9), %ymm15, %ymm4
.Lone_5_1_qn1_tmp9094:
	vpor	%ymm3, %ymm5, %ymm3
.Lone_5_1_qn1_tmp9095:
	vmovdqa	%ymm3, 256(%rsp)
.Lone_5_1_qn1_tmp9096:
.Lone_5_1_qn1_tmp9097:
	vbroadcasti128	-288(%r9), %ymm3
.Lone_5_1_qn1_tmp9098:
	vpsrlvq	%ymm0, %ymm3, %ymm3
.Lone_5_1_qn1_tmp9099:
	vpsllw	$4, %ymm4, %ymm5
	vpand	%ymm1, %ymm3, %ymm3
.Lone_5_1_qn1_tmp9100:
	vpand	%ymm2, %ymm5, %ymm5
	vpor	%ymm3, %ymm5, %ymm3
.Lone_5_1_qn1_tmp9101:
	vbroadcasti128	-256(%r9), %ymm5
	vpsrlvq	%ymm0, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9102:
	vpsllw	$3, %ymm4, %ymm6
	vpand	%ymm1, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9103:
	vpand	%ymm2, %ymm6, %ymm6
	vpor	%ymm6, %ymm5, %ymm9
.Lone_5_1_qn1_tmp9104:
	vbroadcasti128	-224(%r9), %ymm5
	vpsrlvq	%ymm0, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9105:
	vpsllw	$2, %ymm4, %ymm6
	vpand	%ymm1, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9106:
	vpand	%ymm2, %ymm6, %ymm6
.Lone_5_1_qn1_tmp9107:
	vbroadcasti128	-192(%r9), %ymm7
	vpor	%ymm6, %ymm5, %ymm13
.Lone_5_1_qn1_tmp9108:
	vpsrlvq	%ymm0, %ymm7, %ymm5
.Lone_5_1_qn1_tmp9109:
	vpaddw	%ymm4, %ymm4, %ymm6
	vpand	%ymm1, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9110:
	vpand	%ymm2, %ymm6, %ymm6
	vmovdqa	%ymm14, %ymm7
	vpor	%ymm6, %ymm5, %ymm14
.Lone_5_1_qn1_tmp9111:
	vbroadcasti128	-160(%r9), %ymm5
	vpsrlvq	%ymm0, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9112:
	vpand	%ymm1, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9113:
	vpand	%ymm2, %ymm4, %ymm6
	vpor	%ymm6, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9114:
	vmovdqa	%ymm5, 128(%rsp)
.Lone_5_1_qn1_tmp9115:
	vbroadcasti128	-128(%r9), %ymm5
	vpsrlvq	%ymm0, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9116:
	vpsrlw	$1, %ymm4, %ymm6
	vpand	%ymm1, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9117:
	vpand	%ymm2, %ymm6, %ymm6
.Lone_5_1_qn1_tmp9118:
	vbroadcasti128	-96(%r9), %ymm11
	vpor	%ymm6, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9119:
	vpsrlvq	%ymm0, %ymm11, %ymm6
.Lone_5_1_qn1_tmp9120:
	vpand	%ymm1, %ymm6, %ymm6
.Lone_5_1_qn1_tmp9121:
	vpsrlw	$2, %ymm4, %ymm11
	vpand	%ymm2, %ymm11, %ymm11
	vpor	%ymm6, %ymm11, %ymm6
.Lone_5_1_qn1_tmp9122:
	vbroadcasti128	-64(%r9), %ymm11
	vpsrlvq	%ymm0, %ymm11, %ymm11
.Lone_5_1_qn1_tmp9123:
	vpsrlw	$3, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9124:
	vpand	%ymm1, %ymm11, %ymm11
.Lone_5_1_qn1_tmp9125:
	vpand	%ymm2, %ymm4, %ymm4
	vpor	%ymm4, %ymm11, %ymm4
.Lone_5_1_qn1_tmp9126:
	vpbroadcastd	(%rdx,%r10), %ymm11
	vpmaddubsw	%ymm11, %ymm12, %ymm12
.Lone_5_1_qn1_tmp9127:
	vpmaddubsw	%ymm11, %ymm3, %ymm3
.Lone_5_1_qn1_tmp9128:
	vpbroadcastd	4(%rdx,%r10), %ymm11
	vmovdqa	224(%rsp), %ymm15
	vpmaddubsw	%ymm11, %ymm15, %ymm15
.Lone_5_1_qn1_tmp9129:
	vpaddw	%ymm12, %ymm15, %ymm12
.Lone_5_1_qn1_tmp9130:
	vpmaddubsw	%ymm11, %ymm9, %ymm9
.Lone_5_1_qn1_tmp9131:
	vpbroadcastd	8(%rdx,%r10), %ymm11
.Lone_5_1_qn1_tmp9132:
	vpaddw	%ymm3, %ymm9, %ymm3
.Lone_5_1_qn1_tmp9133:
	vmovdqa	192(%rsp), %ymm9
.Lone_5_1_qn1_tmp9134:
	vpmaddubsw	%ymm11, %ymm9, %ymm9
.Lone_5_1_qn1_tmp9135:
	vpbroadcastd	12(%rdx,%r10), %ymm15
	vpmaddubsw	%ymm11, %ymm13, %ymm11
.Lone_5_1_qn1_tmp9136:
	vmovdqa	160(%rsp), %ymm13
.Lone_5_1_qn1_tmp9137:
	vpmaddubsw	%ymm15, %ymm13, %ymm13
	vpaddw	%ymm9, %ymm13, %ymm9
.Lone_5_1_qn1_tmp9138:
	vpaddw	%ymm12, %ymm9, %ymm9
	vpmaddubsw	%ymm15, %ymm14, %ymm12
.Lone_5_1_qn1_tmp9139:
	vmovdqa	%ymm7, %ymm14
.Lone_5_1_qn1_tmp9140:
	vpaddw	%ymm11, %ymm12, %ymm11
	vpbroadcastd	32(%rdx,%r10), %ymm12
.Lone_5_1_qn1_tmp9141:
	vpaddw	%ymm3, %ymm11, %ymm3
.Lone_5_1_qn1_tmp9142:
	vpmaddwd	%ymm7, %ymm9, %ymm9
	vpmaddwd	%ymm7, %ymm3, %ymm3
.Lone_5_1_qn1_tmp9143:
	vpaddd	%ymm12, %ymm9, %ymm9
	vpaddd	%ymm3, %ymm12, %ymm3
.Lone_5_1_qn1_tmp9144:
	vpbroadcastd	16(%rdx,%r10), %ymm11
	vmovdqa	352(%rsp), %ymm7
	vpmaddubsw	%ymm11, %ymm7, %ymm12
.Lone_5_1_qn1_tmp9145:
	vmovdqa	128(%rsp), %ymm7
	vpmaddubsw	%ymm11, %ymm7, %ymm7
.Lone_5_1_qn1_tmp9146:
	vpbroadcastd	20(%rdx,%r10), %ymm11
.Lone_5_1_qn1_tmp9147:
	vmovdqa	320(%rsp), %ymm13
	vpmaddubsw	%ymm11, %ymm13, %ymm13
.Lone_5_1_qn1_tmp9148:
	vpaddw	%ymm12, %ymm13, %ymm12
.Lone_5_1_qn1_tmp9149:
	vpmaddubsw	%ymm11, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9150:
	vpbroadcastd	24(%rdx,%r10), %ymm11
.Lone_5_1_qn1_tmp9151:
	vpaddw	%ymm7, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9152:
	vmovdqa	288(%rsp), %ymm7
	vpmaddubsw	%ymm11, %ymm7, %ymm7
.Lone_5_1_qn1_tmp9153:
	vpbroadcastd	28(%rdx,%r10), %ymm13
	vpmaddubsw	%ymm11, %ymm6, %ymm6
.Lone_5_1_qn1_tmp9154:
	vmovdqa	256(%rsp), %ymm11
.Lone_5_1_qn1_tmp9155:
	vpmaddubsw	%ymm13, %ymm11, %ymm11
	vpaddw	%ymm7, %ymm11, %ymm7
.Lone_5_1_qn1_tmp9156:
	vpaddw	%ymm7, %ymm12, %ymm7
	vpmaddubsw	%ymm13, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9157:
	vpaddw	%ymm6, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9158:
	vbroadcastss	.Lone_5_1_qn1_CPI78_4(%rip), %ymm6
	vpaddw	%ymm5, %ymm4, %ymm4
.Lone_5_1_qn1_tmp9159:
.Lone_5_1_qn1_tmp9160:
	vpmaddwd	%ymm7, %ymm14, %ymm5
	vpaddd	%ymm5, %ymm9, %ymm5
.Lone_5_1_qn1_tmp9161:
	vpmaddwd	%ymm4, %ymm14, %ymm4
.Lone_5_1_qn1_tmp9162:
	vpaddd	%ymm3, %ymm4, %ymm3
.Lone_5_1_qn1_tmp9163:
.Lone_5_1_qn1_tmp9164:
	vbroadcastss	60(%rdx,%r10), %ymm4
.Lone_5_1_qn1_tmp9165:
	vaddps	%ymm6, %ymm5, %ymm5
.Lone_5_1_qn1_tmp9166:
	vfmadd231ps	%ymm5, %ymm4, %ymm10
.Lone_5_1_qn1_tmp9167:
.Lone_5_1_qn1_tmp9168:
	vaddps	%ymm6, %ymm3, %ymm3
.Lone_5_1_qn1_tmp9169:
	vfmadd231ps	%ymm3, %ymm4, %ymm8
.Lone_5_1_qn1_tmp9170:
	addq	$64, %r10
.Lone_5_1_qn1_tmp9171:
	addq	$320, %r9
	cmpq	$256, %r10
	jne	.Lone_5_1_qn1_BB78_5
.Lone_5_1_qn1_tmp9172:
	vmovaps	96(%rsp), %ymm3
.Lone_5_1_qn1_tmp9173:
	vfmadd213ps	64(%rsp), %ymm10, %ymm3
.Lone_5_1_qn1_tmp9174:
	vmovaps	32(%rsp), %ymm5
	vfmadd213ps	(%rsp), %ymm8, %ymm5
.Lone_5_1_qn1_tmp9175:
	addq	$1, %r8
.Lone_5_1_qn1_tmp9176:
	addq	$1312, %rax
	addq	$256, %rdx
	vmovaps	%ymm3, %ymm4
	vmovaps	%ymm5, %ymm6
.Lone_5_1_qn1_tmp9177:
	cmpq	%rsi, %r8
.Lone_5_1_qn1_tmp9178:
	jne	.Lone_5_1_qn1_BB78_4
.Lone_5_1_qn1_tmp9179:
	movq	%rbp, %rsp
	popq	%rbp
	jmp	.Lone_5_1_qn1_BB78_2
.Lone_5_1_qn1_tmp9180:
.Lone_5_1_qn1_BB78_1:
	vxorps	%xmm3, %xmm3, %xmm3
.Lone_5_1_qn1_tmp9181:
	vxorps	%xmm5, %xmm5, %xmm5
.Lone_5_1_qn1_tmp9182:
.Lone_5_1_qn1_BB78_2:
	vinsertf128	$1, %xmm5, %ymm3, %ymm0
	vmovups	%ymm0, (%rcx)
	vperm2f128	$49, %ymm5, %ymm3, %ymm0
	vmovups	%ymm0, 32(%rcx)
.Lone_5_1_qn1_tmp9183:
	vzeroupper
.Lone_5_1_qn1_tmp9184:
	retq
.Lone_5_1_qn1_tmp9185:
.Lone_5_1_qn1_func_end78:
	.p2align 5
.Lone_5_1_qn1_CPI78_0:
	.quad	0
	.quad	0
	.quad	4
	.quad	4
	.p2align 5
.Lone_5_1_qn1_CPI78_1:
	.quad	1085102592571150095
	.p2align 5
.Lone_5_1_qn1_CPI78_2:
	.quad	1157442765409226768
	.p2align 5
.Lone_5_1_qn1_CPI78_4:
	.long	0xcb400000
	.p2align 5
.Lone_5_1_qn1_CPI78_5:
	.short	1
	.p2align 6
	.globl tile_4_1_qall
tile_4_1_qall:
.Ltile_4_1_qall_func_begin69:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$544, %rsp
.Ltile_4_1_qall_tmp8162:
	movq	16(%rbp), %rax
.Ltile_4_1_qall_tmp8163:
	vxorps	%xmm1, %xmm1, %xmm1
.Ltile_4_1_qall_tmp8164:
	vxorps	%xmm3, %xmm3, %xmm3
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm5, %xmm5, %xmm5
	vxorps	%xmm6, %xmm6, %xmm6
	vxorps	%xmm7, %xmm7, %xmm7
	vxorps	%xmm8, %xmm8, %xmm8
	vxorps	%xmm9, %xmm9, %xmm9
.Ltile_4_1_qall_tmp8165:
	subl	%ecx, %r8d
.Ltile_4_1_qall_tmp8166:
	jle	.Ltile_4_1_qall_BB69_3
.Ltile_4_1_qall_tmp8167:
	shlq	$8, %rdx
.Ltile_4_1_qall_tmp8168:
	movslq	%ecx, %rcx
.Ltile_4_1_qall_tmp8169:
	movq	%rcx, %r10
	shlq	$9, %r10
	addq	%r10, %rdi
.Ltile_4_1_qall_tmp8170:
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
.Ltile_4_1_qall_tmp8171:
.Ltile_4_1_qall_tmp8172:
	.p2align	4
.Ltile_4_1_qall_BB69_2:
	vmovaps	%ymm9, 256(%rsp)
	vmovaps	%ymm8, 288(%rsp)
	vmovaps	%ymm7, 320(%rsp)
	vmovaps	%ymm6, 352(%rsp)
	vmovaps	%ymm5, 384(%rsp)
	vmovaps	%ymm4, 416(%rsp)
	vmovaps	%ymm3, 448(%rsp)
	vmovaps	%ymm1, 480(%rsp)
.Ltile_4_1_qall_tmp8173:
	vpbroadcastd	32(%rcx,%rsi), %ymm1
.Ltile_4_1_qall_tmp8174:
	vpbroadcastd	32(%r11,%rsi), %ymm0
.Ltile_4_1_qall_tmp8175:
	vpbroadcastd	32(%r10,%rsi), %ymm7
.Ltile_4_1_qall_tmp8176:
	vbroadcastss	32(%rdx,%rsi), %ymm2
.Ltile_4_1_qall_tmp8177:
	vmovaps	%ymm2, 128(%rsp)
.Ltile_4_1_qall_tmp8178:
	vpbroadcastd	(%rcx,%rsi), %ymm3
.Ltile_4_1_qall_tmp8179:
	vmovdqa	-480(%rdi,%rsi,8), %ymm5
.Ltile_4_1_qall_tmp8180:
	vmovdqa	-448(%rdi,%rsi,8), %ymm6
.Ltile_4_1_qall_tmp8181:
	vmovdqa	-416(%rdi,%rsi,8), %ymm15
	vmovdqa	-384(%rdi,%rsi,8), %ymm14
.Ltile_4_1_qall_tmp8182:
	vpmaddubsw	%ymm3, %ymm6, %ymm4
.Ltile_4_1_qall_tmp8183:
	vpbroadcastd	(%r11,%rsi), %ymm9
.Ltile_4_1_qall_tmp8184:
	vpmaddubsw	%ymm3, %ymm5, %ymm3
.Ltile_4_1_qall_tmp8185:
.Ltile_4_1_qall_tmp8186:
	vpmaddubsw	%ymm9, %ymm6, %ymm8
.Ltile_4_1_qall_tmp8187:
	vpmaddubsw	%ymm9, %ymm5, %ymm10
.Ltile_4_1_qall_tmp8188:
.Ltile_4_1_qall_tmp8189:
	vpbroadcastd	(%r10,%rsi), %ymm11
.Ltile_4_1_qall_tmp8190:
	vpmaddubsw	%ymm11, %ymm6, %ymm9
.Ltile_4_1_qall_tmp8191:
.Ltile_4_1_qall_tmp8192:
	vpmaddubsw	%ymm11, %ymm5, %ymm11
.Ltile_4_1_qall_tmp8193:
	vpbroadcastd	(%rdx,%rsi), %ymm13
.Ltile_4_1_qall_tmp8194:
.Ltile_4_1_qall_tmp8195:
.Ltile_4_1_qall_tmp8196:
	vpmaddubsw	%ymm13, %ymm6, %ymm6
.Ltile_4_1_qall_tmp8197:
	vpmaddubsw	%ymm13, %ymm5, %ymm13
.Ltile_4_1_qall_tmp8198:
.Ltile_4_1_qall_tmp8199:
.Ltile_4_1_qall_tmp8200:
.Ltile_4_1_qall_tmp8201:
	vpbroadcastw	.Ltile_4_1_qall_CPI69_2(%rip), %ymm12
.Ltile_4_1_qall_tmp8202:
	vpmaddwd	%ymm3, %ymm12, %ymm3
	vpaddd	%ymm1, %ymm3, %ymm2
.Ltile_4_1_qall_tmp8203:
	vmovdqa	%ymm2, 96(%rsp)
	vpmaddwd	%ymm4, %ymm12, %ymm4
	vpaddd	%ymm1, %ymm4, %ymm5
.Ltile_4_1_qall_tmp8204:
	vpmaddwd	%ymm12, %ymm10, %ymm1
	vpaddd	%ymm0, %ymm1, %ymm1
.Ltile_4_1_qall_tmp8205:
	vmovdqa	%ymm1, 64(%rsp)
	vpmaddwd	%ymm12, %ymm8, %ymm1
	vpmaddwd	%ymm12, %ymm11, %ymm8
	vpmaddwd	%ymm12, %ymm9, %ymm9
	vpaddd	%ymm0, %ymm1, %ymm0
.Ltile_4_1_qall_tmp8206:
	vmovdqa	%ymm0, (%rsp)
	vpmaddwd	%ymm12, %ymm13, %ymm0
.Ltile_4_1_qall_tmp8207:
	vpbroadcastd	4(%rcx,%rsi), %ymm10
.Ltile_4_1_qall_tmp8208:
	vpaddd	%ymm7, %ymm8, %ymm2
.Ltile_4_1_qall_tmp8209:
	vpmaddwd	%ymm6, %ymm12, %ymm11
.Ltile_4_1_qall_tmp8210:
	vpmaddubsw	%ymm10, %ymm14, %ymm13
.Ltile_4_1_qall_tmp8211:
	vpmaddubsw	%ymm10, %ymm15, %ymm8
.Ltile_4_1_qall_tmp8212:
	vpaddd	%ymm7, %ymm9, %ymm4
.Ltile_4_1_qall_tmp8213:
	vpbroadcastd	4(%r11,%rsi), %ymm10
.Ltile_4_1_qall_tmp8214:
	vpmaddubsw	%ymm10, %ymm14, %ymm6
.Ltile_4_1_qall_tmp8215:
	vmovdqa	128(%rsp), %ymm1
.Ltile_4_1_qall_tmp8216:
	vpaddd	%ymm1, %ymm0, %ymm9
.Ltile_4_1_qall_tmp8217:
	vpmaddubsw	%ymm10, %ymm15, %ymm10
.Ltile_4_1_qall_tmp8218:
	vpbroadcastd	4(%r10,%rsi), %ymm0
.Ltile_4_1_qall_tmp8219:
	vpaddd	%ymm1, %ymm11, %ymm1
.Ltile_4_1_qall_tmp8220:
	vpmaddubsw	%ymm0, %ymm14, %ymm7
.Ltile_4_1_qall_tmp8221:
	vpmaddubsw	%ymm0, %ymm15, %ymm3
.Ltile_4_1_qall_tmp8222:
	vpbroadcastd	4(%rdx,%rsi), %ymm0
.Ltile_4_1_qall_tmp8223:
	vpmaddubsw	%ymm0, %ymm14, %ymm11
.Ltile_4_1_qall_tmp8224:
	vmovdqa	%ymm11, 128(%rsp)
.Ltile_4_1_qall_tmp8225:
	vpmaddubsw	%ymm0, %ymm15, %ymm14
.Ltile_4_1_qall_tmp8226:
	vmovaps	96(%rsp), %ymm0
.Ltile_4_1_qall_tmp8227:
.Ltile_4_1_qall_tmp8228:
.Ltile_4_1_qall_tmp8229:
	vmovaps	64(%rsp), %ymm11
.Ltile_4_1_qall_tmp8230:
	vmovaps	(%rsp), %ymm15
.Ltile_4_1_qall_tmp8231:
.Ltile_4_1_qall_tmp8232:
	vmovaps	%ymm2, 32(%rsp)
	vmovdqa	%ymm4, %ymm2
.Ltile_4_1_qall_tmp8233:
.Ltile_4_1_qall_tmp8234:
.Ltile_4_1_qall_tmp8235:
	vmovaps	%ymm1, 96(%rsp)
.Ltile_4_1_qall_tmp8236:
.Ltile_4_1_qall_tmp8237:
.Ltile_4_1_qall_tmp8238:
.Ltile_4_1_qall_tmp8239:
.Ltile_4_1_qall_tmp8240:
.Ltile_4_1_qall_tmp8241:
.Ltile_4_1_qall_tmp8242:
.Ltile_4_1_qall_tmp8243:
	vpmaddwd	%ymm12, %ymm8, %ymm1
	vpmaddwd	%ymm12, %ymm13, %ymm8
	vpaddd	%ymm0, %ymm1, %ymm13
.Ltile_4_1_qall_tmp8244:
	vpaddd	%ymm5, %ymm8, %ymm0
.Ltile_4_1_qall_tmp8245:
	vmovdqa	%ymm0, 64(%rsp)
	vpmaddwd	%ymm12, %ymm10, %ymm0
	vpmaddwd	%ymm6, %ymm12, %ymm5
	vpaddd	%ymm0, %ymm11, %ymm0
.Ltile_4_1_qall_tmp8246:
	vmovdqa	%ymm0, (%rsp)
	vpmaddwd	%ymm3, %ymm12, %ymm0
	vpmaddwd	%ymm7, %ymm12, %ymm4
	vpmaddwd	%ymm12, %ymm14, %ymm11
	vmovdqa	%ymm12, %ymm1
	vpaddd	%ymm5, %ymm15, %ymm3
.Ltile_4_1_qall_tmp8247:
	vmovdqa	%ymm3, 160(%rsp)
.Ltile_4_1_qall_tmp8248:
	vmovdqa	-352(%rdi,%rsi,8), %ymm7
.Ltile_4_1_qall_tmp8249:
	vpbroadcastd	8(%rcx,%rsi), %ymm5
.Ltile_4_1_qall_tmp8250:
	vpaddd	32(%rsp), %ymm0, %ymm3
.Ltile_4_1_qall_tmp8251:
	vmovdqa	-320(%rdi,%rsi,8), %ymm8
.Ltile_4_1_qall_tmp8252:
	vpmaddubsw	%ymm5, %ymm8, %ymm6
.Ltile_4_1_qall_tmp8253:
	vpmaddubsw	%ymm5, %ymm7, %ymm5
.Ltile_4_1_qall_tmp8254:
	vpaddd	%ymm2, %ymm4, %ymm14
.Ltile_4_1_qall_tmp8255:
	vpbroadcastd	8(%r11,%rsi), %ymm2
.Ltile_4_1_qall_tmp8256:
	vpmaddubsw	%ymm2, %ymm8, %ymm10
.Ltile_4_1_qall_tmp8257:
	vpaddd	%ymm9, %ymm11, %ymm0
.Ltile_4_1_qall_tmp8258:
	vpmaddubsw	%ymm2, %ymm7, %ymm9
.Ltile_4_1_qall_tmp8259:
	vpbroadcastd	8(%r10,%rsi), %ymm2
.Ltile_4_1_qall_tmp8260:
	vpmaddubsw	%ymm2, %ymm8, %ymm11
.Ltile_4_1_qall_tmp8261:
	vpmaddubsw	%ymm2, %ymm7, %ymm4
.Ltile_4_1_qall_tmp8262:
	vpbroadcastd	8(%rdx,%rsi), %ymm15
.Ltile_4_1_qall_tmp8263:
	vpmaddubsw	%ymm15, %ymm8, %ymm12
.Ltile_4_1_qall_tmp8264:
	vpmaddubsw	%ymm15, %ymm7, %ymm7
.Ltile_4_1_qall_tmp8265:
	vmovaps	128(%rsp), %ymm2
.Ltile_4_1_qall_tmp8266:
.Ltile_4_1_qall_tmp8267:
	vpmaddwd	%ymm1, %ymm2, %ymm8
	vpaddd	96(%rsp), %ymm8, %ymm8
.Ltile_4_1_qall_tmp8268:
.Ltile_4_1_qall_tmp8269:
	vmovaps	64(%rsp), %ymm15
.Ltile_4_1_qall_tmp8270:
.Ltile_4_1_qall_tmp8271:
	vmovaps	(%rsp), %ymm1
.Ltile_4_1_qall_tmp8272:
	vmovaps	160(%rsp), %ymm2
.Ltile_4_1_qall_tmp8273:
.Ltile_4_1_qall_tmp8274:
	vmovaps	%ymm3, 32(%rsp)
.Ltile_4_1_qall_tmp8275:
.Ltile_4_1_qall_tmp8276:
	vmovaps	%ymm0, (%rsp)
.Ltile_4_1_qall_tmp8277:
	vmovaps	%ymm8, 128(%rsp)
.Ltile_4_1_qall_tmp8278:
.Ltile_4_1_qall_tmp8279:
.Ltile_4_1_qall_tmp8280:
.Ltile_4_1_qall_tmp8281:
.Ltile_4_1_qall_tmp8282:
.Ltile_4_1_qall_tmp8283:
.Ltile_4_1_qall_tmp8284:
.Ltile_4_1_qall_tmp8285:
.Ltile_4_1_qall_tmp8286:
	vpbroadcastw	.Ltile_4_1_qall_CPI69_2(%rip), %ymm8
.Ltile_4_1_qall_tmp8287:
	vpmaddwd	%ymm5, %ymm8, %ymm0
	vpaddd	%ymm0, %ymm13, %ymm0
.Ltile_4_1_qall_tmp8288:
	vmovdqa	%ymm0, 96(%rsp)
	vpmaddwd	%ymm6, %ymm8, %ymm0
	vpaddd	%ymm0, %ymm15, %ymm0
.Ltile_4_1_qall_tmp8289:
	vmovdqa	%ymm0, 64(%rsp)
	vpmaddwd	%ymm8, %ymm9, %ymm0
	vpmaddwd	%ymm8, %ymm10, %ymm3
	vpmaddwd	%ymm4, %ymm8, %ymm5
	vpaddd	%ymm1, %ymm0, %ymm15
.Ltile_4_1_qall_tmp8290:
	vpmaddwd	%ymm8, %ymm11, %ymm6
	vpmaddwd	%ymm7, %ymm8, %ymm7
	vpmaddwd	%ymm8, %ymm12, %ymm12
	vpaddd	%ymm2, %ymm3, %ymm4
.Ltile_4_1_qall_tmp8291:
	vmovdqa	-288(%rdi,%rsi,8), %ymm1
.Ltile_4_1_qall_tmp8292:
	vpbroadcastd	12(%rcx,%rsi), %ymm3
.Ltile_4_1_qall_tmp8293:
	vpaddd	32(%rsp), %ymm5, %ymm9
.Ltile_4_1_qall_tmp8294:
	vmovdqa	-256(%rdi,%rsi,8), %ymm13
.Ltile_4_1_qall_tmp8295:
	vpmaddubsw	%ymm3, %ymm13, %ymm10
.Ltile_4_1_qall_tmp8296:
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Ltile_4_1_qall_tmp8297:
	vpaddd	%ymm6, %ymm14, %ymm2
.Ltile_4_1_qall_tmp8298:
	vpbroadcastd	12(%r11,%rsi), %ymm8
.Ltile_4_1_qall_tmp8299:
	vpmaddubsw	%ymm8, %ymm13, %ymm6
.Ltile_4_1_qall_tmp8300:
	vpaddd	(%rsp), %ymm7, %ymm5
.Ltile_4_1_qall_tmp8301:
	vpmaddubsw	%ymm8, %ymm1, %ymm8
.Ltile_4_1_qall_tmp8302:
	vpbroadcastd	12(%r10,%rsi), %ymm14
.Ltile_4_1_qall_tmp8303:
	vpaddd	128(%rsp), %ymm12, %ymm0
.Ltile_4_1_qall_tmp8304:
	vpmaddubsw	%ymm14, %ymm13, %ymm7
.Ltile_4_1_qall_tmp8305:
	vpmaddubsw	%ymm14, %ymm1, %ymm14
.Ltile_4_1_qall_tmp8306:
	vpbroadcastd	12(%rdx,%rsi), %ymm12
.Ltile_4_1_qall_tmp8307:
	vpmaddubsw	%ymm12, %ymm13, %ymm11
.Ltile_4_1_qall_tmp8308:
	vmovdqa	%ymm11, 128(%rsp)
.Ltile_4_1_qall_tmp8309:
	vpmaddubsw	%ymm12, %ymm1, %ymm13
.Ltile_4_1_qall_tmp8310:
	vmovaps	96(%rsp), %ymm1
.Ltile_4_1_qall_tmp8311:
.Ltile_4_1_qall_tmp8312:
	vmovaps	64(%rsp), %ymm11
.Ltile_4_1_qall_tmp8313:
.Ltile_4_1_qall_tmp8314:
.Ltile_4_1_qall_tmp8315:
	vmovaps	%ymm4, 192(%rsp)
	vmovdqa	%ymm9, %ymm4
.Ltile_4_1_qall_tmp8316:
.Ltile_4_1_qall_tmp8317:
	vmovaps	%ymm2, 160(%rsp)
	vmovdqa	%ymm5, %ymm12
.Ltile_4_1_qall_tmp8318:
.Ltile_4_1_qall_tmp8319:
.Ltile_4_1_qall_tmp8320:
	vmovaps	%ymm0, 96(%rsp)
.Ltile_4_1_qall_tmp8321:
.Ltile_4_1_qall_tmp8322:
.Ltile_4_1_qall_tmp8323:
.Ltile_4_1_qall_tmp8324:
.Ltile_4_1_qall_tmp8325:
.Ltile_4_1_qall_tmp8326:
.Ltile_4_1_qall_tmp8327:
.Ltile_4_1_qall_tmp8328:
	vpbroadcastw	.Ltile_4_1_qall_CPI69_2(%rip), %ymm9
.Ltile_4_1_qall_tmp8329:
	vpmaddwd	%ymm3, %ymm9, %ymm0
	vpmaddwd	%ymm9, %ymm10, %ymm10
	vpaddd	%ymm1, %ymm0, %ymm0
.Ltile_4_1_qall_tmp8330:
	vmovdqa	%ymm0, (%rsp)
	vpaddd	%ymm11, %ymm10, %ymm0
.Ltile_4_1_qall_tmp8331:
	vmovdqa	%ymm0, 64(%rsp)
	vpmaddwd	%ymm9, %ymm8, %ymm0
	vpmaddwd	%ymm6, %ymm9, %ymm6
	vpaddd	%ymm0, %ymm15, %ymm0
.Ltile_4_1_qall_tmp8332:
	vmovdqa	%ymm0, 32(%rsp)
	vpmaddwd	%ymm9, %ymm14, %ymm0
	vpmaddwd	%ymm7, %ymm9, %ymm7
	vpmaddwd	%ymm9, %ymm13, %ymm15
	vmovdqa	%ymm9, %ymm13
	vpaddd	192(%rsp), %ymm6, %ymm5
.Ltile_4_1_qall_tmp8333:
	vmovdqa	-224(%rdi,%rsi,8), %ymm8
.Ltile_4_1_qall_tmp8334:
	vpbroadcastd	16(%rcx,%rsi), %ymm1
.Ltile_4_1_qall_tmp8335:
	vpaddd	%ymm4, %ymm0, %ymm4
.Ltile_4_1_qall_tmp8336:
	vmovdqa	-192(%rdi,%rsi,8), %ymm2
.Ltile_4_1_qall_tmp8337:
	vpmaddubsw	%ymm1, %ymm2, %ymm9
.Ltile_4_1_qall_tmp8338:
	vpmaddubsw	%ymm1, %ymm8, %ymm6
.Ltile_4_1_qall_tmp8339:
	vpaddd	160(%rsp), %ymm7, %ymm14
.Ltile_4_1_qall_tmp8340:
	vpbroadcastd	16(%r11,%rsi), %ymm3
.Ltile_4_1_qall_tmp8341:
	vpmaddubsw	%ymm3, %ymm2, %ymm10
.Ltile_4_1_qall_tmp8342:
	vpaddd	%ymm12, %ymm15, %ymm1
.Ltile_4_1_qall_tmp8343:
	vpmaddubsw	%ymm3, %ymm8, %ymm15
.Ltile_4_1_qall_tmp8344:
	vpbroadcastd	16(%r10,%rsi), %ymm3
.Ltile_4_1_qall_tmp8345:
	vpmaddubsw	%ymm3, %ymm2, %ymm11
.Ltile_4_1_qall_tmp8346:
	vpmaddubsw	%ymm3, %ymm8, %ymm3
.Ltile_4_1_qall_tmp8347:
	vpbroadcastd	16(%rdx,%rsi), %ymm0
.Ltile_4_1_qall_tmp8348:
	vpmaddubsw	%ymm0, %ymm2, %ymm12
.Ltile_4_1_qall_tmp8349:
	vpmaddubsw	%ymm0, %ymm8, %ymm7
.Ltile_4_1_qall_tmp8350:
	vmovaps	128(%rsp), %ymm2
.Ltile_4_1_qall_tmp8351:
.Ltile_4_1_qall_tmp8352:
	vpmaddwd	%ymm2, %ymm13, %ymm2
	vpaddd	96(%rsp), %ymm2, %ymm13
.Ltile_4_1_qall_tmp8353:
	vmovaps	(%rsp), %ymm2
.Ltile_4_1_qall_tmp8354:
	vmovaps	64(%rsp), %ymm0
.Ltile_4_1_qall_tmp8355:
.Ltile_4_1_qall_tmp8356:
	vmovaps	32(%rsp), %ymm8
.Ltile_4_1_qall_tmp8357:
.Ltile_4_1_qall_tmp8358:
	vmovaps	%ymm5, 160(%rsp)
.Ltile_4_1_qall_tmp8359:
	vmovaps	%ymm4, 32(%rsp)
.Ltile_4_1_qall_tmp8360:
.Ltile_4_1_qall_tmp8361:
	vmovaps	%ymm1, (%rsp)
.Ltile_4_1_qall_tmp8362:
	vmovaps	%ymm13, 128(%rsp)
.Ltile_4_1_qall_tmp8363:
.Ltile_4_1_qall_tmp8364:
.Ltile_4_1_qall_tmp8365:
.Ltile_4_1_qall_tmp8366:
.Ltile_4_1_qall_tmp8367:
.Ltile_4_1_qall_tmp8368:
.Ltile_4_1_qall_tmp8369:
.Ltile_4_1_qall_tmp8370:
.Ltile_4_1_qall_tmp8371:
	vpbroadcastw	.Ltile_4_1_qall_CPI69_2(%rip), %ymm4
.Ltile_4_1_qall_tmp8372:
	vpmaddwd	%ymm4, %ymm6, %ymm1
	vpaddd	%ymm2, %ymm1, %ymm1
.Ltile_4_1_qall_tmp8373:
	vmovdqa	%ymm1, 96(%rsp)
	vmovdqa	%ymm4, %ymm1
	vpmaddwd	%ymm4, %ymm9, %ymm2
	vpaddd	%ymm0, %ymm2, %ymm0
.Ltile_4_1_qall_tmp8374:
	vmovdqa	%ymm0, 64(%rsp)
	vpmaddwd	%ymm4, %ymm15, %ymm4
	vpmaddwd	%ymm1, %ymm10, %ymm6
	vpmaddwd	%ymm1, %ymm3, %ymm5
	vpaddd	%ymm4, %ymm8, %ymm15
.Ltile_4_1_qall_tmp8375:
	vpmaddwd	%ymm1, %ymm11, %ymm4
	vpmaddwd	%ymm1, %ymm7, %ymm8
	vpmaddwd	%ymm1, %ymm12, %ymm0
	vpaddd	160(%rsp), %ymm6, %ymm3
.Ltile_4_1_qall_tmp8376:
	vmovdqa	-160(%rdi,%rsi,8), %ymm1
.Ltile_4_1_qall_tmp8377:
	vpbroadcastd	20(%rcx,%rsi), %ymm6
.Ltile_4_1_qall_tmp8378:
	vpaddd	32(%rsp), %ymm5, %ymm2
.Ltile_4_1_qall_tmp8379:
	vmovdqa	%ymm2, 32(%rsp)
.Ltile_4_1_qall_tmp8380:
	vmovdqa	-128(%rdi,%rsi,8), %ymm7
.Ltile_4_1_qall_tmp8381:
	vpmaddubsw	%ymm6, %ymm7, %ymm12
.Ltile_4_1_qall_tmp8382:
	vpmaddubsw	%ymm6, %ymm1, %ymm5
.Ltile_4_1_qall_tmp8383:
	vpaddd	%ymm4, %ymm14, %ymm13
.Ltile_4_1_qall_tmp8384:
	vpbroadcastd	20(%r11,%rsi), %ymm14
.Ltile_4_1_qall_tmp8385:
	vpmaddubsw	%ymm14, %ymm7, %ymm6
.Ltile_4_1_qall_tmp8386:
	vpaddd	(%rsp), %ymm8, %ymm2
.Ltile_4_1_qall_tmp8387:
	vpmaddubsw	%ymm14, %ymm1, %ymm8
.Ltile_4_1_qall_tmp8388:
	vpbroadcastd	20(%r10,%rsi), %ymm9
.Ltile_4_1_qall_tmp8389:
	vpaddd	128(%rsp), %ymm0, %ymm0
.Ltile_4_1_qall_tmp8390:
	vpmaddubsw	%ymm9, %ymm7, %ymm11
.Ltile_4_1_qall_tmp8391:
	vpmaddubsw	%ymm9, %ymm1, %ymm9
.Ltile_4_1_qall_tmp8392:
	vpbroadcastd	20(%rdx,%rsi), %ymm10
.Ltile_4_1_qall_tmp8393:
	vpmaddubsw	%ymm10, %ymm7, %ymm4
.Ltile_4_1_qall_tmp8394:
	vmovdqa	%ymm4, 128(%rsp)
.Ltile_4_1_qall_tmp8395:
	vpmaddubsw	%ymm10, %ymm1, %ymm14
.Ltile_4_1_qall_tmp8396:
	vmovaps	96(%rsp), %ymm1
.Ltile_4_1_qall_tmp8397:
.Ltile_4_1_qall_tmp8398:
	vmovaps	64(%rsp), %ymm10
.Ltile_4_1_qall_tmp8399:
.Ltile_4_1_qall_tmp8400:
.Ltile_4_1_qall_tmp8401:
.Ltile_4_1_qall_tmp8402:
	vmovaps	32(%rsp), %ymm4
.Ltile_4_1_qall_tmp8403:
.Ltile_4_1_qall_tmp8404:
.Ltile_4_1_qall_tmp8405:
	vmovaps	%ymm2, (%rsp)
.Ltile_4_1_qall_tmp8406:
	vmovaps	%ymm0, 96(%rsp)
.Ltile_4_1_qall_tmp8407:
.Ltile_4_1_qall_tmp8408:
.Ltile_4_1_qall_tmp8409:
.Ltile_4_1_qall_tmp8410:
.Ltile_4_1_qall_tmp8411:
.Ltile_4_1_qall_tmp8412:
.Ltile_4_1_qall_tmp8413:
.Ltile_4_1_qall_tmp8414:
	vpbroadcastw	.Ltile_4_1_qall_CPI69_2(%rip), %ymm2
.Ltile_4_1_qall_tmp8415:
	vpmaddwd	%ymm2, %ymm5, %ymm0
	vpmaddwd	%ymm2, %ymm12, %ymm7
	vmovdqa	%ymm2, %ymm12
	vpaddd	%ymm1, %ymm0, %ymm0
.Ltile_4_1_qall_tmp8416:
	vmovdqa	%ymm0, 64(%rsp)
	vpaddd	%ymm7, %ymm10, %ymm5
.Ltile_4_1_qall_tmp8417:
	vpmaddwd	%ymm2, %ymm8, %ymm0
	vpmaddwd	%ymm2, %ymm6, %ymm2
	vpaddd	%ymm0, %ymm15, %ymm0
.Ltile_4_1_qall_tmp8418:
	vmovdqa	%ymm0, 32(%rsp)
	vpmaddwd	%ymm12, %ymm9, %ymm0
	vpmaddwd	%ymm12, %ymm11, %ymm7
	vpmaddwd	%ymm12, %ymm14, %ymm8
	vpaddd	%ymm3, %ymm2, %ymm6
.Ltile_4_1_qall_tmp8419:
	vmovdqa	-96(%rdi,%rsi,8), %ymm2
.Ltile_4_1_qall_tmp8420:
	vpbroadcastd	24(%rcx,%rsi), %ymm1
.Ltile_4_1_qall_tmp8421:
	vpaddd	%ymm4, %ymm0, %ymm9
.Ltile_4_1_qall_tmp8422:
	vmovdqa	-64(%rdi,%rsi,8), %ymm3
.Ltile_4_1_qall_tmp8423:
	vpmaddubsw	%ymm1, %ymm3, %ymm0
.Ltile_4_1_qall_tmp8424:
	vmovdqa	%ymm0, 160(%rsp)
.Ltile_4_1_qall_tmp8425:
	vpmaddubsw	%ymm1, %ymm2, %ymm10
.Ltile_4_1_qall_tmp8426:
	vpaddd	%ymm7, %ymm13, %ymm14
.Ltile_4_1_qall_tmp8427:
	vpbroadcastd	24(%r11,%rsi), %ymm1
.Ltile_4_1_qall_tmp8428:
	vpmaddubsw	%ymm1, %ymm3, %ymm15
.Ltile_4_1_qall_tmp8429:
	vpaddd	(%rsp), %ymm8, %ymm4
.Ltile_4_1_qall_tmp8430:
	vpmaddubsw	%ymm1, %ymm2, %ymm11
.Ltile_4_1_qall_tmp8431:
	vpbroadcastd	24(%r10,%rsi), %ymm1
.Ltile_4_1_qall_tmp8432:
	vpmaddubsw	%ymm1, %ymm3, %ymm0
.Ltile_4_1_qall_tmp8433:
	vmovdqa	%ymm0, 192(%rsp)
.Ltile_4_1_qall_tmp8434:
	vpmaddubsw	%ymm1, %ymm2, %ymm7
.Ltile_4_1_qall_tmp8435:
	vpbroadcastd	24(%rdx,%rsi), %ymm8
.Ltile_4_1_qall_tmp8436:
	vpmaddubsw	%ymm8, %ymm3, %ymm12
.Ltile_4_1_qall_tmp8437:
	vpmaddubsw	%ymm8, %ymm2, %ymm13
.Ltile_4_1_qall_tmp8438:
	vmovaps	128(%rsp), %ymm2
.Ltile_4_1_qall_tmp8439:
.Ltile_4_1_qall_tmp8440:
	vpbroadcastw	.Ltile_4_1_qall_CPI69_2(%rip), %ymm8
.Ltile_4_1_qall_tmp8441:
	vpmaddwd	%ymm2, %ymm8, %ymm2
	vpaddd	96(%rsp), %ymm2, %ymm0
.Ltile_4_1_qall_tmp8442:
	vmovaps	64(%rsp), %ymm1
.Ltile_4_1_qall_tmp8443:
	vmovdqa	%ymm5, %ymm3
.Ltile_4_1_qall_tmp8444:
	vmovaps	32(%rsp), %ymm5
.Ltile_4_1_qall_tmp8445:
.Ltile_4_1_qall_tmp8446:
.Ltile_4_1_qall_tmp8447:
	vmovaps	%ymm9, 32(%rsp)
.Ltile_4_1_qall_tmp8448:
	vmovaps	%ymm14, (%rsp)
.Ltile_4_1_qall_tmp8449:
	vmovdqa	%ymm4, %ymm14
.Ltile_4_1_qall_tmp8450:
	vmovaps	%ymm0, 128(%rsp)
.Ltile_4_1_qall_tmp8451:
.Ltile_4_1_qall_tmp8452:
	vmovaps	160(%rsp), %ymm9
.Ltile_4_1_qall_tmp8453:
.Ltile_4_1_qall_tmp8454:
.Ltile_4_1_qall_tmp8455:
.Ltile_4_1_qall_tmp8456:
	vmovaps	192(%rsp), %ymm2
.Ltile_4_1_qall_tmp8457:
.Ltile_4_1_qall_tmp8458:
	vmovdqa	%ymm12, %ymm4
.Ltile_4_1_qall_tmp8459:
	vpmaddwd	%ymm8, %ymm10, %ymm0
	vpaddd	%ymm1, %ymm0, %ymm0
.Ltile_4_1_qall_tmp8460:
	vmovdqa	%ymm0, 96(%rsp)
	vpmaddwd	%ymm8, %ymm9, %ymm0
	vpaddd	%ymm3, %ymm0, %ymm0
.Ltile_4_1_qall_tmp8461:
	vmovdqa	%ymm0, 64(%rsp)
	vpmaddwd	%ymm8, %ymm11, %ymm0
	vpmaddwd	%ymm8, %ymm15, %ymm3
	vpmaddwd	%ymm7, %ymm8, %ymm1
	vpaddd	%ymm5, %ymm0, %ymm9
.Ltile_4_1_qall_tmp8462:
	vpmaddwd	%ymm2, %ymm8, %ymm2
	vpmaddwd	%ymm8, %ymm13, %ymm11
	vpmaddwd	%ymm4, %ymm8, %ymm10
	vpaddd	%ymm6, %ymm3, %ymm13
.Ltile_4_1_qall_tmp8463:
	vmovdqa	-32(%rdi,%rsi,8), %ymm15
.Ltile_4_1_qall_tmp8464:
	vpbroadcastd	28(%rcx,%rsi), %ymm4
.Ltile_4_1_qall_tmp8465:
	vpaddd	32(%rsp), %ymm1, %ymm0
.Ltile_4_1_qall_tmp8466:
	vmovdqa	%ymm0, 192(%rsp)
.Ltile_4_1_qall_tmp8467:
	vmovdqa	(%rdi,%rsi,8), %ymm0
.Ltile_4_1_qall_tmp8468:
	vpmaddubsw	%ymm4, %ymm0, %ymm12
.Ltile_4_1_qall_tmp8469:
	vpmaddubsw	%ymm4, %ymm15, %ymm8
.Ltile_4_1_qall_tmp8470:
	vpaddd	(%rsp), %ymm2, %ymm6
.Ltile_4_1_qall_tmp8471:
	vpbroadcastd	28(%r11,%rsi), %ymm1
.Ltile_4_1_qall_tmp8472:
	vpmaddubsw	%ymm1, %ymm0, %ymm7
.Ltile_4_1_qall_tmp8473:
	vpaddd	%ymm14, %ymm11, %ymm3
.Ltile_4_1_qall_tmp8474:
	vpmaddubsw	%ymm1, %ymm15, %ymm14
.Ltile_4_1_qall_tmp8475:
	vpbroadcastd	28(%r10,%rsi), %ymm11
.Ltile_4_1_qall_tmp8476:
	vpaddd	128(%rsp), %ymm10, %ymm10
.Ltile_4_1_qall_tmp8477:
	vpmaddubsw	%ymm11, %ymm0, %ymm1
.Ltile_4_1_qall_tmp8478:
	vmovdqa	%ymm1, (%rsp)
.Ltile_4_1_qall_tmp8479:
	vpmaddubsw	%ymm11, %ymm15, %ymm4
.Ltile_4_1_qall_tmp8480:
	vpbroadcastd	28(%rdx,%rsi), %ymm5
.Ltile_4_1_qall_tmp8481:
	vpmaddubsw	%ymm5, %ymm15, %ymm15
.Ltile_4_1_qall_tmp8482:
	vpmaddubsw	%ymm5, %ymm0, %ymm2
.Ltile_4_1_qall_tmp8483:
	vmovaps	96(%rsp), %ymm1
.Ltile_4_1_qall_tmp8484:
.Ltile_4_1_qall_tmp8485:
	vmovaps	64(%rsp), %ymm5
.Ltile_4_1_qall_tmp8486:
.Ltile_4_1_qall_tmp8487:
.Ltile_4_1_qall_tmp8488:
	vmovaps	%ymm9, 160(%rsp)
.Ltile_4_1_qall_tmp8489:
	vmovaps	%ymm13, 32(%rsp)
	vmovaps	192(%rsp), %ymm13
.Ltile_4_1_qall_tmp8490:
.Ltile_4_1_qall_tmp8491:
	vmovaps	%ymm6, 64(%rsp)
.Ltile_4_1_qall_tmp8492:
	vmovaps	%ymm3, 96(%rsp)
.Ltile_4_1_qall_tmp8493:
	vmovaps	%ymm10, 128(%rsp)
.Ltile_4_1_qall_tmp8494:
.Ltile_4_1_qall_tmp8495:
	vpbroadcastw	.Ltile_4_1_qall_CPI69_2(%rip), %ymm6
.Ltile_4_1_qall_tmp8496:
	vpmaddwd	%ymm6, %ymm8, %ymm0
	vmovaps	288(%rsp), %ymm8
	vpaddd	%ymm1, %ymm0, %ymm3
.Ltile_4_1_qall_tmp8497:
	vmovaps	256(%rsp), %ymm9
.Ltile_4_1_qall_tmp8498:
.Ltile_4_1_qall_tmp8499:
.Ltile_4_1_qall_tmp8500:
.Ltile_4_1_qall_tmp8501:
	vmovaps	%ymm7, 224(%rsp)
.Ltile_4_1_qall_tmp8502:
	vmovaps	%ymm4, 192(%rsp)
	vmovaps	(%rsp), %ymm11
.Ltile_4_1_qall_tmp8503:
.Ltile_4_1_qall_tmp8504:
.Ltile_4_1_qall_tmp8505:
	vmovaps	%ymm2, (%rsp)
.Ltile_4_1_qall_tmp8506:
	vpmaddwd	%ymm6, %ymm12, %ymm0
	vmovdqa	%ymm6, %ymm1
	vpaddd	%ymm5, %ymm0, %ymm7
.Ltile_4_1_qall_tmp8507:
	vbroadcastss	60(%rcx,%rsi), %ymm0
.Ltile_4_1_qall_tmp8508:
.Ltile_4_1_qall_tmp8509:
	vbroadcastss	.Ltile_4_1_qall_CPI69_1(%rip), %ymm10
.Ltile_4_1_qall_tmp8510:
	vaddps	%ymm3, %ymm10, %ymm5
.Ltile_4_1_qall_tmp8511:
	vfmadd231ps	%ymm5, %ymm0, %ymm9
.Ltile_4_1_qall_tmp8512:
.Ltile_4_1_qall_tmp8513:
	vaddps	%ymm7, %ymm10, %ymm5
.Ltile_4_1_qall_tmp8514:
	vmovaps	320(%rsp), %ymm7
	vfmadd231ps	%ymm5, %ymm0, %ymm8
.Ltile_4_1_qall_tmp8515:
	vpmaddwd	%ymm6, %ymm14, %ymm0
.Ltile_4_1_qall_tmp8516:
	vmovaps	352(%rsp), %ymm6
	vpaddd	160(%rsp), %ymm0, %ymm0
.Ltile_4_1_qall_tmp8517:
	vpmaddwd	224(%rsp), %ymm1, %ymm4
	vpaddd	32(%rsp), %ymm4, %ymm4
.Ltile_4_1_qall_tmp8518:
	vbroadcastss	60(%r11,%rsi), %ymm5
.Ltile_4_1_qall_tmp8519:
.Ltile_4_1_qall_tmp8520:
	vaddps	%ymm0, %ymm10, %ymm0
.Ltile_4_1_qall_tmp8521:
	vfmadd231ps	%ymm0, %ymm5, %ymm7
.Ltile_4_1_qall_tmp8522:
.Ltile_4_1_qall_tmp8523:
	vaddps	%ymm4, %ymm10, %ymm0
.Ltile_4_1_qall_tmp8524:
	vmovaps	416(%rsp), %ymm4
	vfmadd231ps	%ymm0, %ymm5, %ymm6
.Ltile_4_1_qall_tmp8525:
	vmovaps	384(%rsp), %ymm5
.Ltile_4_1_qall_tmp8526:
	vpmaddwd	192(%rsp), %ymm1, %ymm0
.Ltile_4_1_qall_tmp8527:
	vpaddd	%ymm0, %ymm13, %ymm0
.Ltile_4_1_qall_tmp8528:
	vpmaddwd	%ymm1, %ymm11, %ymm2
	vpaddd	64(%rsp), %ymm2, %ymm2
.Ltile_4_1_qall_tmp8529:
	vbroadcastss	60(%r10,%rsi), %ymm3
.Ltile_4_1_qall_tmp8530:
.Ltile_4_1_qall_tmp8531:
	vaddps	%ymm0, %ymm10, %ymm0
.Ltile_4_1_qall_tmp8532:
	vfmadd231ps	%ymm0, %ymm3, %ymm5
.Ltile_4_1_qall_tmp8533:
.Ltile_4_1_qall_tmp8534:
	vaddps	%ymm2, %ymm10, %ymm0
.Ltile_4_1_qall_tmp8535:
	vfmadd231ps	%ymm0, %ymm3, %ymm4
.Ltile_4_1_qall_tmp8536:
	vmovaps	448(%rsp), %ymm3
.Ltile_4_1_qall_tmp8537:
	vpmaddwd	%ymm1, %ymm15, %ymm0
.Ltile_4_1_qall_tmp8538:
	vpaddd	96(%rsp), %ymm0, %ymm0
.Ltile_4_1_qall_tmp8539:
	vpmaddwd	(%rsp), %ymm1, %ymm2
	vpaddd	128(%rsp), %ymm2, %ymm1
.Ltile_4_1_qall_tmp8540:
	vbroadcastss	60(%rdx,%rsi), %ymm2
.Ltile_4_1_qall_tmp8541:
.Ltile_4_1_qall_tmp8542:
	vaddps	%ymm0, %ymm10, %ymm0
.Ltile_4_1_qall_tmp8543:
	vfmadd231ps	%ymm0, %ymm2, %ymm3
.Ltile_4_1_qall_tmp8544:
.Ltile_4_1_qall_tmp8545:
	vaddps	%ymm1, %ymm10, %ymm0
.Ltile_4_1_qall_tmp8546:
	vmovaps	480(%rsp), %ymm1
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Ltile_4_1_qall_tmp8547:
	addq	$64, %rsi
	addl	$-1, %r8d
.Ltile_4_1_qall_tmp8548:
	jne	.Ltile_4_1_qall_BB69_2
.Ltile_4_1_qall_tmp8549:
.Ltile_4_1_qall_BB69_3:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	(%rax), %ymm9, %ymm0
	vmovaps	%ymm0, (%rax)
.Ltile_4_1_qall_tmp8550:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	32(%rax), %ymm8, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Ltile_4_1_qall_tmp8551:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	64(%rax), %ymm7, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Ltile_4_1_qall_tmp8552:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	96(%rax), %ymm6, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Ltile_4_1_qall_tmp8553:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	128(%rax), %ymm5, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Ltile_4_1_qall_tmp8554:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Ltile_4_1_qall_tmp8555:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	192(%rax), %ymm3, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Ltile_4_1_qall_tmp8556:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Ltile_4_1_qall_tmp8557:
	movq	%rbp, %rsp
	popq	%rbp
	vzeroupper
.Ltile_4_1_qall_tmp8558:
	retq
.Ltile_4_1_qall_tmp8559:
.Ltile_4_1_qall_func_end69:
	.p2align 5
.Ltile_4_1_qall_CPI69_1:
	.long	0xcb400000
	.p2align 5
.Ltile_4_1_qall_CPI69_2:
	.short	1
	.p2align 6
	.globl tile_4_1_qn1
tile_4_1_qn1:
.Ltile_4_1_qn1_func_begin69:
	pushq	%rbp
	movq	%rsp, %rbp
	andq	$-32, %rsp
	subq	$416, %rsp
.Ltile_4_1_qn1_tmp7989:
	movq	16(%rbp), %rax
.Ltile_4_1_qn1_tmp7990:
	vxorps	%xmm1, %xmm1, %xmm1
.Ltile_4_1_qn1_tmp7991:
	vxorps	%xmm3, %xmm3, %xmm3
	vxorps	%xmm4, %xmm4, %xmm4
	vxorps	%xmm5, %xmm5, %xmm5
	vxorps	%xmm6, %xmm6, %xmm6
	vxorps	%xmm10, %xmm10, %xmm10
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%ymm0, 128(%rsp)
	vmovaps	%ymm0, 96(%rsp)
.Ltile_4_1_qn1_tmp7992:
	subl	%ecx, %r8d
.Ltile_4_1_qn1_tmp7993:
	jle	.Ltile_4_1_qn1_BB69_3
.Ltile_4_1_qn1_tmp7994:
	shlq	$8, %rdx
.Ltile_4_1_qn1_tmp7995:
	movslq	%ecx, %rcx
.Ltile_4_1_qn1_tmp7996:
	movq	%rcx, %r10
	shlq	$9, %r10
	addq	%r10, %rdi
.Ltile_4_1_qn1_tmp7997:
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
.Ltile_4_1_qn1_tmp7998:
	vpbroadcastw	.Ltile_4_1_qn1_CPI69_2(%rip), %ymm7
	vmovaps	%ymm0, 128(%rsp)
	vmovaps	%ymm0, 96(%rsp)
.Ltile_4_1_qn1_tmp7999:
	.p2align	4
.Ltile_4_1_qn1_BB69_2:
	vmovaps	%ymm10, 192(%rsp)
	vmovaps	%ymm6, 224(%rsp)
	vmovaps	%ymm5, 256(%rsp)
	vmovaps	%ymm4, 288(%rsp)
	vmovaps	%ymm3, 320(%rsp)
	vmovaps	%ymm1, 352(%rsp)
.Ltile_4_1_qn1_tmp8000:
	vpbroadcastd	32(%rcx,%rsi), %ymm5
.Ltile_4_1_qn1_tmp8001:
	vpbroadcastd	32(%r11,%rsi), %ymm6
.Ltile_4_1_qn1_tmp8002:
	vpbroadcastd	32(%r10,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8003:
	vpbroadcastd	32(%rdx,%rsi), %ymm3
.Ltile_4_1_qn1_tmp8004:
	vpbroadcastd	(%rcx,%rsi), %ymm2
.Ltile_4_1_qn1_tmp8005:
	vmovdqa	-480(%rdi,%rsi,8), %ymm8
.Ltile_4_1_qn1_tmp8006:
	vmovdqa	-448(%rdi,%rsi,8), %ymm10
.Ltile_4_1_qn1_tmp8007:
	vmovdqa	-416(%rdi,%rsi,8), %ymm0
	vmovdqa	-384(%rdi,%rsi,8), %ymm1
.Ltile_4_1_qn1_tmp8008:
	vpmaddubsw	%ymm2, %ymm8, %ymm11
.Ltile_4_1_qn1_tmp8009:
	vpmaddubsw	%ymm2, %ymm10, %ymm12
.Ltile_4_1_qn1_tmp8010:
	vpbroadcastd	(%r11,%rsi), %ymm2
.Ltile_4_1_qn1_tmp8011:
	vpmaddubsw	%ymm2, %ymm8, %ymm13
.Ltile_4_1_qn1_tmp8012:
	vpmaddubsw	%ymm2, %ymm10, %ymm14
.Ltile_4_1_qn1_tmp8013:
	vpbroadcastd	(%r10,%rsi), %ymm2
.Ltile_4_1_qn1_tmp8014:
	vpmaddubsw	%ymm2, %ymm8, %ymm15
.Ltile_4_1_qn1_tmp8015:
	vpmaddubsw	%ymm2, %ymm10, %ymm9
.Ltile_4_1_qn1_tmp8016:
	vpbroadcastd	(%rdx,%rsi), %ymm2
.Ltile_4_1_qn1_tmp8017:
	vpmaddubsw	%ymm2, %ymm8, %ymm8
.Ltile_4_1_qn1_tmp8018:
	vmovdqa	%ymm8, 32(%rsp)
.Ltile_4_1_qn1_tmp8019:
	vpmaddubsw	%ymm2, %ymm10, %ymm2
.Ltile_4_1_qn1_tmp8020:
	vmovdqa	%ymm2, (%rsp)
.Ltile_4_1_qn1_tmp8021:
	vpmaddwd	%ymm7, %ymm11, %ymm2
	vpaddd	%ymm5, %ymm2, %ymm2
.Ltile_4_1_qn1_tmp8022:
	vpmaddwd	%ymm7, %ymm12, %ymm8
	vpaddd	%ymm5, %ymm8, %ymm8
.Ltile_4_1_qn1_tmp8023:
	vpmaddwd	%ymm7, %ymm13, %ymm5
	vpaddd	%ymm6, %ymm5, %ymm10
.Ltile_4_1_qn1_tmp8024:
	vpmaddwd	%ymm7, %ymm14, %ymm5
	vpaddd	%ymm6, %ymm5, %ymm11
.Ltile_4_1_qn1_tmp8025:
	vpmaddwd	%ymm7, %ymm15, %ymm5
	vpaddd	%ymm4, %ymm5, %ymm12
.Ltile_4_1_qn1_tmp8026:
	vpmaddwd	%ymm7, %ymm9, %ymm5
	vpaddd	%ymm4, %ymm5, %ymm13
.Ltile_4_1_qn1_tmp8027:
	vpmaddwd	32(%rsp), %ymm7, %ymm4
	vpaddd	%ymm3, %ymm4, %ymm14
.Ltile_4_1_qn1_tmp8028:
	vpmaddwd	(%rsp), %ymm7, %ymm4
	vpaddd	%ymm3, %ymm4, %ymm15
.Ltile_4_1_qn1_tmp8029:
	vpbroadcastd	4(%rcx,%rsi), %ymm3
.Ltile_4_1_qn1_tmp8030:
	vpmaddubsw	%ymm3, %ymm0, %ymm5
.Ltile_4_1_qn1_tmp8031:
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Ltile_4_1_qn1_tmp8032:
	vmovdqa	%ymm3, 160(%rsp)
.Ltile_4_1_qn1_tmp8033:
	vpbroadcastd	4(%r11,%rsi), %ymm3
.Ltile_4_1_qn1_tmp8034:
	vpmaddubsw	%ymm3, %ymm0, %ymm4
.Ltile_4_1_qn1_tmp8035:
	vmovdqa	%ymm4, 64(%rsp)
.Ltile_4_1_qn1_tmp8036:
	vpmaddubsw	%ymm3, %ymm1, %ymm3
.Ltile_4_1_qn1_tmp8037:
	vpbroadcastd	4(%r10,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8038:
	vpmaddubsw	%ymm4, %ymm0, %ymm6
.Ltile_4_1_qn1_tmp8039:
	vmovdqa	%ymm6, 32(%rsp)
.Ltile_4_1_qn1_tmp8040:
	vpmaddubsw	%ymm4, %ymm1, %ymm4
.Ltile_4_1_qn1_tmp8041:
	vpbroadcastd	4(%rdx,%rsi), %ymm9
.Ltile_4_1_qn1_tmp8042:
	vpmaddubsw	%ymm9, %ymm0, %ymm0
.Ltile_4_1_qn1_tmp8043:
	vmovdqa	%ymm0, (%rsp)
.Ltile_4_1_qn1_tmp8044:
	vpmaddubsw	%ymm9, %ymm1, %ymm9
.Ltile_4_1_qn1_tmp8045:
.Ltile_4_1_qn1_tmp8046:
.Ltile_4_1_qn1_tmp8047:
.Ltile_4_1_qn1_tmp8048:
.Ltile_4_1_qn1_tmp8049:
.Ltile_4_1_qn1_tmp8050:
.Ltile_4_1_qn1_tmp8051:
.Ltile_4_1_qn1_tmp8052:
.Ltile_4_1_qn1_tmp8053:
	vpmaddwd	%ymm7, %ymm5, %ymm0
	vpaddd	%ymm2, %ymm0, %ymm6
.Ltile_4_1_qn1_tmp8054:
	vpmaddwd	160(%rsp), %ymm7, %ymm1
	vpaddd	%ymm1, %ymm8, %ymm1
.Ltile_4_1_qn1_tmp8055:
	vpmaddwd	64(%rsp), %ymm7, %ymm2
	vpaddd	%ymm2, %ymm10, %ymm2
.Ltile_4_1_qn1_tmp8056:
	vpmaddwd	%ymm7, %ymm3, %ymm3
.Ltile_4_1_qn1_tmp8057:
	vpaddd	%ymm3, %ymm11, %ymm8
.Ltile_4_1_qn1_tmp8058:
	vpmaddwd	32(%rsp), %ymm7, %ymm3
	vpaddd	%ymm3, %ymm12, %ymm10
.Ltile_4_1_qn1_tmp8059:
	vpmaddwd	%ymm7, %ymm4, %ymm3
	vpaddd	%ymm3, %ymm13, %ymm11
.Ltile_4_1_qn1_tmp8060:
	vpmaddwd	(%rsp), %ymm7, %ymm3
	vpaddd	%ymm3, %ymm14, %ymm12
.Ltile_4_1_qn1_tmp8061:
	vpmaddwd	%ymm7, %ymm9, %ymm3
	vpaddd	%ymm3, %ymm15, %ymm13
.Ltile_4_1_qn1_tmp8062:
	vmovdqa	-352(%rdi,%rsi,8), %ymm3
	vmovdqa	-320(%rdi,%rsi,8), %ymm5
.Ltile_4_1_qn1_tmp8063:
	vpbroadcastd	8(%rcx,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8064:
	vpmaddubsw	%ymm4, %ymm3, %ymm9
.Ltile_4_1_qn1_tmp8065:
	vpmaddubsw	%ymm4, %ymm5, %ymm14
.Ltile_4_1_qn1_tmp8066:
	vpbroadcastd	8(%r11,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8067:
	vpmaddubsw	%ymm4, %ymm3, %ymm15
.Ltile_4_1_qn1_tmp8068:
	vpmaddubsw	%ymm4, %ymm5, %ymm0
.Ltile_4_1_qn1_tmp8069:
	vmovdqa	%ymm0, 32(%rsp)
.Ltile_4_1_qn1_tmp8070:
	vpbroadcastd	8(%r10,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8071:
	vpmaddubsw	%ymm4, %ymm3, %ymm0
.Ltile_4_1_qn1_tmp8072:
	vmovdqa	%ymm0, (%rsp)
.Ltile_4_1_qn1_tmp8073:
	vpmaddubsw	%ymm4, %ymm5, %ymm4
.Ltile_4_1_qn1_tmp8074:
	vpbroadcastd	8(%rdx,%rsi), %ymm0
.Ltile_4_1_qn1_tmp8075:
	vpmaddubsw	%ymm0, %ymm3, %ymm3
.Ltile_4_1_qn1_tmp8076:
	vpmaddubsw	%ymm0, %ymm5, %ymm5
.Ltile_4_1_qn1_tmp8077:
.Ltile_4_1_qn1_tmp8078:
.Ltile_4_1_qn1_tmp8079:
.Ltile_4_1_qn1_tmp8080:
.Ltile_4_1_qn1_tmp8081:
.Ltile_4_1_qn1_tmp8082:
.Ltile_4_1_qn1_tmp8083:
.Ltile_4_1_qn1_tmp8084:
.Ltile_4_1_qn1_tmp8085:
	vpmaddwd	%ymm7, %ymm9, %ymm0
.Ltile_4_1_qn1_tmp8086:
	vpaddd	%ymm6, %ymm0, %ymm9
.Ltile_4_1_qn1_tmp8087:
	vpmaddwd	%ymm7, %ymm14, %ymm6
	vpaddd	%ymm1, %ymm6, %ymm1
.Ltile_4_1_qn1_tmp8088:
	vpmaddwd	%ymm7, %ymm15, %ymm6
	vpaddd	%ymm2, %ymm6, %ymm2
.Ltile_4_1_qn1_tmp8089:
	vpmaddwd	32(%rsp), %ymm7, %ymm6
	vpaddd	%ymm6, %ymm8, %ymm8
.Ltile_4_1_qn1_tmp8090:
	vpmaddwd	(%rsp), %ymm7, %ymm6
	vpaddd	%ymm6, %ymm10, %ymm10
.Ltile_4_1_qn1_tmp8091:
	vpmaddwd	%ymm7, %ymm4, %ymm4
.Ltile_4_1_qn1_tmp8092:
	vpaddd	%ymm4, %ymm11, %ymm11
.Ltile_4_1_qn1_tmp8093:
	vpmaddwd	%ymm7, %ymm3, %ymm3
.Ltile_4_1_qn1_tmp8094:
	vpaddd	%ymm3, %ymm12, %ymm12
.Ltile_4_1_qn1_tmp8095:
	vpmaddwd	%ymm7, %ymm5, %ymm3
	vpaddd	%ymm3, %ymm13, %ymm13
.Ltile_4_1_qn1_tmp8096:
	vmovdqa	-288(%rdi,%rsi,8), %ymm3
	vmovdqa	-256(%rdi,%rsi,8), %ymm5
.Ltile_4_1_qn1_tmp8097:
	vpbroadcastd	12(%rcx,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8098:
	vpmaddubsw	%ymm4, %ymm3, %ymm6
.Ltile_4_1_qn1_tmp8099:
	vpmaddubsw	%ymm4, %ymm5, %ymm14
.Ltile_4_1_qn1_tmp8100:
	vpbroadcastd	12(%r11,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8101:
	vpmaddubsw	%ymm4, %ymm3, %ymm15
.Ltile_4_1_qn1_tmp8102:
	vpmaddubsw	%ymm4, %ymm5, %ymm0
.Ltile_4_1_qn1_tmp8103:
	vmovdqa	%ymm0, 32(%rsp)
.Ltile_4_1_qn1_tmp8104:
	vpbroadcastd	12(%r10,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8105:
	vpmaddubsw	%ymm4, %ymm3, %ymm0
.Ltile_4_1_qn1_tmp8106:
	vmovdqa	%ymm0, (%rsp)
.Ltile_4_1_qn1_tmp8107:
	vpmaddubsw	%ymm4, %ymm5, %ymm4
.Ltile_4_1_qn1_tmp8108:
	vpbroadcastd	12(%rdx,%rsi), %ymm0
.Ltile_4_1_qn1_tmp8109:
	vpmaddubsw	%ymm0, %ymm3, %ymm3
.Ltile_4_1_qn1_tmp8110:
	vpmaddubsw	%ymm0, %ymm5, %ymm5
.Ltile_4_1_qn1_tmp8111:
.Ltile_4_1_qn1_tmp8112:
.Ltile_4_1_qn1_tmp8113:
.Ltile_4_1_qn1_tmp8114:
.Ltile_4_1_qn1_tmp8115:
.Ltile_4_1_qn1_tmp8116:
.Ltile_4_1_qn1_tmp8117:
.Ltile_4_1_qn1_tmp8118:
.Ltile_4_1_qn1_tmp8119:
	vpmaddwd	%ymm7, %ymm6, %ymm0
.Ltile_4_1_qn1_tmp8120:
	vpaddd	%ymm0, %ymm9, %ymm9
.Ltile_4_1_qn1_tmp8121:
	vpmaddwd	%ymm7, %ymm14, %ymm6
.Ltile_4_1_qn1_tmp8122:
	vpaddd	%ymm1, %ymm6, %ymm1
.Ltile_4_1_qn1_tmp8123:
	vpmaddwd	%ymm7, %ymm15, %ymm6
	vpaddd	%ymm2, %ymm6, %ymm2
.Ltile_4_1_qn1_tmp8124:
	vpmaddwd	32(%rsp), %ymm7, %ymm6
	vpaddd	%ymm6, %ymm8, %ymm8
.Ltile_4_1_qn1_tmp8125:
	vpmaddwd	(%rsp), %ymm7, %ymm6
	vpaddd	%ymm6, %ymm10, %ymm10
.Ltile_4_1_qn1_tmp8126:
	vpmaddwd	%ymm7, %ymm4, %ymm4
.Ltile_4_1_qn1_tmp8127:
	vpaddd	%ymm4, %ymm11, %ymm11
.Ltile_4_1_qn1_tmp8128:
	vpmaddwd	%ymm7, %ymm3, %ymm3
.Ltile_4_1_qn1_tmp8129:
	vpaddd	%ymm3, %ymm12, %ymm12
.Ltile_4_1_qn1_tmp8130:
	vpmaddwd	%ymm7, %ymm5, %ymm3
	vpaddd	%ymm3, %ymm13, %ymm13
.Ltile_4_1_qn1_tmp8131:
	vmovdqa	-224(%rdi,%rsi,8), %ymm3
	vmovdqa	-192(%rdi,%rsi,8), %ymm5
.Ltile_4_1_qn1_tmp8132:
	vpbroadcastd	16(%rcx,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8133:
	vpmaddubsw	%ymm4, %ymm3, %ymm6
.Ltile_4_1_qn1_tmp8134:
	vpmaddubsw	%ymm4, %ymm5, %ymm14
.Ltile_4_1_qn1_tmp8135:
	vpbroadcastd	16(%r11,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8136:
	vpmaddubsw	%ymm4, %ymm3, %ymm15
.Ltile_4_1_qn1_tmp8137:
	vpmaddubsw	%ymm4, %ymm5, %ymm0
.Ltile_4_1_qn1_tmp8138:
	vmovdqa	%ymm0, 32(%rsp)
.Ltile_4_1_qn1_tmp8139:
	vpbroadcastd	16(%r10,%rsi), %ymm4
.Ltile_4_1_qn1_tmp8140:
	vpmaddubsw	%ymm4, %ymm3, %ymm0
.Ltile_4_1_qn1_tmp8141:
	vmovdqa	%ymm0, (%rsp)
.Ltile_4_1_qn1_tmp8142:
	vpmaddubsw	%ymm4, %ymm5, %ymm4
.Ltile_4_1_qn1_tmp8143:
	vpbroadcastd	16(%rdx,%rsi), %ymm0
.Ltile_4_1_qn1_tmp8144:
	vpmaddubsw	%ymm0, %ymm3, %ymm3
.Ltile_4_1_qn1_tmp8145:
	vpmaddubsw	%ymm0, %ymm5, %ymm5
.Ltile_4_1_qn1_tmp8146:
.Ltile_4_1_qn1_tmp8147:
.Ltile_4_1_qn1_tmp8148:
.Ltile_4_1_qn1_tmp8149:
.Ltile_4_1_qn1_tmp8150:
.Ltile_4_1_qn1_tmp8151:
.Ltile_4_1_qn1_tmp8152:
.Ltile_4_1_qn1_tmp8153:
.Ltile_4_1_qn1_tmp8154:
	vpmaddwd	%ymm7, %ymm6, %ymm0
.Ltile_4_1_qn1_tmp8155:
	vpaddd	%ymm0, %ymm9, %ymm0
.Ltile_4_1_qn1_tmp8156:
	vpmaddwd	%ymm7, %ymm14, %ymm6
.Ltile_4_1_qn1_tmp8157:
	vpaddd	%ymm1, %ymm6, %ymm1
.Ltile_4_1_qn1_tmp8158:
	vpmaddwd	%ymm7, %ymm15, %ymm6
	vpaddd	%ymm2, %ymm6, %ymm2
.Ltile_4_1_qn1_tmp8159:
	vpmaddwd	32(%rsp), %ymm7, %ymm6
	vpaddd	%ymm6, %ymm8, %ymm8
.Ltile_4_1_qn1_tmp8160:
	vpmaddwd	(%rsp), %ymm7, %ymm6
	vpaddd	%ymm6, %ymm10, %ymm10
.Ltile_4_1_qn1_tmp8161:
	vpmaddwd	%ymm7, %ymm4, %ymm4
.Ltile_4_1_qn1_tmp8162:
	vpaddd	%ymm4, %ymm11, %ymm11
.Ltile_4_1_qn1_tmp8163:
	vpmaddwd	%ymm7, %ymm3, %ymm3
.Ltile_4_1_qn1_tmp8164:
	vpaddd	%ymm3, %ymm12, %ymm12
.Ltile_4_1_qn1_tmp8165:
	vpmaddwd	%ymm7, %ymm5, %ymm3
	vpaddd	%ymm3, %ymm13, %ymm13
.Ltile_4_1_qn1_tmp8166:
	vmovdqa	-160(%rdi,%rsi,8), %ymm3
	vmovdqa	-128(%rdi,%rsi,8), %ymm4
.Ltile_4_1_qn1_tmp8167:
	vpbroadcastd	20(%rcx,%rsi), %ymm5
.Ltile_4_1_qn1_tmp8168:
	vpmaddubsw	%ymm5, %ymm3, %ymm6
.Ltile_4_1_qn1_tmp8169:
	vpmaddubsw	%ymm5, %ymm4, %ymm9
.Ltile_4_1_qn1_tmp8170:
	vpbroadcastd	20(%r11,%rsi), %ymm5
.Ltile_4_1_qn1_tmp8171:
	vpmaddubsw	%ymm5, %ymm3, %ymm14
.Ltile_4_1_qn1_tmp8172:
	vpmaddubsw	%ymm5, %ymm4, %ymm5
.Ltile_4_1_qn1_tmp8173:
	vmovdqa	%ymm5, 160(%rsp)
.Ltile_4_1_qn1_tmp8174:
	vpbroadcastd	20(%r10,%rsi), %ymm15
.Ltile_4_1_qn1_tmp8175:
	vpmaddubsw	%ymm15, %ymm3, %ymm5
.Ltile_4_1_qn1_tmp8176:
	vmovdqa	%ymm5, 64(%rsp)
.Ltile_4_1_qn1_tmp8177:
	vpmaddubsw	%ymm15, %ymm4, %ymm15
.Ltile_4_1_qn1_tmp8178:
	vmovdqa	%ymm15, (%rsp)
.Ltile_4_1_qn1_tmp8179:
	vpbroadcastd	20(%rdx,%rsi), %ymm15
.Ltile_4_1_qn1_tmp8180:
	vpmaddubsw	%ymm15, %ymm3, %ymm3
.Ltile_4_1_qn1_tmp8181:
	vmovdqa	%ymm3, 32(%rsp)
.Ltile_4_1_qn1_tmp8182:
	vpmaddubsw	%ymm15, %ymm4, %ymm4
.Ltile_4_1_qn1_tmp8183:
.Ltile_4_1_qn1_tmp8184:
.Ltile_4_1_qn1_tmp8185:
.Ltile_4_1_qn1_tmp8186:
.Ltile_4_1_qn1_tmp8187:
.Ltile_4_1_qn1_tmp8188:
.Ltile_4_1_qn1_tmp8189:
.Ltile_4_1_qn1_tmp8190:
.Ltile_4_1_qn1_tmp8191:
	vpmaddwd	%ymm7, %ymm6, %ymm3
	vpaddd	%ymm0, %ymm3, %ymm3
.Ltile_4_1_qn1_tmp8192:
	vpmaddwd	%ymm7, %ymm9, %ymm0
	vpaddd	%ymm1, %ymm0, %ymm1
.Ltile_4_1_qn1_tmp8193:
	vpmaddwd	%ymm7, %ymm14, %ymm0
	vpaddd	%ymm2, %ymm0, %ymm15
.Ltile_4_1_qn1_tmp8194:
	vpmaddwd	160(%rsp), %ymm7, %ymm0
	vpaddd	%ymm0, %ymm8, %ymm14
.Ltile_4_1_qn1_tmp8195:
	vpmaddwd	64(%rsp), %ymm7, %ymm0
	vpaddd	%ymm0, %ymm10, %ymm10
.Ltile_4_1_qn1_tmp8196:
	vpmaddwd	(%rsp), %ymm7, %ymm0
	vpaddd	%ymm0, %ymm11, %ymm0
.Ltile_4_1_qn1_tmp8197:
	vmovdqa	%ymm0, (%rsp)
.Ltile_4_1_qn1_tmp8198:
	vpmaddwd	32(%rsp), %ymm7, %ymm2
	vpaddd	%ymm2, %ymm12, %ymm8
.Ltile_4_1_qn1_tmp8199:
	vpmaddwd	%ymm7, %ymm4, %ymm2
	vpaddd	%ymm2, %ymm13, %ymm11
.Ltile_4_1_qn1_tmp8200:
	vmovdqa	-96(%rdi,%rsi,8), %ymm2
	vmovdqa	-64(%rdi,%rsi,8), %ymm4
.Ltile_4_1_qn1_tmp8201:
	vpbroadcastd	24(%rcx,%rsi), %ymm5
.Ltile_4_1_qn1_tmp8202:
	vpmaddubsw	%ymm5, %ymm2, %ymm9
.Ltile_4_1_qn1_tmp8203:
	vpmaddubsw	%ymm5, %ymm4, %ymm12
.Ltile_4_1_qn1_tmp8204:
	vpbroadcastd	24(%r11,%rsi), %ymm5
.Ltile_4_1_qn1_tmp8205:
	vpmaddubsw	%ymm5, %ymm2, %ymm13
.Ltile_4_1_qn1_tmp8206:
	vpmaddubsw	%ymm5, %ymm4, %ymm5
.Ltile_4_1_qn1_tmp8207:
	vpbroadcastd	24(%r10,%rsi), %ymm6
.Ltile_4_1_qn1_tmp8208:
	vpmaddubsw	%ymm6, %ymm2, %ymm0
.Ltile_4_1_qn1_tmp8209:
	vmovdqa	%ymm0, 64(%rsp)
.Ltile_4_1_qn1_tmp8210:
	vpmaddubsw	%ymm6, %ymm4, %ymm6
.Ltile_4_1_qn1_tmp8211:
	vpbroadcastd	24(%rdx,%rsi), %ymm0
.Ltile_4_1_qn1_tmp8212:
	vpmaddubsw	%ymm0, %ymm2, %ymm2
.Ltile_4_1_qn1_tmp8213:
	vmovdqa	%ymm2, 32(%rsp)
.Ltile_4_1_qn1_tmp8214:
	vpmaddubsw	%ymm0, %ymm4, %ymm4
.Ltile_4_1_qn1_tmp8215:
.Ltile_4_1_qn1_tmp8216:
	vpmaddwd	%ymm7, %ymm9, %ymm0
.Ltile_4_1_qn1_tmp8217:
	vpaddd	%ymm3, %ymm0, %ymm2
.Ltile_4_1_qn1_tmp8218:
	vpmaddwd	%ymm7, %ymm12, %ymm0
	vpaddd	%ymm1, %ymm0, %ymm1
.Ltile_4_1_qn1_tmp8219:
	vpmaddwd	%ymm7, %ymm13, %ymm0
	vpaddd	%ymm0, %ymm15, %ymm13
.Ltile_4_1_qn1_tmp8220:
.Ltile_4_1_qn1_tmp8221:
	vpmaddwd	%ymm7, %ymm5, %ymm0
	vmovaps	256(%rsp), %ymm5
.Ltile_4_1_qn1_tmp8222:
	vpaddd	%ymm0, %ymm14, %ymm14
.Ltile_4_1_qn1_tmp8223:
	vpmaddwd	64(%rsp), %ymm7, %ymm0
	vpaddd	%ymm0, %ymm10, %ymm12
.Ltile_4_1_qn1_tmp8224:
	vmovaps	(%rsp), %ymm3
.Ltile_4_1_qn1_tmp8225:
.Ltile_4_1_qn1_tmp8226:
.Ltile_4_1_qn1_tmp8227:
.Ltile_4_1_qn1_tmp8228:
.Ltile_4_1_qn1_tmp8229:
.Ltile_4_1_qn1_tmp8230:
.Ltile_4_1_qn1_tmp8231:
	vpmaddwd	%ymm7, %ymm6, %ymm0
	vmovaps	224(%rsp), %ymm6
.Ltile_4_1_qn1_tmp8232:
	vpaddd	%ymm3, %ymm0, %ymm15
.Ltile_4_1_qn1_tmp8233:
.Ltile_4_1_qn1_tmp8234:
.Ltile_4_1_qn1_tmp8235:
	vpmaddwd	32(%rsp), %ymm7, %ymm0
	vpaddd	%ymm0, %ymm8, %ymm3
.Ltile_4_1_qn1_tmp8236:
	vpmaddwd	%ymm7, %ymm4, %ymm0
	vmovaps	288(%rsp), %ymm4
.Ltile_4_1_qn1_tmp8237:
	vpaddd	%ymm0, %ymm11, %ymm11
.Ltile_4_1_qn1_tmp8238:
.Ltile_4_1_qn1_tmp8239:
	vmovaps	%ymm3, (%rsp)
.Ltile_4_1_qn1_tmp8240:
	vmovdqa	-32(%rdi,%rsi,8), %ymm8
.Ltile_4_1_qn1_tmp8241:
	vpbroadcastd	28(%rcx,%rsi), %ymm3
.Ltile_4_1_qn1_tmp8242:
	vpmaddubsw	%ymm3, %ymm8, %ymm0
.Ltile_4_1_qn1_tmp8243:
	vpmaddwd	%ymm7, %ymm0, %ymm0
.Ltile_4_1_qn1_tmp8244:
	vpaddd	%ymm2, %ymm0, %ymm2
.Ltile_4_1_qn1_tmp8245:
	vmovdqa	(%rdi,%rsi,8), %ymm0
.Ltile_4_1_qn1_tmp8246:
	vpmaddubsw	%ymm3, %ymm0, %ymm3
.Ltile_4_1_qn1_tmp8247:
	vpmaddwd	%ymm7, %ymm3, %ymm3
	vpaddd	%ymm1, %ymm3, %ymm1
.Ltile_4_1_qn1_tmp8248:
	vbroadcastss	60(%rcx,%rsi), %ymm3
.Ltile_4_1_qn1_tmp8249:
.Ltile_4_1_qn1_tmp8250:
	vbroadcastss	.Ltile_4_1_qn1_CPI69_1(%rip), %ymm9
.Ltile_4_1_qn1_tmp8251:
	vaddps	%ymm2, %ymm9, %ymm2
.Ltile_4_1_qn1_tmp8252:
	vmovaps	96(%rsp), %ymm10
	vfmadd231ps	%ymm2, %ymm3, %ymm10
.Ltile_4_1_qn1_tmp8253:
	vmovaps	%ymm10, 96(%rsp)
.Ltile_4_1_qn1_tmp8254:
.Ltile_4_1_qn1_tmp8255:
	vaddps	%ymm1, %ymm9, %ymm1
.Ltile_4_1_qn1_tmp8256:
	vmovaps	128(%rsp), %ymm2
	vfmadd231ps	%ymm1, %ymm3, %ymm2
.Ltile_4_1_qn1_tmp8257:
	vmovaps	%ymm2, 128(%rsp)
.Ltile_4_1_qn1_tmp8258:
	vpbroadcastd	28(%r11,%rsi), %ymm1
.Ltile_4_1_qn1_tmp8259:
	vpmaddubsw	%ymm1, %ymm8, %ymm2
.Ltile_4_1_qn1_tmp8260:
	vpmaddwd	%ymm7, %ymm2, %ymm2
	vpaddd	%ymm2, %ymm13, %ymm2
.Ltile_4_1_qn1_tmp8261:
	vpmaddubsw	%ymm1, %ymm0, %ymm1
.Ltile_4_1_qn1_tmp8262:
	vpmaddwd	%ymm7, %ymm1, %ymm1
	vpaddd	%ymm1, %ymm14, %ymm1
.Ltile_4_1_qn1_tmp8263:
	vbroadcastss	60(%r11,%rsi), %ymm3
.Ltile_4_1_qn1_tmp8264:
.Ltile_4_1_qn1_tmp8265:
	vaddps	%ymm2, %ymm9, %ymm2
.Ltile_4_1_qn1_tmp8266:
	vmovaps	192(%rsp), %ymm10
	vfmadd231ps	%ymm2, %ymm3, %ymm10
.Ltile_4_1_qn1_tmp8267:
.Ltile_4_1_qn1_tmp8268:
	vaddps	%ymm1, %ymm9, %ymm1
.Ltile_4_1_qn1_tmp8269:
	vfmadd231ps	%ymm1, %ymm3, %ymm6
.Ltile_4_1_qn1_tmp8270:
	vpbroadcastd	28(%r10,%rsi), %ymm1
.Ltile_4_1_qn1_tmp8271:
	vpmaddubsw	%ymm1, %ymm8, %ymm2
.Ltile_4_1_qn1_tmp8272:
	vpmaddwd	%ymm7, %ymm2, %ymm2
	vpaddd	%ymm2, %ymm12, %ymm2
.Ltile_4_1_qn1_tmp8273:
	vpmaddubsw	%ymm1, %ymm0, %ymm1
.Ltile_4_1_qn1_tmp8274:
	vpmaddwd	%ymm7, %ymm1, %ymm1
	vpaddd	%ymm1, %ymm15, %ymm1
.Ltile_4_1_qn1_tmp8275:
	vbroadcastss	60(%r10,%rsi), %ymm3
.Ltile_4_1_qn1_tmp8276:
.Ltile_4_1_qn1_tmp8277:
	vaddps	%ymm2, %ymm9, %ymm2
.Ltile_4_1_qn1_tmp8278:
	vfmadd231ps	%ymm2, %ymm3, %ymm5
.Ltile_4_1_qn1_tmp8279:
.Ltile_4_1_qn1_tmp8280:
	vaddps	%ymm1, %ymm9, %ymm1
.Ltile_4_1_qn1_tmp8281:
	vfmadd231ps	%ymm1, %ymm3, %ymm4
.Ltile_4_1_qn1_tmp8282:
	vmovaps	320(%rsp), %ymm3
.Ltile_4_1_qn1_tmp8283:
	vpbroadcastd	28(%rdx,%rsi), %ymm1
.Ltile_4_1_qn1_tmp8284:
	vpmaddubsw	%ymm1, %ymm0, %ymm0
.Ltile_4_1_qn1_tmp8285:
	vpmaddubsw	%ymm1, %ymm8, %ymm1
.Ltile_4_1_qn1_tmp8286:
	vpmaddwd	%ymm7, %ymm1, %ymm1
	vpaddd	(%rsp), %ymm1, %ymm1
.Ltile_4_1_qn1_tmp8287:
	vpmaddwd	%ymm7, %ymm0, %ymm0
.Ltile_4_1_qn1_tmp8288:
	vpaddd	%ymm0, %ymm11, %ymm0
.Ltile_4_1_qn1_tmp8289:
	vbroadcastss	60(%rdx,%rsi), %ymm2
.Ltile_4_1_qn1_tmp8290:
.Ltile_4_1_qn1_tmp8291:
	vaddps	%ymm1, %ymm9, %ymm1
.Ltile_4_1_qn1_tmp8292:
	vfmadd231ps	%ymm1, %ymm2, %ymm3
.Ltile_4_1_qn1_tmp8293:
	vmovaps	352(%rsp), %ymm1
.Ltile_4_1_qn1_tmp8294:
.Ltile_4_1_qn1_tmp8295:
	vaddps	%ymm0, %ymm9, %ymm0
.Ltile_4_1_qn1_tmp8296:
	vfmadd231ps	%ymm0, %ymm2, %ymm1
.Ltile_4_1_qn1_tmp8297:
	addq	$64, %rsi
	addl	$-1, %r8d
.Ltile_4_1_qn1_tmp8298:
	jne	.Ltile_4_1_qn1_BB69_2
.Ltile_4_1_qn1_tmp8299:
.Ltile_4_1_qn1_BB69_3:
	vmovaps	(%r9), %ymm0
	vmovaps	96(%rsp), %ymm2
	vfmadd213ps	(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, (%rax)
.Ltile_4_1_qn1_tmp8300:
	vmovaps	32(%r9), %ymm0
	vmovaps	128(%rsp), %ymm2
	vfmadd213ps	32(%rax), %ymm2, %ymm0
	vmovaps	%ymm0, 32(%rax)
.Ltile_4_1_qn1_tmp8301:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	64(%rax), %ymm10, %ymm0
	vmovaps	%ymm0, 64(%rax)
.Ltile_4_1_qn1_tmp8302:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	96(%rax), %ymm6, %ymm0
	vmovaps	%ymm0, 96(%rax)
.Ltile_4_1_qn1_tmp8303:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	128(%rax), %ymm5, %ymm0
	vmovaps	%ymm0, 128(%rax)
.Ltile_4_1_qn1_tmp8304:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	160(%rax), %ymm4, %ymm0
	vmovaps	%ymm0, 160(%rax)
.Ltile_4_1_qn1_tmp8305:
	vmovaps	(%r9), %ymm0
	vfmadd213ps	192(%rax), %ymm3, %ymm0
	vmovaps	%ymm0, 192(%rax)
.Ltile_4_1_qn1_tmp8306:
	vmovaps	32(%r9), %ymm0
	vfmadd213ps	224(%rax), %ymm1, %ymm0
	vmovaps	%ymm0, 224(%rax)
.Ltile_4_1_qn1_tmp8307:
	movq	%rbp, %rsp
.Ltile_4_1_qn1_tmp8308:
	popq	%rbp
	vzeroupper
.Ltile_4_1_qn1_tmp8309:
	retq
.Ltile_4_1_qn1_tmp8310:
.Ltile_4_1_qn1_func_end69:
	.p2align 5
.Ltile_4_1_qn1_CPI69_1:
	.long	0xcb400000
	.p2align 5
.Ltile_4_1_qn1_CPI69_2:
	.short	1
