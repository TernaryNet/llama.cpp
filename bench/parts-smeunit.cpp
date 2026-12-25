// mac/sme_probe.cpp, the costs of the SME2 unit's instructions, as a part: a build with -DBENCH_PARTS=smeunit and SME2 in its flags
// (-march=armv8.5-a+dotprod+i8mm+bf16+sme2) shows that the compiler takes it, on any machine; where the processor has SME2 it runs as well.
#include <cstdio>

#define main sme_probe_main
#include "mac/sme_probe.cpp"
#undef main

#if defined(__APPLE__)
#include <sys/sysctl.h>
static bool has_sme2() {
    int    v = 0;
    size_t n = sizeof(v);
    return sysctlbyname("hw.optional.arm.FEAT_SME2", &v, &n, nullptr, 0) == 0 && v != 0;
}
#elif defined(__linux__)
#include <sys/auxv.h>
static bool has_sme2() {
    return ((getauxval(AT_HWCAP2) >> 37) & 1) != 0;  // HWCAP2_SME2
}
#else
static bool has_sme2() { return false; }
#endif

void bench_parts(const char * label);
void bench_parts(const char * label) {
    if (!has_sme2()) {
        printf("%s: no SME2 in this processor, the probe is built only\n", label);
        return;
    }
    char name[] = "sme_probe", one[] = "1";
    char * argv[] = { name, one, nullptr };
    sme_probe_main(2, argv);
}
