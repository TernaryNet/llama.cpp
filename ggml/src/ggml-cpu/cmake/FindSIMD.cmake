include(CheckCSourceRuns)

set(AVX_CODE "
    #include <immintrin.h>
    int main()
    {
        __m256 a;
        a = _mm256_set1_ps(0);
        return 0;
    }
")

set(AVX512_CODE "
    #include <immintrin.h>
    int main()
    {
        __m512i a = _mm512_set_epi8(0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0);
        __m512i b = a;
        __mmask64 equality_mask = _mm512_cmp_epi8_mask(a, b, _MM_CMPINT_EQ);
        return 0;
    }
")

set(AVX2_CODE "
    #include <immintrin.h>
    int main()
    {
        __m256i a = {0};
        a = _mm256_abs_epi16(a);
        __m256i x;
        _mm256_extract_epi64(x, 0); // we rely on this in our AVX2 code
        return 0;
    }
")

set(FMA_CODE "
    #include <immintrin.h>
    int main()
    {
        __m256 acc = _mm256_setzero_ps();
        const __m256 d = _mm256_setzero_ps();
        const __m256 p = _mm256_setzero_ps();
        acc = _mm256_fmadd_ps( d, p, acc );
        return 0;
    }
")

# fork: extensions that MSVC has no flag and defines no macro for. The programs return 0 only if the instruction has given the
# right result
set(AVX512_VBMI_CODE "
    #include <immintrin.h>
    int main(int argc, char ** argv)
    {
        __m512i a = _mm512_set1_epi8((char) argc);
        __m512i b = _mm512_permutexvar_epi8(a, _mm512_add_epi8(a, a));
        (void) argv;
        return _mm512_cmpeq_epi8_mask(b, _mm512_set1_epi8((char) (2*argc))) == 0xFFFFFFFFFFFFFFFFULL ? 0 : 1;
    }
")

set(AVX512_VNNI_CODE "
    #include <immintrin.h>
    int main(int argc, char ** argv)
    {
        __m512i a = _mm512_set1_epi8((char) argc);
        __m512i s = _mm512_dpbusd_epi32(_mm512_set1_epi32(argc), a, a);
        (void) argv;
        return _mm512_cmpeq_epi32_mask(s, _mm512_set1_epi32(argc + 4*argc*argc)) == 0xFFFF ? 0 : 1;
    }
")

# (AMD's processors alone: Intel's do half the products of the F32 kernel in the same time with it)
set(AVX512_BF16_CODE "
    #include <immintrin.h>
    #include <intrin.h>
    int main(int argc, char ** argv)
    {
        int id[4];
        __m512 s;
        __m512bh one = _mm512_set1_epi16(0x3F80);
        (void) argv;
        __cpuid(id, 0);
        if (id[1] != 0x68747541 || id[3] != 0x69746E65 || id[2] != 0x444D4163) return 1; /* AuthenticAMD */
        s = _mm512_dpbf16_ps(_mm512_set1_ps((float) argc), one, one);
        return _mm512_cmp_ps_mask(s, _mm512_set1_ps((float) argc + 2.0f), _CMP_EQ_OQ) == 0xFFFF ? 0 : 1;
    }
")

set(AVX_VNNI_CODE "
    #include <immintrin.h>
    int main(int argc, char ** argv)
    {
        __m256i a = _mm256_set1_epi8((char) argc);
        __m256i s = _mm256_dpbusd_avx_epi32(_mm256_set1_epi32(argc), a, a);
        (void) argv;
        return _mm256_movemask_epi8(_mm256_cmpeq_epi32(s, _mm256_set1_epi32(argc + 4*argc*argc))) == -1 ? 0 : 1;
    }
")

macro(check_sse type flags)
    set(__FLAG_I 1)
    set(CMAKE_REQUIRED_FLAGS_SAVE ${CMAKE_REQUIRED_FLAGS})
    foreach (__FLAG ${flags})
        if (NOT ${type}_FOUND)
            set(CMAKE_REQUIRED_FLAGS ${__FLAG})
            check_c_source_runs("${${type}_CODE}" HAS_${type}_${__FLAG_I})
            if (HAS_${type}_${__FLAG_I})
                set(${type}_FOUND TRUE CACHE BOOL "${type} support")
                set(${type}_FLAGS "${__FLAG}" CACHE STRING "${type} flags")
            endif()
            math(EXPR __FLAG_I "${__FLAG_I}+1")
        endif()
    endforeach()
    set(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_SAVE})

    if (NOT ${type}_FOUND)
        set(${type}_FOUND FALSE CACHE BOOL "${type} support")
        set(${type}_FLAGS "" CACHE STRING "${type} flags")
    endif()

    mark_as_advanced(${type}_FOUND ${type}_FLAGS)
endmacro()

# flags are for MSVC only!
check_sse("AVX" " ;/arch:AVX")
if (NOT ${AVX_FOUND})
    set(GGML_AVX OFF)
else()
    set(GGML_AVX ON)
endif()

check_sse("AVX2" " ;/arch:AVX2")
check_sse("FMA" " ;/arch:AVX2")
if ((NOT ${AVX2_FOUND}) OR (NOT ${FMA_FOUND}))
    set(GGML_AVX2 OFF)
else()
    set(GGML_AVX2 ON)
endif()

check_sse("AVX512" " ;/arch:AVX512")
if (NOT ${AVX512_FOUND})
    set(GGML_AVX512 OFF)
else()
    set(GGML_AVX512 ON)
endif()

# fork
if (${AVX512_FOUND})
    check_sse("AVX512_VBMI" "/arch:AVX512")
    check_sse("AVX512_VNNI" "/arch:AVX512")
    check_sse("AVX512_BF16" "/arch:AVX512")
    set(GGML_AVX512_VBMI ${AVX512_VBMI_FOUND})
    set(GGML_AVX512_VNNI ${AVX512_VNNI_FOUND})
    set(GGML_AVX512_BF16 ${AVX512_BF16_FOUND})
endif()
if (${AVX2_FOUND})
    check_sse("AVX_VNNI" "/arch:AVX2")
    set(GGML_AVX_VNNI ${AVX_VNNI_FOUND})
endif()
