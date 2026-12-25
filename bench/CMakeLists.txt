cmake_minimum_required(VERSION 3.14)
project(bench-cpu-ops C CXX)

# the timing program against the ggml of one source tree:
#   cmake -S bench -B build -DGGML_DIR=/path/to/tree/ggml && cmake --build build --target bench-cpu-ops
set(GGML_DIR "" CACHE PATH "the ggml directory of the source tree to time")
if (NOT GGML_DIR OR NOT EXISTS "${GGML_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "set GGML_DIR to the ggml directory of a source tree")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# compile definitions for the tree's libraries and the program, separated by ':' (like -DBENCH_DEFS=A=1:B=2);
# BENCH_DEFS_ALL is a second list, for the definitions that every build of a comparison gets
set(BENCH_DEFS "" CACHE STRING "compile definitions, separated by ':'")
set(BENCH_DEFS_ALL "" CACHE STRING "more compile definitions, separated by ':'")
foreach (list IN ITEMS "${BENCH_DEFS}" "${BENCH_DEFS_ALL}")
    if (list)
        string(REPLACE ":" ";" bench_defs "${list}")
        add_compile_definitions(${bench_defs})
    endif()
endforeach()

# as a llama.cpp build has it: the matrix kernels of llamafile are part of the CPU backend unless turned off
if (NOT DEFINED GGML_LLAMAFILE)
    set(GGML_LLAMAFILE_DEFAULT ON)
endif()

# read by the workflow alone: whether it installs clang's OpenMP runtime
set(BENCH_LIBOMP OFF CACHE BOOL "clang builds with LLVM's OpenMP")

add_subdirectory("${GGML_DIR}" ggml)

add_executable(bench-cpu-ops bench-cpu-ops.cpp probe-i8mm.cpp)
target_link_libraries(bench-cpu-ops PRIVATE ggml ggml-cpu ggml-base)

# the weight types differ from tree to tree: the tree's header says which of these it has
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES "${GGML_DIR}/include")
foreach (type IN ITEMS U27_2 T3_4 U9_2 P5_4 T3_7)
    check_cxx_source_compiles("#include \"ggml.h\"\nint main() { return (int) GGML_TYPE_${type}; }" BENCH_HAS_${type})
    if (BENCH_HAS_${type})
        target_compile_definitions(bench-cpu-ops PRIVATE BENCH_HAS_${type}=1)
    endif()
endforeach()
# the types of the common cases: the cases of one that a tree lacks are left out (run_product)
foreach (type IN ITEMS P5_1 T3_1 T3_2 T3_3 U9_1 U27_1 U81_1)
    check_cxx_source_compiles("#include \"ggml.h\"\nint main() { return (int) GGML_TYPE_${type}; }" BENCH_HAS_${type})
    if (NOT BENCH_HAS_${type})
        target_compile_definitions(bench-cpu-ops PRIVATE GGML_TYPE_${type}=GGML_TYPE_COUNT)
    endif()
endforeach()
# the same for one operation
check_cxx_source_compiles("#include \"ggml.h\"\nint main() { decltype(&ggml_gated_delta_net_ext) f = nullptr; return f != nullptr; }" BENCH_HAS_DELTA_NET)
if (BENCH_HAS_DELTA_NET)
    target_compile_definitions(bench-cpu-ops PRIVATE BENCH_HAS_DELTA_NET=1)
endif()
check_cxx_source_compiles("#include \"ggml.h\"
int main() { decltype(&ggml_mul_mat_id_ext) f = nullptr; decltype(&ggml_swiglu_clamp) g = nullptr; return f != nullptr || g != nullptr || (int) GGML_TYPE_P5_1 + (int) GGML_TYPE_T3_3 + (int) GGML_HINT_SRC0_IS_HADAMARD == 0; }" BENCH_HAS_LAYERS)
if (BENCH_HAS_LAYERS)
    target_compile_definitions(bench-cpu-ops PRIVATE BENCH_HAS_LAYERS=1)
endif()
unset(CMAKE_REQUIRED_INCLUDES)

# The pieces of one kernel file alone (the group "parts"): -DBENCH_PARTS=repack or attn compiles parts-<name>.cpp into
# the CPU backend, where it gets the flags and the header files of the tree's own sources
set(BENCH_PARTS "" CACHE STRING "the kernel file whose pieces the group parts times")
if (BENCH_PARTS)
    target_sources(ggml-cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/parts-${BENCH_PARTS}.cpp")
    target_compile_definitions(bench-cpu-ops PRIVATE BENCH_HAS_PARTS=1)
endif()

# the probe of the core uses the dot product instructions, whatever the flags of the tree's own libraries are, and
# one file of it the int8 matrix multiply (run only on a processor that has it)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    target_compile_options(bench-cpu-ops PRIVATE -march=armv8.2-a+dotprod)
    set_source_files_properties(probe-i8mm.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+i8mm")
endif()
