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

add_subdirectory("${GGML_DIR}" ggml)

add_executable(bench-cpu-ops bench-cpu-ops.cpp probe-i8mm.cpp)
target_link_libraries(bench-cpu-ops PRIVATE ggml ggml-cpu ggml-base)

# the probe of the core uses the dot product instructions, whatever the flags of the tree's own libraries are, and
# one file of it the int8 matrix multiply (run only on a processor that has it)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    target_compile_options(bench-cpu-ops PRIVATE -march=armv8.2-a+dotprod)
    set_source_files_properties(probe-i8mm.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+i8mm")
endif()
