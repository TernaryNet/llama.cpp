# fork: only where another system builds for this one. A build on Windows itself is no cross build: CMake would call it one as soon
# as the system is named here, and ggml then leaves out every instruction set that not all x86-64 processors have
if (NOT (CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows" AND CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$"))
    set( CMAKE_SYSTEM_NAME Windows )
    set( CMAKE_SYSTEM_PROCESSOR x86_64 )
endif()

set( CMAKE_C_COMPILER    clang )
set( CMAKE_CXX_COMPILER  clang++ )
