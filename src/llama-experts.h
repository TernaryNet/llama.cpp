#pragma once

// fork: a mixture-of-experts model that is larger than the RAM. The experts that the processor computes stay in the model file, a part of the
// RAM holds those that were used last, see ggml/src/ggml-cpu/expert-memory.h. This is the loader's part: how much memory there is for them,
// and the reads

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ggml_context;

// whether these are the experts that stay in the file: the buffer type CPU_EXPERTS
bool llama_experts_in_file(ggml_backend_buffer_type_t buft);

// Bytes of memory for the experts, 0: all of them are loaded as ever.
// ram_mib: -1 = decide here, 0 = never, or this many MiB
// experts: bytes of all experts that the processor computes, as they lie in memory; others: what else of the model will be in RAM
// available: RAM that programs can still take, see llama_get_memory_available(), 0: unknown
size_t llama_experts_memory_size(int64_t ram_mib, size_t experts, size_t others, size_t available);

// Reads pieces of a file, from several threads at once, around the system's page cache where it can be done: what is read
// goes into the memory of the experts, a second copy in the cache would only take room from them
class llama_experts_file {
public:
    // throws if the file cannot be opened
    explicit llama_experts_file(const std::string & path);
    ~llama_experts_file();

    llama_experts_file(const llama_experts_file &) = delete;
    llama_experts_file & operator=(const llama_experts_file &) = delete;

    // offsets, sizes and addresses of the reads are multiples of this, a power of 2
    size_t alignment() const;
    bool   direct()    const; // around the page cache

    // false: a read failed. What lies behind the end of the file is not touched
    bool read(uint64_t offs, size_t size, void * dst) const;

    // the same for ggml_backend_cpu_experts_set_source(): file is a llama_experts_file
    static bool read_piece(void * file, uint64_t offs, size_t size, void * dst);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
