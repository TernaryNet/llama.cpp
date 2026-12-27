#include "llama-experts.h"

#include "llama-impl.h"
#include "llama-mmap.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <io.h>
#else
    #include <fcntl.h>
    #include <unistd.h>
#endif

#if defined(__APPLE__)
    #include <mach/mach.h>
#endif

//
// memory
//

#if defined(__linux__)
static std::string read_text(const std::string & path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// the value behind `key` in lines of "key value", 0 if there is none
static size_t find_value(const std::string & text, const std::string & key) {
    std::istringstream lines(text);
    std::string line, k;
    while (std::getline(lines, line)) {
        std::istringstream ss(line);
        size_t v = 0;
        if (ss >> k >> v && k == key) {
            return v;
        }
    }
    return 0;
}
#endif

size_t llama_experts_available_memory() {
#if defined(__linux__)
    size_t avail = find_value(read_text("/proc/meminfo"), "MemAvailable:")*1024;

    // a container has a limit of its own, or one of its parents has. Pages of files that are charged to it can go
    std::string group;
    {
        std::istringstream lines(read_text("/proc/self/cgroup"));
        for (std::string line; std::getline(lines, line);) {
            if (line.rfind("0::", 0) == 0) {
                group = line.substr(3);
            }
        }
    }
    for (;;) {
        const std::string dir = "/sys/fs/cgroup" + group;
        const std::string max = read_text(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_text(dir + "/memory.current").c_str(), nullptr, 10);
            const size_t file    = find_value(read_text(dir + "/memory.stat"), "file");
            const size_t used    = current > file ? current - file : 0;
            const size_t left    = limit > used ? limit - used : 0;
            avail = avail == 0 ? left : std::min(avail, left);
        }
        const size_t pos = group.find_last_of('/');
        if (group.empty() || pos == std::string::npos) {
            break;
        }
        group.resize(pos);
    }
    return avail;
#elif defined(__APPLE__)
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    // the speculative pages are counted among the free ones and among those of files
    const size_t free_pages = vm.free_count > vm.speculative_count ? (size_t) (vm.free_count - vm.speculative_count) : 0;
    return (free_pages + vm.external_page_count + vm.purgeable_count)*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

size_t llama_experts_memory_size(int64_t ram_mib, size_t experts, size_t others, size_t available) {
    if (ram_mib == 0 || experts == 0) {
        return 0;
    }
    if (ram_mib > 0) {
        const size_t size = (size_t) ram_mib << 20;
        return size < experts ? size : 0;
    }
    if (available == 0) {
        return 0;
    }
    // for the context, the compute buffers, and other programs
    const size_t reserve = std::max<size_t>((size_t) 2 << 30, available/16);
    if (others >= available || available - others <= reserve) {
        // not even the rest of the model fits. A size too small for a layer: the caller hears it from the start of the memory
        return 1;
    }
    const size_t size = available - others - reserve;
    return size < experts ? size : 0;
}

//
// reads
//

struct llama_experts_file::impl {
    std::unique_ptr<llama_file> file;
    size_t align  = 1;
    bool   direct = false;
#if defined(_WIN32)
    HANDLE handle = INVALID_HANDLE_VALUE; // for overlapped reads: those of several threads run at the same time

    ~impl() {
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
        }
    }
#endif
};

llama_experts_file::llama_experts_file(const std::string & path) : pimpl(std::make_unique<impl>()) {
    // the largest alignment that is worth it: the reads are about 256 KiB
    constexpr size_t MAX_ALIGNMENT = 64*1024;

#if defined(__APPLE__)
    pimpl->file = std::make_unique<llama_file>(path.c_str(), "rb", false);
    const int fd = pimpl->file->file_id();
    if (fcntl(fd, F_NOCACHE, 1) != -1) {
        pimpl->direct = true;
        pimpl->align  = (size_t) sysconf(_SC_PAGESIZE);
    }
    fcntl(fd, F_RDAHEAD, 0);
#else
    pimpl->file = std::make_unique<llama_file>(path.c_str(), "rb", true);
    const size_t align = pimpl->file->read_alignment();
    if (pimpl->file->has_direct_io() && align <= MAX_ALIGNMENT && (align & (align - 1)) == 0) {
        pimpl->direct = true;
        pimpl->align  = align;
    } else if (pimpl->file->has_direct_io()) {
        pimpl->file = std::make_unique<llama_file>(path.c_str(), "rb", false);
    }
#endif
    GGML_UNUSED(MAX_ALIGNMENT);

#if defined(_WIN32)
    pimpl->handle = ReOpenFile((HANDLE) _get_osfhandle(pimpl->file->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_FLAG_OVERLAPPED | (pimpl->direct ? FILE_FLAG_NO_BUFFERING : 0));
    if (pimpl->handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(format("unable to open %s for its experts: error %lu", path.c_str(), GetLastError()));
    }
#endif
}

llama_experts_file::~llama_experts_file() = default;

size_t llama_experts_file::alignment() const { return pimpl->align;  }
bool   llama_experts_file::direct()    const { return pimpl->direct; }

bool llama_experts_file::read(uint64_t offs, size_t size, void * dst) const {
    const uint64_t end = pimpl->file->size();
    if (offs >= end) {
        return true;
    }
    const size_t need = (size_t) std::min<uint64_t>(size, end - offs);
    size_t done = 0;
    while (done < need) {
        uint8_t * to = (uint8_t *) dst + done;
#if defined(_WIN32)
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD)  (offs + done);
        ov.OffsetHigh = (DWORD) ((offs + done) >> 32);
        ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (ov.hEvent == nullptr) {
            return false;
        }
        DWORD n = 0;
        const DWORD ask = (DWORD) std::min<size_t>(size - done, (size_t) 1 << 30);
        const bool  ok  = (ReadFile(pimpl->handle, to, ask, nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                          GetOverlappedResult(pimpl->handle, &ov, &n, TRUE);
        CloseHandle(ov.hEvent);
        if (!ok || n == 0) {
            return false;
        }
#else
        const ssize_t n = pread(pimpl->file->file_id(), to, size - done, (off_t) (offs + done));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
#endif
        if (done + (size_t) n >= need) {
            break;
        }
        // less than was asked for: on from a multiple of the alignment, a part is read again
        const size_t next = (done + (size_t) n) & ~(pimpl->align - 1);
        if (next <= done) {
            return false;
        }
        done = next;
    }
    return true;
}

bool llama_experts_file::read_piece(void * file, uint64_t offs, size_t size, void * dst) {
    return ((const llama_experts_file *) file)->read(offs, size, dst);
}
