// fork: a buffer type that holds weights in a layout the shaders read faster than the file's.
//
//   U27_1, U27_2: the 5-bit codes in groups, four weights an operation (block_u27_2 in vulkan-shaders/fork_types.glsl):
//                 256 weights in 164 bytes (in the file: 160, 164)
//   U81_1:        Q8_0, each of the four blocks with the scale of the 128 weights: 136 bytes (in the file: 108)
//
// Both keep every code and every scale, so a product differs from the file layout's by rounding order at most. A tensor in
// this buffer keeps its type, shape and strides, and set_tensor / get_tensor take and return the bytes of the file's
// layout. Only MUL_MAT and MUL_MAT_ID read it on the device, as source 0, through ggml_vk_repack_view(). The buffer type
// refuses every other tensor in supports_op, so a list of buffer types can name it before the device's default one.

#include "ggml-vulkan-common.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

// 32 weights are a chunk; their codes are in weight order, the smallest one 0. To the device they are handled as eight
// little-endian words: byte k of word i is the code of weight 4 i + k.

// The digits of a byte in base 3, a byte each, the first one lowest: digit j of the byte b is ((b 3^j) % 256) 3 / 256.
static const std::array<uint64_t, 256> trits_of_byte = [] {
    std::array<uint64_t, 256> table {};
    for (uint32_t b = 0; b < 256; b++) {
        uint32_t x = b;
        for (int j = 0; j < 5; j++) {
            table[b] |= (uint64_t) (3*x >> 8) << 8*j;
            x = 3*x & 0xFF;
        }
    }
    return table;
}();

// Where a part (128 trits: 24 bytes of five digits, two of four) starts in its block
struct trit_part {
    size_t qs;
    size_t qh;
};
static const std::array<trit_part, 3> parts_u27_1 = {{
    { offsetof(block_u27_1, qsa), offsetof(block_u27_1, qha) },
    { offsetof(block_u27_1, qsb), offsetof(block_u27_1, qhb) },
    { offsetof(block_u27_1, qsc), offsetof(block_u27_1, qhc) },
}};
static const std::array<trit_part, 4> parts_u81_1 = {{
    { offsetof(block_u81_1, qsa), offsetof(block_u81_1, qha) },
    { offsetof(block_u81_1, qsb), offsetof(block_u81_1, qhb) },
    { offsetof(block_u81_1, qsc), offsetof(block_u81_1, qhc) },
    { offsetof(block_u81_1, qse), offsetof(block_u81_1, qhe) },
}};

// The codes of chunk c of a block, the first part the most significant digit (layout: ggml-common.h)
template <size_t N>
static void codes_from_trits(const uint8_t * block, const std::array<trit_part, N> & parts, int c, uint8_t codes[32]) {
    uint64_t lane[4] = {}; // five codes each: ints 0..4
    uint64_t pair[2] = {}; // the four codes of int 5 or 6, then one of int 7
    uint64_t rest    = 0;  // of two chunks: the last two codes of int 7
    for (const trit_part & part : parts) {
        const uint8_t * qs = block + part.qs;
        for (int k = 0; k < 4; k++) {
            lane[k] = 3*lane[k] + trits_of_byte[qs[4*c + k]];
        }
        for (int k = 0; k < 2; k++) {
            pair[k] = 3*pair[k] + trits_of_byte[qs[16 + 2*c + k]];
        }
        rest = 3*rest + trits_of_byte[block[part.qh + c/2]];
    }
    uint32_t word[8] = {};
    for (int i = 0; i < 5; i++) {
        for (int k = 0; k < 4; k++) {
            word[i] |= (uint32_t) (lane[k] >> 8*i & 0xFF) << 8*k;
        }
    }
    word[5] = (uint32_t) pair[0];
    word[6] = (uint32_t) pair[1];
    word[7] = (uint32_t) (pair[0] >> 32 | pair[1] >> 32 << 8 | (rest >> 16*(c % 2) & 0xFFFF) << 16);
    memcpy(codes, word, sizeof(word));
}

// The inverse for a whole block: 128 codes. A byte whose n digits have the value q is written as ceil(256 q / 3^n).
template <size_t N>
static void trits_from_codes(const uint8_t codes[128], const std::array<trit_part, N> & parts, uint8_t * block) {
    static const uint8_t place[5] = { 81, 27, 9, 3, 1 };
    uint8_t value[N][26] = {}; // qs, then qh
    for (int w = 0; w < 128; w++) {
        const int c = w/32;
        const int i = w%32/4;
        const int k = w%4;
        const int byte  = i < 5 ? 4*c + k : i < 7 ? 16 + 2*c + i - 5 : k < 2 ? 16 + 2*c + k : 24 + c/2;
        const int digit = i < 5 ? i       : i < 7 ? k                : k < 2 ? 4            : 2*(c % 2) + k - 2;
        int q = codes[w];
        for (size_t p = N; p-- > 0; q /= 3) {
            value[p][byte] += q % 3 * place[byte < 24 ? digit : digit + 1];
        }
    }
    for (size_t p = 0; p < N; p++) {
        for (int b = 0; b < 24; b++) {
            block[parts[p].qs + b] = (uint8_t) ((256*value[p][b] + 242)/243);
        }
        for (int b = 0; b < 2; b++) {
            block[parts[p].qh + b] = (uint8_t) ((256*value[p][24 + b] + 80)/81);
        }
    }
}

// A chunk of U27_2 in the file: a little-endian stream of 5-bit codes, 20 bytes
static void codes_from_stream(const uint8_t * q, uint8_t codes[32]) {
    for (int j = 0; j < 32; j += 8, q += 5) {
        uint32_t low;
        memcpy(&low, q, 4);
        // 40 bits apart: two halves, four quarters, eight codes
        uint64_t x = low | (uint64_t) q[4] << 32;
        x = (x & 0xFFFFF)            | (x & 0xFFFFF00000)         << 12;
        x = (x & 0x000003FF000003FF) | (x & 0x000FFC00000FFC00) << 6;
        x = (x & 0x001F001F001F001F) | (x & 0x03E003E003E003E0) << 3;
        memcpy(codes + j, &x, 8);
    }
}
static void stream_from_codes(const uint8_t codes[32], uint8_t * q) {
    for (int j = 0; j < 32; j += 8, q += 5) {
        uint64_t bits = 0;
        for (int k = 0; k < 8; k++) {
            bits |= (uint64_t) codes[j + k] << 5*k;
        }
        for (int b = 0; b < 5; b++) {
            q[b] = (uint8_t) (bits >> 8*b);
        }
    }
}

// A chunk on the device: 5-bit codes in groups, the five little-endian words w[5c .. 5c + 4] of block_u27_2
static void codes_from_groups(const uint8_t * w, uint8_t codes[32]) {
    for (int i = 0; i < 8; i++) {
        for (int k = 0; k < 4; k++) {
            codes[4*i + k] = (w[4*(i/2) + k] >> 4*(i % 2) & 15) | (w[16 + k] >> i & 1) << 4;
        }
    }
}
static void groups_from_codes(const uint8_t codes[32], uint8_t * w) {
    uint32_t word[8];
    memcpy(word, codes, sizeof(word));
    uint32_t group[5] = {};
    for (int i = 0; i < 8; i++) {
        group[i/2] |= (word[i] & 0x0F0F0F0F) << 4*(i % 2);
        group[4]   |= (word[i] >> 4 & 0x01010101) << i;
    }
    memcpy(w, group, sizeof(group));
}

// The device's block of 256 weights: eight chunks, then the scales of its two halves
static const size_t GROUPS_BLOCK = 164;

static void u27_1_to_device(const uint8_t * file, uint8_t * device, size_t n) {
    uint8_t codes[32];
    for (size_t b = 0; b < 2*n; b++, file += sizeof(block_u27_1)) {
        uint8_t * block = device + b/2*GROUPS_BLOCK;
        for (int c = 0; c < 4; c++) {
            codes_from_trits(file, parts_u27_1, c, codes);
            groups_from_codes(codes, block + 20*(b % 2*4 + c));
        }
        memcpy(block + 160 + 2*(b % 2), file + offsetof(block_u27_1, d), 2);
    }
}
static void u27_1_from_device(const uint8_t * device, uint8_t * file, size_t n) {
    uint8_t codes[128];
    for (size_t b = 0; b < 2*n; b++, file += sizeof(block_u27_1)) {
        const uint8_t * block = device + b/2*GROUPS_BLOCK;
        for (int c = 0; c < 4; c++) {
            codes_from_groups(block + 20*(b % 2*4 + c), codes + 32*c);
        }
        trits_from_codes(codes, parts_u27_1, file);
        memcpy(file + offsetof(block_u27_1, d), block + 160 + 2*(b % 2), 2);
    }
}

static void u27_2_to_device(const uint8_t * file, uint8_t * device, size_t n) {
    uint8_t codes[32];
    for (size_t b = 0; b < 2*n; b++, file += sizeof(block_u27_2)) {
        uint8_t * block = device + b/2*GROUPS_BLOCK;
        for (int c = 0; c < 4; c++) {
            codes_from_stream(file + 20*c, codes);
            groups_from_codes(codes, block + 20*(b % 2*4 + c));
        }
        memcpy(block + 160 + 2*(b % 2), file + offsetof(block_u27_2, d), 2);
    }
}
static void u27_2_from_device(const uint8_t * device, uint8_t * file, size_t n) {
    uint8_t codes[32];
    for (size_t b = 0; b < 2*n; b++, file += sizeof(block_u27_2)) {
        const uint8_t * block = device + b/2*GROUPS_BLOCK;
        for (int c = 0; c < 4; c++) {
            codes_from_groups(block + 20*(b % 2*4 + c), codes);
            stream_from_codes(codes, file + 20*c);
        }
        memcpy(file + offsetof(block_u27_2, d), block + 160 + 2*(b % 2), 2);
    }
}

static void u81_1_to_device(const uint8_t * file, uint8_t * device, size_t n) {
    uint8_t codes[32];
    for (; n > 0; n--, file += sizeof(block_u81_1)) {
        for (int c = 0; c < 4; c++, device += sizeof(block_q8_0)) {
            codes_from_trits(file, parts_u81_1, c, codes);
            memcpy(device + offsetof(block_q8_0, d), file + offsetof(block_u81_1, d), 2);
            for (int w = 0; w < 32; w++) {
                device[offsetof(block_q8_0, qs) + w] = (uint8_t) (codes[w] - 40);
            }
        }
    }
}
static void u81_1_from_device(const uint8_t * device, uint8_t * file, size_t n) {
    uint8_t codes[128];
    for (; n > 0; n--, file += sizeof(block_u81_1), device += 4*sizeof(block_q8_0)) {
        for (int w = 0; w < 128; w++) {
            codes[w] = (uint8_t) (device[w/32*sizeof(block_q8_0) + offsetof(block_q8_0, qs) + w % 32] + 40);
        }
        trits_from_codes(codes, parts_u81_1, file);
        memcpy(file + offsetof(block_u81_1, d), device + offsetof(block_q8_0, d), 2);
        memset(file + offsetof(block_u81_1, pad), 0, sizeof(block_u81_1::pad));
    }
}

struct vk_repack {
    ggml_type type;     // of the shaders that read the weight on the device
    int64_t   n_group;  // weights converted together
    size_t    n_file;   // their bytes in the file's layout
    size_t    n_device; // and on the device
    void (*to_device)  (const uint8_t * file, uint8_t * device, size_t n_groups);
    void (*from_device)(const uint8_t * device, uint8_t * file, size_t n_groups);
};

// How a repack buffer holds the weight w (not a view); nullptr: as it is
static const vk_repack * ggml_vk_find_repack(const ggml_tensor * w) {
    static const vk_repack u27_1 = { GGML_TYPE_U27_2, 256, 2*sizeof(block_u27_1), GROUPS_BLOCK,         u27_1_to_device, u27_1_from_device };
    static const vk_repack u27_2 = { GGML_TYPE_U27_2, 256, 2*sizeof(block_u27_2), GROUPS_BLOCK,         u27_2_to_device, u27_2_from_device };
    static const vk_repack u81_1 = { GGML_TYPE_Q8_0,  128, sizeof(block_u81_1),   4*sizeof(block_q8_0), u81_1_to_device, u81_1_from_device };

    const vk_repack * repack = w->type == GGML_TYPE_U27_1 ? &u27_1 :
                               w->type == GGML_TYPE_U27_2 ? &u27_2 :
                               w->type == GGML_TYPE_U81_1 ? &u81_1 : nullptr;
    return repack && w->ne[0] % repack->n_group == 0 ? repack : nullptr;
}

size_t ggml_vk_repack_alloc_size(const ggml_tensor * tensor) {
    const vk_repack * repack = ggml_vk_find_repack(tensor);
    return repack ? ggml_nbytes(tensor)/repack->n_file*repack->n_device : ggml_nbytes(tensor);
}

bool ggml_vk_in_repack_buffer(const ggml_tensor * tensor) {
    const ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    return buffer && ggml_backend_buffer_is_vk(buffer) && ((ggml_backend_vk_buffer_type_context *) buffer->buft->context)->repack;
}

ggml_tensor * ggml_vk_repack_view(ggml_tensor * tensor, ggml_tensor & view) {
    if (!ggml_vk_in_repack_buffer(tensor)) {
        return tensor;
    }
    const ggml_tensor * weight = tensor->view_src ? tensor->view_src : tensor;
    const vk_repack   * repack = ggml_vk_find_repack(weight);
    if (!repack || tensor->type != weight->type || tensor->nb[0] != ggml_type_size(tensor->type) ||
        tensor->ne[0] % repack->n_group != 0 || tensor->view_offs % repack->n_file != 0) {
        return nullptr;
    }
    view           = *tensor;
    view.type      = repack->type;
    view.nb[0]     = ggml_type_size(repack->type);
    view.view_offs = tensor->view_offs/repack->n_file*repack->n_device;
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (tensor->nb[i] % repack->n_file != 0) {
            return nullptr;
        }
        view.nb[i] = tensor->nb[i]/repack->n_file*repack->n_device;
    }
    return &view;
}

// Converted and moved together: 16 MiB
static size_t ggml_vk_repack_slice(const vk_repack & repack) {
    return ((size_t) 16 << 20)/repack.n_device;
}

// Converts n groups, a thread for each 512 KiB, at most eight
static void ggml_vk_repack_convert(void (*convert)(const uint8_t * src, uint8_t * dst, size_t n_groups),
                                   const uint8_t * src, size_t src_group, uint8_t * dst, size_t dst_group, size_t n) {
    const size_t n_threads = std::max<size_t>(1, std::min<size_t>({ 8, std::thread::hardware_concurrency(), n*dst_group >> 19 }));
    std::vector<std::thread> threads;
    for (size_t t = 1; t < n_threads; t++) {
        const size_t g = n*t/n_threads;
        threads.emplace_back(convert, src + g*src_group, dst + g*dst_group, n*(t + 1)/n_threads - g);
    }
    convert(src, dst, n/n_threads);
    for (std::thread & thread : threads) {
        thread.join();
    }
}

static void ggml_backend_vk_repack_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const vk_repack * repack = ggml_vk_find_repack(tensor->view_src ? tensor->view_src : tensor);
    if (!repack) {
        ggml_backend_vk_buffer_get_tensor(buffer, tensor, data, offset, size);
        return;
    }
    const size_t begin = tensor->view_offs + offset;
    const size_t first = begin/repack->n_file;
    const size_t last  = (begin + size + repack->n_file - 1)/repack->n_file;
    const size_t slice = std::min(last - first, ggml_vk_repack_slice(*repack));
    vk_buffer    buf   = ((ggml_backend_vk_buffer_context *) buffer->context)->dev_buffer;

    std::vector<uint8_t> on_device(slice*repack->n_device);
    std::vector<uint8_t> in_file(slice*repack->n_file);
    for (size_t g = first; g < last; g += slice) {
        const size_t n = std::min(slice, last - g);
        ggml_vk_buffer_read(buf, vk_tensor_offset(tensor) + g*repack->n_device, on_device.data(), n*repack->n_device);
        ggml_vk_repack_convert(repack->from_device, on_device.data(), repack->n_device, in_file.data(), repack->n_file, n);
        // the part of these groups that was asked for
        const size_t from = std::max(begin, g*repack->n_file);
        const size_t to   = std::min(begin + size, (g + n)*repack->n_file);
        memcpy((uint8_t *) data + (from - begin), in_file.data() + (from - g*repack->n_file), to - from);
    }
}

static void ggml_backend_vk_repack_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const vk_repack * repack = ggml_vk_find_repack(tensor->view_src ? tensor->view_src : tensor);
    if (!repack) {
        ggml_backend_vk_buffer_set_tensor(buffer, tensor, data, offset, size);
        return;
    }
    if (size == 0) {
        return;
    }
    const size_t before = (tensor->view_offs + offset) % repack->n_file;
    if (before != 0 || size % repack->n_file != 0) {
        // not whole groups: change these bytes in a copy of the groups
        std::vector<uint8_t> groups((before + size + repack->n_file - 1)/repack->n_file*repack->n_file);
        ggml_tensor bytes = *tensor; // the offset may lie before the view
        bytes.view_offs = tensor->view_offs + offset - before;
        ggml_backend_vk_repack_buffer_get_tensor(buffer, &bytes, groups.data(), 0, groups.size());
        memcpy(groups.data() + before, data, size);
        ggml_backend_vk_repack_buffer_set_tensor(buffer, &bytes, groups.data(), 0, groups.size());
        return;
    }
    const size_t first = (tensor->view_offs + offset)/repack->n_file;
    const size_t total = size/repack->n_file;
    const size_t slice = std::min(total, ggml_vk_repack_slice(*repack));
    vk_buffer    buf   = ((ggml_backend_vk_buffer_context *) buffer->context)->dev_buffer;

    std::vector<uint8_t> on_device(slice*repack->n_device);
    for (size_t g = 0; g < total; g += slice) {
        const size_t n = std::min(slice, total - g);
        ggml_vk_repack_convert(repack->to_device, (const uint8_t *) data + g*repack->n_file, repack->n_file, on_device.data(), repack->n_device, n);
        ggml_vk_buffer_write(buf, vk_tensor_offset(tensor) + (first + g)*repack->n_device, on_device.data(), n*repack->n_device);
    }
}

static void ggml_backend_vk_repack_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const std::vector<uint8_t> data(size, value);
    ggml_backend_vk_repack_buffer_set_tensor(buffer, tensor, data.data(), offset, size);
}

// No copy between tensors: the callers fall back to get_tensor and set_tensor
ggml_backend_buffer_i ggml_backend_vk_repack_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_vk_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_vk_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_vk_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_vk_repack_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_vk_repack_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_vk_repack_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_vk_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};
