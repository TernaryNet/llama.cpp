// Blocks of the coded types (fork: C3_1, C5_1, C9_1, C27_1) for the tests
#pragma once

#include "ggml.h"

#include <cstdint>
#include <random>

static inline int coded_type_index(ggml_type type) {
    return type == GGML_TYPE_C3_1 ? 0 : type == GGML_TYPE_C5_1 ? 1 : type == GGML_TYPE_C9_1 ? 2 : 3;
}

// n weights (whole blocks) of random bytes, but only such as stand for digits (ggml-coded.h): every digit and every scale step comes up
static inline void coded_random_blocks(ggml_type type, void * dst, int64_t n, std::mt19937 & rng) {
    const int64_t size = (int64_t) ggml_type_size(type);
    for (int64_t i = 0; i < n/ggml_blck_size(type); i++) {
        uint8_t * b = (uint8_t *) dst + i*size;
        if (type != GGML_TYPE_C5_1) {
            for (int64_t j = 0; j < size; j++) {
                b[j] = (uint8_t) ((256*(rng() % 243) + 242)/243);
            }
            continue;
        }
        for (int j = 0; j < 156; j++) {
            b[j] = j < 4 ? (uint8_t) (rng() & 255) : j < 132 ? (uint8_t) ((128*(rng() % 125) + 124)/125 << 1) : 0;
        }
        for (int l = 0; l < 64; l++) {  // the five bits P of each lane: two beside the bytes A and B, three behind them
            const int p = (int) ((32*(rng() % 25) + 24)/25), ab = 4 + 8*(l/4) + l % 4;
            b[ab]     |= (uint8_t) (p & 1);
            b[ab + 4] |= (uint8_t) (p >> 1 & 1);
            for (int bit = 3*l; bit < 3*l + 3; bit++) {
                b[132 + bit/8] |= (uint8_t) ((p >> (2 + bit - 3*l) & 1) << bit % 8);
            }
        }
    }
}

// the same, with blocks of values above 0 only: two fixed blocks a type in a random order
static inline void coded_positive_blocks(ggml_type type, void * dst, int64_t n, std::mt19937 & rng) {
    static const char * const fixed[4][2] = {
        {  // C3_1
            "ff8efde3f0c49ba2a3bfffdcf7e1f098ddf7e1c3fca9a687a0d0e6a065d1f9e1f3e161fedbf7e1a4dbfdbffffff0ffcde5a07b9d",
            "a6e39b8eb7a2c4d4fdbfffc4ee7cbeff62ee62a5e3f3f2e2f693aaf3a4eedbc488c488f7e19dbfff5ffd5fe1f98ef389ecfcdc9a",
        },
        {  // C5_1
            "d26628920c5fc0e9c0ba5e492dcbcbd31b1bbd4ac25feda8139205f68f94693214ee4fff0d5833624adb2b3ce64b23aa23712ee32dbaf33f2f06660a"
            "5141e23d533f7bb8112baea839048954e4ed331a144fc7387bd6343d0f69e1b08b406efcede7d465c79f049959852cb7975fa700c1a4a0c37b376b63"
            "0fe6127d35b8728135b07e50bee5cde76b882d06d9eeff7550206142e9101b9c93fa0ec5",
            "29c452f02400bb2205a5ef9cafbebac7b9a5901104d43cb2b4748f46b6b6eaba61eb0c9010145234eeff0651ff5ef0e59da75be9b54d9fdb7cf0dc2a"
            "a71858209af9f6f4cbddaaab01c92ebe773b29527dd7e0c0634a9bc60ae881eb81ea0bf5500ccac4aaeb4551d1b81a45e4f3fbd2147628a5a67e5423"
            "73ce6b2a4dd8bee18266698724860090cb10606357224d16d374c9f768da1eaf3da77d52",
        },
        {  // C9_1
            "8b8ce2fed58380dad58080ff83a7d8aad8e0818383d581e09c89dafb65f77cc055dbf7a35fac33be4ec4ddf7fca1d6e57396ef19a0808efb80f3df83"
            "a0d58180a081aaa7a7e283a6a08384df8d89d8f56137eadb8898e29ac7f8c8d8b1dd5ffdfc99984ae6f6382f",
            "d8d5f6d78483f3da8383a0e0d89ce3d5a783e281d88b8e8983d88d83c4694ebcbee0dbf7de88dcc4c0f92ae1f9e4a9cde98ee6f0d7d836fc8d838384"
            "9c84849dd5aaa9a6e3819d9ca68ea9e081a180d661db9b83c482679bb5deb585167ee2c7c7786a93fef2ff97",
        },
        {  // C27_1
            "fca9d4849da8fcd667de37a6808184a6f3e080a78da6a6f5dfe0839da09c80d8fb8d818ba1d588939cde9c8c7376e886d5347d70a19ca62ed57a84a5"
            "9c38d6bef96b9890e7ea00230aa3c174be76e9917ea1e2d39c9d80fbfba680e08dd8d583819c8080f3a081f2fb89a189648280afa683a633734a8981"
            "a58383f584d8d5fbf28b9d81e3e0e1a150d4f76a828caefbbdfdc1d13055763ada92ea74",
            "80de8433fe3884dfd4364cfe89e0a7f3d583df9c8da684fef38083d5da8dd580809d849c80229d0d80803480a37a82c22c84834a43d22c808081f264"
            "b48df9277cc4e77cb1587c95b5856ec0df97f3ddfcf442d68d84e0839c808089d89de280fc80a6aa8089d5df9c8ba7d6d87fe380a683808044814b84"
            "1b806def8380803480df59d465645fe1b4f9e15819c625c10bf9f4c4ffcaa4f6baa087ef",
        },
    };
    const int64_t size = (int64_t) ggml_type_size(type);
    for (int64_t i = 0; i < n/ggml_blck_size(type); i++) {
        const char * h = fixed[coded_type_index(type)][rng() % 2];
        for (int64_t j = 0; j < size; j++) {
            auto digit = [&](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
            ((uint8_t *) dst)[i*size + j] = (uint8_t) (16*digit(h[2*j]) + digit(h[2*j + 1]));
        }
    }
}
