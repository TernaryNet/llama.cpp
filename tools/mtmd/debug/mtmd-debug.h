#pragma once

#include "mtmd.h"

#include <vector>

// INTERNAL HEADER FOR DEBUGGING PURPOSES ONLY
// NOT INTENDED FOR PUBLIC USE
// Do not raise issues related to this debugging API

// encode take the pre-processed f32 values, print the intermidiate values via cb_eval callback
MTMD_API void mtmd_debug_encode_image(mtmd_context * ctx, const std::vector<std::vector<float>> & image);
MTMD_API void mtmd_debug_encode_audio(mtmd_context * ctx, const std::vector<float> & input); // will be broadcasted to fit n_mel

// preprocess take the raw input values
MTMD_API void mtmd_debug_preprocess_image(mtmd_context * ctx, const std::vector<uint8_t> & rgb_values, int nx, int ny);
MTMD_API void mtmd_debug_preprocess_audio(mtmd_context * ctx, const std::vector<float> & pcm_samples);

// one preprocessed entry of an image: its size and its pixels (RGB interleaved, row-major, normalized)
struct mtmd_debug_image_entry {
    int nx = 0;
    int ny = 0;
    std::vector<float> pixels;
};

// preprocess an RGB image with the model's own preprocessor, then encode those entries in one batch, as
// mtmd_encode() encodes the image chunk of a single-image prompt; for an image that the preprocessor does not tile
// returns false (and writes nothing) if the model has no vision encoder, tiles the image, or the encode fails
MTMD_API bool mtmd_debug_image_embd(mtmd_context * ctx, const std::vector<uint8_t> & rgb_values, int nx, int ny,
                                    std::vector<mtmd_debug_image_entry> & entries,
                                    std::vector<float> & embd, int & n_tokens, int & n_embd);
