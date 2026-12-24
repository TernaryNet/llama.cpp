#pragma once

#include <cstddef>
#include <cstdint>

// The causal convolution over the tokens of a recurrent layer as one step. In a graph it is up to four nodes:
//
//     cat = CONCAT(state, TRANSPOSE(x))   [channels][taps - 1 + tokens]
//     CPY(the last taps - 1 columns of cat, the state of the next batch)
//     sum = SSM_CONV(cat, w)              [tokens][channels]
//     y   = SILU(sum)
//
// The input is put together by channels, the sums run along the tokens, and their output is by tokens again: two
// transpositions of a whole batch, and every value goes through the memory four times. The step reads x by tokens, as
// it lies there, and writes y once. The sums are those of SSM_CONV: in the order of the taps, one fused multiply-add a
// tap, so the outputs have the same bits.

struct ggml_conv_step {
    int64_t       n_ch;   // channels
    int64_t       n_t;    // tokens
    int           nc;     // taps
    bool          silu;   // y = SILU(sum), else y = sum
    const float * cat;    // [n_ch][nc - 1 + n_t]: only the first nc - 1 columns are read
    size_t        cat_nb; // bytes from a channel to the next
    const float * x;      // [n_t][n_ch]
    size_t        x_nb;   // bytes from a token to the next
    const float * w;      // [n_ch][nc]
    size_t        w_nb;   // bytes from a channel to the next
    float       * y;      // [n_t][n_ch]: x itself with the same distance of the tokens, or memory apart from x
    size_t        y_nb;   // bytes from a token to the next
};

// whether this build has the step for a number of taps
bool ggml_conv_step_takes(int nc);

// In the place of the CONCAT: the first and the last nc - 1 columns of cat, which the step and the copy of the state
// read, for the channels of thread ith of nth. The columns between them stay as they are.
void ggml_conv_step_ends(const float * state, size_t state_nb, const float * x, size_t x_nb, int64_t n_ch, int64_t n_t,
        int nc, float * cat, size_t cat_nb, int ith, int nth);

// In the place of SSM_CONV (and SILU): the channels of thread ith of nth. The threads need not wait for each other.
void ggml_conv_step_run(const ggml_conv_step & s, int ith, int nth);
