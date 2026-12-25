// fork: a result that is written a second time, in the type to which the next product would convert it. W invocations hold R neighbouring
// values each, R is a multiple of 4 and divides 32.

#if defined(Y_Q8_1)
layout(binding = Y_BINDING, std430) writeonly buffer Y { block_q8_1_x4 data_y[]; };

shared float part_max[W];
shared float part_sum[W];

// The same blocks as quantize_q8_1.comp writes: 32 values, the scale is their largest magnitude / 127. The values v of invocation t begin
// at place first of the result.
void write_y(const float v[R], const uint t, const uint first) {
    const uint n_parts = 32 / R; // invocations a block
    const uint part = t % n_parts;

    float amax = 0.0;
    [[unroll]] for (uint r = 0; r < R; ++r) {
        amax = max(amax, abs(v[r]));
    }
    part_max[t] = amax;
    barrier();
    [[unroll]] for (uint k = 0; k < n_parts; ++k) {
        amax = max(amax, part_max[t - part + k]);
    }
    const float d = amax / 127.0;
    const float d_inv = d != 0.0 ? 1.0 / d : 0.0;

    const uint ib = first / 32;
    float sum = 0.0;
    [[unroll]] for (uint r = 0; r < R; r += 4) {
        const vec4 q = round(vec4(v[r], v[r + 1], v[r + 2], v[r + 3]) * d_inv);
        sum += q.x + q.y + q.z + q.w;
        data_y[ib / 4].qs[(first + r) % 128 / 4] = pack32(i8vec4(q));
    }
    part_sum[t] = sum;
    barrier();
    if (part == 0) {
        [[unroll]] for (uint k = 1; k < n_parts; ++k) {
            sum += part_sum[t + k];
        }
        data_y[ib / 4].ds[ib % 4] = f16vec2(vec2(d, sum * d));
    }
}
#elif defined(Y_F16)
layout(binding = Y_BINDING, std430) writeonly buffer Y { f16vec4 data_y[]; };

void write_y(const float v[R], const uint t, const uint first) {
    [[unroll]] for (uint r = 0; r < R; r += 4) {
        data_y[(first + r) / 4] = f16vec4(vec4(v[r], v[r + 1], v[r + 2], v[r + 3]));
    }
}
#else
void write_y(const float v[R], const uint t, const uint first) {}
#endif
