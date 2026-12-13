// llama-gguf-requant: change the type of every tensor of ONE type in a GGUF file, everything else byte-identical (the
// key-value metadata, the tensor order, names, shapes and the bytes of every other tensor). Each such tensor is
// dequantised to f32 with ggml's to_float and quantised with the stock quantiser (ggml_quantize_chunk, no importance
// matrix), row by row on one thread, so the output depends on the input file and the ggml version only.
//
// usage: llama-gguf-requant IN.gguf OUT.gguf --from q8_0 --to q4_K [--name-filter SUBSTR] [--dry-run]
//        llama-gguf-requant IN.gguf --list [--from q8_0]
//        llama-gguf-requant A.gguf --compare B.gguf
// --list prints the tensors of type --from (default: all) with their shapes and bytes, and the bytes per type.
// --compare checks that B has A's keys with the same value bytes, A's tensors in the same order with the same names
// and shapes, and counts the tensors whose type and bytes are identical and the ones whose type differs.
// A tensor whose row length is not a multiple of the new type's block size stops the tool (nothing is written).

#include "ggml.h"
#include "gguf.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static size_t gguf_scalar_size(enum gguf_type t) {
    switch (t) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL:                 return 1;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16:                                    return 2;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32:            return 4;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64:            return 8;
        default:                                                                        return 0;
    }
}

static ggml_type parse_type(const char * s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * n = ggml_type_name((ggml_type) t);
#ifdef _WIN32
        if (n && _stricmp(n, s) == 0) {
#else
        if (n && strcasecmp(n, s) == 0) {
#endif
            return (ggml_type) t;
        }
    }
    fprintf(stderr, "unknown type %s\n", s);
    exit(2);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s IN.gguf OUT.gguf --from TYPE --to TYPE [--name-filter SUBSTR] [--dry-run]\n"
                        "       %s IN.gguf --list [--from TYPE]\n", argv[0], argv[0]);
        return 2;
    }
    const char * fin  = argv[1];
    const char * fout = nullptr;
    int i0 = 2;
    bool list = false, dry = false;
    if (strcmp(argv[2], "--list") == 0) {
        list = true;
        i0 = 3;
    } else if (strcmp(argv[2], "--compare") == 0 && argc > 3) {
        ggml_context * ca = nullptr, * cb = nullptr;
        gguf_context * a = gguf_init_from_file(argv[1], { false, &ca });
        gguf_context * b = gguf_init_from_file(argv[3], { false, &cb });
        if (!a || !b) {
            fprintf(stderr, "cannot read the files\n");
            return 1;
        }
        int bad = 0;
        if (gguf_get_n_kv(a) != gguf_get_n_kv(b)) {
            printf("key count differs: %lld vs %lld\n", (long long) gguf_get_n_kv(a), (long long) gguf_get_n_kv(b));
            bad++;
        }
        for (int64_t k = 0; k < gguf_get_n_kv(a) && k < gguf_get_n_kv(b); ++k) {
            const char * key = gguf_get_key(a, k);
            const int64_t kb = gguf_find_key(b, key);
            if (kb < 0 || gguf_get_kv_type(a, k) != gguf_get_kv_type(b, kb)) {
                printf("key %s missing or of another type\n", key);
                bad++;
                continue;
            }
            const enum gguf_type ty = gguf_get_kv_type(a, k);
            bool same = true;
            if (ty == GGUF_TYPE_STRING) {
                same = strcmp(gguf_get_val_str(a, k), gguf_get_val_str(b, kb)) == 0;
            } else if (ty == GGUF_TYPE_ARRAY) {
                const enum gguf_type at = gguf_get_arr_type(a, k);
                same = at == gguf_get_arr_type(b, kb) && gguf_get_arr_n(a, k) == gguf_get_arr_n(b, kb);
                if (same && at == GGUF_TYPE_STRING) {
                    for (size_t j = 0; j < gguf_get_arr_n(a, k) && same; ++j) {
                        same = strcmp(gguf_get_arr_str(a, k, j), gguf_get_arr_str(b, kb, j)) == 0;
                    }
                } else if (same) {
                    same = memcmp(gguf_get_arr_data(a, k), gguf_get_arr_data(b, kb), gguf_get_arr_n(a, k)*gguf_scalar_size(at)) == 0;
                }
            } else {
                same = memcmp(gguf_get_val_data(a, k), gguf_get_val_data(b, kb), gguf_scalar_size(ty)) == 0;
            }
            if (!same) {
                printf("key %s: value differs\n", key);
                bad++;
            }
        }
        int n_same = 0, n_type = 0;
        if (gguf_get_n_tensors(a) != gguf_get_n_tensors(b)) {
            printf("tensor count differs\n");
            bad++;
        }
        for (int64_t i = 0; i < gguf_get_n_tensors(a) && i < gguf_get_n_tensors(b); ++i) {
            const ggml_tensor * ta = ggml_get_tensor(ca, gguf_get_tensor_name(a, i));
            const ggml_tensor * tb = ggml_get_tensor(cb, gguf_get_tensor_name(b, i));
            if (!tb || strcmp(ta->name, tb->name) != 0 || !ggml_are_same_shape(ta, tb)) {
                printf("tensor %lld (%s): name, order or shape differs\n", (long long) i, ta->name);
                bad++;
                continue;
            }
            if (ta->type != tb->type) {
                n_type++;
            } else if (memcmp(ta->data, tb->data, ggml_nbytes(ta)) == 0) {
                n_same++;
            } else {
                printf("tensor %s: same type, different bytes\n", ta->name);
                bad++;
            }
        }
        printf("compare: %lld keys, %lld tensors: %d byte-identical, %d of another type, %d problems\n",
                (long long) gguf_get_n_kv(a), (long long) gguf_get_n_tensors(a), n_same, n_type, bad);
        return bad == 0 ? 0 : 1;
    } else {
        fout = argv[2];
        i0 = 3;
    }
    ggml_type from = GGML_TYPE_COUNT, to = GGML_TYPE_COUNT;
    std::string filter;
    for (int i = i0; i < argc; ++i) {
        if (!strcmp(argv[i], "--from") && i + 1 < argc) {
            from = parse_type(argv[++i]);
        } else if (!strcmp(argv[i], "--to") && i + 1 < argc) {
            to = parse_type(argv[++i]);
        } else if (!strcmp(argv[i], "--name-filter") && i + 1 < argc) {
            filter = argv[++i];
        } else if (!strcmp(argv[i], "--dry-run")) {
            dry = true;
        } else if (!strcmp(argv[i], "--list")) {
            list = true;
        } else {
            fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (!list && (from == GGML_TYPE_COUNT || to == GGML_TYPE_COUNT)) {
        fprintf(stderr, "--from and --to are required\n");
        return 2;
    }

    ggml_context * ctx_data = nullptr;
    gguf_init_params ip = { /*.no_alloc =*/ list, /*.ctx =*/ &ctx_data };
    gguf_context * in = gguf_init_from_file(fin, ip);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", fin);
        return 1;
    }
    const int64_t n_tensors = gguf_get_n_tensors(in);

    if (list) {
        std::map<std::string, std::pair<int, size_t>> per_type;
        for (int64_t i = 0; i < n_tensors; ++i) {
            const ggml_tensor * t = ggml_get_tensor(ctx_data, gguf_get_tensor_name(in, i));
            auto & pt = per_type[ggml_type_name(t->type)];
            pt.first++;
            pt.second += ggml_nbytes(t);
            if (from == GGML_TYPE_COUNT || t->type == from) {
                printf("%-48s %-8s [%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "] %zu bytes\n", t->name,
                        ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3], ggml_nbytes(t));
            }
        }
        for (const auto & [name, pt] : per_type) {
            printf("type %-8s %5d tensors %14zu bytes\n", name.c_str(), pt.first, pt.second);
        }
        gguf_free(in);
        ggml_free(ctx_data);
        return 0;
    }

    const ggml_type_traits * tf = ggml_get_type_traits(from);
    if (!tf->to_float) {
        fprintf(stderr, "type %s has no to_float\n", ggml_type_name(from));
        return 1;
    }
    if (ggml_quantize_requires_imatrix(to)) {
        fprintf(stderr, "type %s needs an importance matrix; not supported here\n", ggml_type_name(to));
        return 1;
    }

    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    std::vector<std::vector<uint8_t>> bufs;
    size_t bytes_from = 0, bytes_to = 0;
    int n_changed = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = ggml_get_tensor(ctx_data, gguf_get_tensor_name(in, i));
        gguf_add_tensor(out, t);
        if (t->type != from || (!filter.empty() && strstr(t->name, filter.c_str()) == nullptr)) {
            continue;
        }
        if (t->ne[0] % ggml_blck_size(to) != 0 || !ggml_is_contiguous(t)) {
            fprintf(stderr, "%s: row length %" PRId64 " is not a multiple of the %s block (%" PRId64 "); nothing written\n",
                    t->name, t->ne[0], ggml_type_name(to), ggml_blck_size(to));
            return 1;
        }
        const int64_t n_per_row = t->ne[0];
        const int64_t nrows     = ggml_nrows(t);
        std::vector<float> row(n_per_row);
        const size_t row_size = ggml_row_size(to, n_per_row);
        std::vector<uint8_t> q(nrows*row_size);
        for (int64_t r = 0; r < nrows; ++r) {
            tf->to_float((const char *) t->data + r*t->nb[1], row.data(), n_per_row);
            // one row at a time: start 0 (ggml_quantize_chunk offsets both the source and the destination by start)
            ggml_quantize_chunk(to, row.data(), q.data() + r*row_size, 0, 1, n_per_row, nullptr);
        }
        bytes_from += ggml_nbytes(t);
        bytes_to   += q.size();
        n_changed++;
        gguf_set_tensor_type(out, t->name, to);
        bufs.push_back(std::move(q));
        gguf_set_tensor_data(out, t->name, bufs.back().data());
    }
    printf("%s: %d tensors %s -> %s, %zu -> %zu bytes\n", fin, n_changed, ggml_type_name(from), ggml_type_name(to),
            bytes_from, bytes_to);
    if (!dry) {
        if (!gguf_write_to_file(out, fout, false)) {
            fprintf(stderr, "cannot write %s\n", fout);
            return 1;
        }
        printf("wrote %s\n", fout);
    }
    gguf_free(out);
    gguf_free(in);
    ggml_free(ctx_data);
    return 0;
}
