// llama-gguf-stack-attn: write an Inkling-2 GGUF (arch inkling2 or inkling2_loop) with the stacked weights that
// llama_model_inkling2::pre_alloc_tensors and llama_model_inkling2_loop::pre_alloc_tensors make at load, so that a
// load with the file mapping (mmap: iOS, and macOS by default) uses them without a copy. The loader takes both layouts.
//
// usage: llama-gguf-stack-attn IN.gguf OUT.gguf [--dry-run]
//        llama-gguf-stack-attn IN.gguf --compare OUT.gguf
//
// Per layer il (the same parts, order and conditions as the load-time stacks; a stack is written only when every part
// is present, 2-d (norms: 1-d), contiguous and of one type and row length):
//   blk.il.attn_qgkv_stack.weight          [attn_q; attn_gate; attn_k; attn_v] rows, else [attn_q; attn_gate]
//   blk.il.attn_rel_sink_stack.weight      [attn_rel; attn_sink_proj]
//   blk.il.attn_qkv_inp_norm_stack.weight  [attn_q_inp_norm; attn_k_inp_norm; attn_v_inp_norm] (full-attention layers)
//   blk.il.attn_rel_bias_pad.weight        [attn_rel_bias; one zero row]
// and per loop-core layer (inkling2_loop):
//   blk.il.loop_qkv_ctrl_down_stack.weight [loop_q_ctrl_down; loop_k_ctrl_down; loop_v_ctrl_down]
//   blk.il.loop_qkv_ctrl_gf_stack.weight   [loop_q_ctrl_gain; loop_q_ctrl_forget; loop_k_..; loop_k_..; loop_v_..; loop_v_..]
//   blk.il.loop_ffn_ctrl_gf_stack.weight   [loop_ffn_ctrl_gain; loop_ffn_ctrl_forget]
// The stack takes the place of its first part in the tensor order and the parts are left out; the bytes of each
// stack are the parts' bytes one after the other (whole rows: no block or type changes), then the zero rows. Every
// other tensor and every key is copied as is, and two keys are added: <arch>.attn_stacked = 1 and, when loop stacks
// were written, <arch>.loop_ctrl_stacked = 1. The loader then makes the parts views of their stacks' rows.
//
// --compare IN OUT checks that OUT is IN restacked: IN's keys and values, the two added keys, every tensor of IN
// either byte-identical in OUT or the bytes of its rows inside its stack at the expected offset, the zero rows zero.
// The data is streamed (one tensor in memory at a time).

#include "ggml.h"
#include "gguf.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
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

struct stack_def {
    std::string              name;       // the stacked tensor
    std::vector<std::string> parts;      // its parts in row order
    int64_t                  n_zero = 0; // zero rows after the parts
};

struct src_file {
    gguf_context * gguf = nullptr;
    ggml_context * meta = nullptr;
    FILE *         f    = nullptr;
    size_t         data_offset = 0;

    bool open(const char * path) {
        gguf = gguf_init_from_file(path, { /*.no_alloc =*/ true, /*.ctx =*/ &meta });
        if (!gguf) {
            return false;
        }
        f = fopen(path, "rb");
        data_offset = gguf_get_data_offset(gguf);
        return f != nullptr;
    }

    ggml_tensor * tensor(const std::string & name) const {
        return ggml_get_tensor(meta, name.c_str());
    }

    bool read(const std::string & name, std::vector<uint8_t> & buf) const {
        const int64_t id = gguf_find_tensor(gguf, name.c_str());
        if (id < 0) {
            return false;
        }
        const size_t n = gguf_get_tensor_size(gguf, id);
        buf.resize(n);
#ifdef _WIN32
        if (_fseeki64(f, (__int64) (data_offset + gguf_get_tensor_offset(gguf, id)), SEEK_SET) != 0) {
#else
        if (fseeko(f, (off_t) (data_offset + gguf_get_tensor_offset(gguf, id)), SEEK_SET) != 0) {
#endif
            return false;
        }
        return fread(buf.data(), 1, n, f) == n;
    }

    ~src_file() {
        if (f) {
            fclose(f);
        }
        if (gguf) {
            gguf_free(gguf);
        }
        if (meta) {
            ggml_free(meta);
        }
    }
};

static std::string blk(int il, const char * what) {
    char buf[GGML_MAX_NAME];
    snprintf(buf, sizeof(buf), "blk.%d.%s.weight", il, what);
    return buf;
}

// tensors the loader treats specially by name, which therefore stay out of stacks (stack_weights refuses them at load):
// a weight with a per-tensor scale (<name>.scale) or listed in general.tensor_extra.name (the precision policy)
static std::set<std::string> g_special;

// the load-time conditions of llama_model_base::stack_weights that the file shows: present, one type, one row length,
// 2-d at most, contiguous, no scale or precision entry; 1-d parts (the norms) count one row each
static bool parts_ok(const src_file & in, const std::vector<std::string> & parts) {
    const ggml_tensor * p0 = in.tensor(parts[0]);
    if (!p0) {
        return false;
    }
    for (const auto & n : parts) {
        const ggml_tensor * p = in.tensor(n);
        if (!p || p->type != p0->type || p->ne[0] != p0->ne[0] || p->ne[2] != 1 || p->ne[3] != 1 || !ggml_is_contiguous(p) ||
            g_special.count(n) || in.tensor(n.substr(0, n.size() - 7) + ".scale")) {
            return false;
        }
    }
    return true;
}

static std::vector<stack_def> plan_stacks(const src_file & in, const std::string & arch, int & n_attn, int & n_loop) {
    std::vector<stack_def> defs;
    n_attn = n_loop = 0;

    int n_layer = 0;
    while (in.tensor(blk(n_layer, "attn_q"))) {
        ++n_layer;
    }

    for (int il = 0; il < n_layer; ++il) {
        stack_def qgkv { blk(il, "attn_qgkv_stack"), { blk(il, "attn_q"), blk(il, "attn_gate"), blk(il, "attn_k"), blk(il, "attn_v") } };
        if (!parts_ok(in, qgkv.parts)) {
            qgkv.parts.resize(2);
        }
        if (parts_ok(in, qgkv.parts)) {
            defs.push_back(qgkv);
            ++n_attn;
        }
        stack_def rel_sink { blk(il, "attn_rel_sink_stack"), { blk(il, "attn_rel"), blk(il, "attn_sink_proj") } };
        if (parts_ok(in, rel_sink.parts)) {
            defs.push_back(rel_sink);
            ++n_attn;
        }
        stack_def norm { blk(il, "attn_qkv_inp_norm_stack"), { blk(il, "attn_q_inp_norm"), blk(il, "attn_k_inp_norm"), blk(il, "attn_v_inp_norm") } };
        if (parts_ok(in, norm.parts)) {
            defs.push_back(norm);
            ++n_attn;
        }
        stack_def pad { blk(il, "attn_rel_bias_pad"), { blk(il, "attn_rel_bias") }, 1 };
        if (parts_ok(in, pad.parts)) {
            defs.push_back(pad);
            ++n_attn;
        }
    }

    if (arch == "inkling2_loop") {
        for (int il = 0; il < n_layer; ++il) {
            if (!in.tensor(blk(il, "loop_q_ctrl_down"))) {
                continue;
            }
            stack_def down { blk(il, "loop_qkv_ctrl_down_stack"),
                { blk(il, "loop_q_ctrl_down"), blk(il, "loop_k_ctrl_down"), blk(il, "loop_v_ctrl_down") } };
            stack_def gf { blk(il, "loop_qkv_ctrl_gf_stack"),
                { blk(il, "loop_q_ctrl_gain"), blk(il, "loop_q_ctrl_forget"), blk(il, "loop_k_ctrl_gain"),
                  blk(il, "loop_k_ctrl_forget"), blk(il, "loop_v_ctrl_gain"), blk(il, "loop_v_ctrl_forget") } };
            stack_def ffn { blk(il, "loop_ffn_ctrl_gf_stack"), { blk(il, "loop_ffn_ctrl_gain"), blk(il, "loop_ffn_ctrl_forget") } };
            for (const auto & d : { down, gf, ffn }) {
                if (parts_ok(in, d.parts)) {
                    defs.push_back(d);
                    ++n_loop;
                }
            }
        }
    }
    return defs;
}

static int64_t part_rows(const ggml_tensor * p) {
    return p->ne[1];
}

static bool write_pad(FILE * f, size_t n) {
    static const uint8_t zeros[64] = {};
    while (n > 0) {
        const size_t k = n < sizeof(zeros) ? n : sizeof(zeros);
        if (fwrite(zeros, 1, k, f) != k) {
            return false;
        }
        n -= k;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s IN.gguf OUT.gguf [--dry-run]\n       %s IN.gguf --compare OUT.gguf\n", argv[0], argv[0]);
        return 2;
    }
    const bool compare = strcmp(argv[2], "--compare") == 0;
    if (compare && argc < 4) {
        fprintf(stderr, "--compare needs the stacked file\n");
        return 2;
    }
    const char * fin  = argv[1];
    const char * fout = compare ? argv[3] : argv[2];
    const bool dry = !compare && argc > 3 && strcmp(argv[3], "--dry-run") == 0;

    src_file in;
    if (!in.open(fin)) {
        fprintf(stderr, "cannot read %s\n", fin);
        return 1;
    }
    const int64_t k_arch = gguf_find_key(in.gguf, "general.architecture");
    if (k_arch < 0) {
        fprintf(stderr, "%s: no general.architecture\n", fin);
        return 1;
    }
    const std::string arch = gguf_get_val_str(in.gguf, k_arch);
    if (arch != "inkling2" && arch != "inkling2_loop") {
        fprintf(stderr, "%s: architecture %s, not inkling2 or inkling2_loop\n", fin, arch.c_str());
        return 1;
    }
    const std::string key_attn = arch + ".attn_stacked";
    const std::string key_loop = arch + ".loop_ctrl_stacked";
    if (gguf_find_key(in.gguf, key_attn.c_str()) >= 0) {
        fprintf(stderr, "%s: already stacked (%s)\n", fin, key_attn.c_str());
        return 1;
    }

    // the loader makes no stacks for files with folded Hadamard weights (prism.hadamard.*)
    for (int64_t k = 0; k < gguf_get_n_kv(in.gguf); ++k) {
        if (strncmp(gguf_get_key(in.gguf, k), "prism.hadamard", 14) == 0) {
            fprintf(stderr, "%s: %s present: the loader does not stack these weights; nothing written\n", fin, gguf_get_key(in.gguf, k));
            return 1;
        }
    }
    const int64_t k_extra = gguf_find_key(in.gguf, "general.tensor_extra.name");
    if (k_extra >= 0 && gguf_get_kv_type(in.gguf, k_extra) == GGUF_TYPE_ARRAY && gguf_get_arr_type(in.gguf, k_extra) == GGUF_TYPE_STRING) {
        for (size_t j = 0; j < gguf_get_arr_n(in.gguf, k_extra); ++j) {
            g_special.insert(gguf_get_arr_str(in.gguf, k_extra, j));
        }
    }

    int n_attn = 0, n_loop = 0;
    const std::vector<stack_def> defs = plan_stacks(in, arch, n_attn, n_loop);

    // part name -> (stack index, byte offset in the stack); the first part of each stack -> stack index
    std::map<std::string, std::pair<size_t, size_t>> part_of;
    std::map<std::string, size_t> first_part;
    for (size_t s = 0; s < defs.size(); ++s) {
        size_t offs = 0;
        for (const auto & n : defs[s].parts) {
            part_of[n] = { s, offs };
            offs += ggml_nbytes(in.tensor(n));
        }
        first_part[defs[s].parts[0]] = s;
    }

    // the stacks' tensors (metadata): the first part's type and row length, the rows of all parts plus the zero rows
    ggml_init_params ip = { /*.mem_size =*/ ggml_tensor_overhead()*(defs.size() + 1), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx_stack = ggml_init(ip);
    std::vector<ggml_tensor *> stacks;
    for (const auto & d : defs) {
        const ggml_tensor * p0 = in.tensor(d.parts[0]);
        int64_t rows = d.n_zero;
        for (const auto & n : d.parts) {
            rows += part_rows(in.tensor(n));
        }
        ggml_tensor * t = ggml_new_tensor_2d(ctx_stack, p0->type, p0->ne[0], rows);
        ggml_set_name(t, d.name.c_str());
        stacks.push_back(t);
    }

    if (compare) {
        src_file out;
        if (!out.open(fout)) {
            fprintf(stderr, "cannot read %s\n", fout);
            return 1;
        }
        int bad = 0, n_same = 0, n_in_stack = 0;
        // keys: IN's, then the added ones
        for (int64_t k = 0; k < gguf_get_n_kv(in.gguf); ++k) {
            const char * key = gguf_get_key(in.gguf, k);
            const int64_t ko = gguf_find_key(out.gguf, key);
            if (ko < 0 || gguf_get_kv_type(in.gguf, k) != gguf_get_kv_type(out.gguf, ko)) {
                printf("key %s missing or of another type\n", key);
                bad++;
                continue;
            }
            const enum gguf_type ty = gguf_get_kv_type(in.gguf, k);
            bool same = true;
            if (ty == GGUF_TYPE_STRING) {
                same = strcmp(gguf_get_val_str(in.gguf, k), gguf_get_val_str(out.gguf, ko)) == 0;
            } else if (ty == GGUF_TYPE_ARRAY) {
                const enum gguf_type at = gguf_get_arr_type(in.gguf, k);
                same = at == gguf_get_arr_type(out.gguf, ko) && gguf_get_arr_n(in.gguf, k) == gguf_get_arr_n(out.gguf, ko);
                if (same && at == GGUF_TYPE_STRING) {
                    for (size_t j = 0; j < gguf_get_arr_n(in.gguf, k) && same; ++j) {
                        same = strcmp(gguf_get_arr_str(in.gguf, k, j), gguf_get_arr_str(out.gguf, ko, j)) == 0;
                    }
                } else if (same) {
                    same = memcmp(gguf_get_arr_data(in.gguf, k), gguf_get_arr_data(out.gguf, ko),
                                  gguf_get_arr_n(in.gguf, k)*gguf_scalar_size(at)) == 0;
                }
            } else {
                same = memcmp(gguf_get_val_data(in.gguf, k), gguf_get_val_data(out.gguf, ko), gguf_scalar_size(ty)) == 0;
            }
            if (!same) {
                printf("key %s: value differs\n", key);
                bad++;
            }
        }
        const int64_t ka = gguf_find_key(out.gguf, key_attn.c_str());
        if (ka < 0 || gguf_get_val_u32(out.gguf, ka) != 1) {
            printf("key %s missing or not 1\n", key_attn.c_str());
            bad++;
        }
        const int64_t n_keys_expected = gguf_get_n_kv(in.gguf) + 1 + (n_loop > 0 ? 1 : 0);
        if (gguf_get_n_kv(out.gguf) != n_keys_expected) {
            printf("key count %lld, expected %lld\n", (long long) gguf_get_n_kv(out.gguf), (long long) n_keys_expected);
            bad++;
        }
        // tensors: each of IN byte-identical in OUT, or inside its stack
        std::vector<uint8_t> a, b;
        std::set<size_t> stacks_seen;
        for (int64_t i = 0; i < gguf_get_n_tensors(in.gguf); ++i) {
            const std::string name = gguf_get_tensor_name(in.gguf, i);
            const ggml_tensor * ta = in.tensor(name);
            const auto it = part_of.find(name);
            if (it == part_of.end()) {
                const ggml_tensor * tb = out.tensor(name);
                if (!tb || tb->type != ta->type || !ggml_are_same_shape(ta, tb) || !in.read(name, a) || !out.read(name, b) || a != b) {
                    printf("tensor %s: missing, or another type, shape or bytes\n", name.c_str());
                    bad++;
                } else {
                    n_same++;
                }
                continue;
            }
            const auto [s, offs] = it->second;
            const ggml_tensor * ts = out.tensor(defs[s].name);
            if (out.tensor(name) || !ts || ts->type != ta->type || ts->ne[0] != ta->ne[0] || ts->ne[1] != stacks[s]->ne[1] ||
                !in.read(name, a) || !out.read(defs[s].name, b) || offs + a.size() > b.size() ||
                memcmp(a.data(), b.data() + offs, a.size()) != 0) {
                printf("tensor %s: not at offset %zu of %s, or still present on its own\n", name.c_str(), offs, defs[s].name.c_str());
                bad++;
                continue;
            }
            n_in_stack++;
            if (stacks_seen.insert(s).second) {
                // the zero rows
                const size_t n_data = ggml_nbytes(stacks[s]) - ggml_row_size(ts->type, ts->ne[0])*defs[s].n_zero;
                for (size_t j = n_data; j < b.size(); ++j) {
                    if (b[j] != 0) {
                        printf("%s: the zero rows are not zero\n", defs[s].name.c_str());
                        bad++;
                        break;
                    }
                }
            }
        }
        const int64_t n_expected = gguf_get_n_tensors(in.gguf) - (int64_t) part_of.size() + (int64_t) defs.size();
        if (gguf_get_n_tensors(out.gguf) != n_expected) {
            printf("tensor count %lld, expected %lld\n", (long long) gguf_get_n_tensors(out.gguf), (long long) n_expected);
            bad++;
        }
        printf("compare: %lld keys, %lld tensors of %s: %d byte-identical, %d in %zu stacks (%d attention, %d loop control), %d problems\n",
                (long long) gguf_get_n_kv(in.gguf), (long long) gguf_get_n_tensors(in.gguf), fin, n_same, n_in_stack,
                defs.size(), n_attn, n_loop, bad);
        ggml_free(ctx_stack);
        return bad == 0 ? 0 : 1;
    }

    // the output: IN's keys plus the two flags; tensors in IN's order, each stack in place of its first part
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in.gguf);
    gguf_set_val_u32(out, key_attn.c_str(), 1);
    if (n_loop > 0) {
        gguf_set_val_u32(out, key_loop.c_str(), 1);
    }
    std::vector<std::string> order; // names in the output, in order
    size_t n_parts = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(in.gguf); ++i) {
        const std::string name = gguf_get_tensor_name(in.gguf, i);
        const auto fp = first_part.find(name);
        if (fp != first_part.end()) {
            gguf_add_tensor(out, stacks[fp->second]);
            order.push_back(defs[fp->second].name);
        } else if (part_of.count(name)) {
            // a later part: inside its stack
        } else {
            gguf_add_tensor(out, in.tensor(name));
            order.push_back(name);
        }
        n_parts += part_of.count(name);
    }
    printf("%s (%s): %zu stacks (%d attention, %d loop control) from %zu tensors; %lld -> %lld tensors\n", fin, arch.c_str(),
            defs.size(), n_attn, n_loop, n_parts, (long long) gguf_get_n_tensors(in.gguf), (long long) gguf_get_n_tensors(out));
    if (dry) {
        gguf_free(out);
        ggml_free(ctx_stack);
        return 0;
    }

    FILE * fo = fopen(fout, "wb");
    if (!fo) {
        fprintf(stderr, "cannot write %s\n", fout);
        return 1;
    }
    // the metadata, then each tensor's bytes, padded to the alignment as gguf_write_to_file does
    std::vector<uint8_t> meta(gguf_get_meta_size(out));
    gguf_get_meta_data(out, meta.data());
    bool ok = fwrite(meta.data(), 1, meta.size(), fo) == meta.size();
    const size_t align = gguf_get_alignment(out);
    std::vector<uint8_t> buf;
    std::map<std::string, size_t> stack_of_name;
    for (size_t s = 0; s < defs.size(); ++s) {
        stack_of_name[defs[s].name] = s;
    }
    size_t written = 0;
    for (const auto & name : order) {
        size_t n = 0;
        const auto st = stack_of_name.find(name);
        if (st != stack_of_name.end()) {
            const stack_def & d = defs[st->second];
            for (const auto & p : d.parts) {
                ok = ok && in.read(p, buf) && fwrite(buf.data(), 1, buf.size(), fo) == buf.size();
                n += buf.size();
            }
            const size_t n_zero = ggml_nbytes(stacks[st->second]) - n;
            ok = ok && write_pad(fo, n_zero);
            n += n_zero;
        } else {
            ok = ok && in.read(name, buf) && fwrite(buf.data(), 1, buf.size(), fo) == buf.size();
            n = buf.size();
        }
        const int64_t id = gguf_find_tensor(out, name.c_str());
        ok = ok && id >= 0 && gguf_get_tensor_offset(out, id) == written && gguf_get_tensor_size(out, id) == n;
        ok = ok && write_pad(fo, GGML_PAD(n, align) - n);
        written += GGML_PAD(n, align);
        if (!ok) {
            fprintf(stderr, "write failed at %s\n", name.c_str());
            break;
        }
    }
    ok = fclose(fo) == 0 && ok;
    gguf_free(out);
    ggml_free(ctx_stack);
    if (!ok) {
        remove(fout);
        return 1;
    }
    printf("wrote %s: %zu bytes of tensor data\n", fout, written);
    return 0;
}
