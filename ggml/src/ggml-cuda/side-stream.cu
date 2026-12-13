#include "side-stream.cuh"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <unordered_map>

bool ggml_cuda_side_stream_enabled() {
    static const bool enabled = getenv("GGML_CUDA_NO_SIDE_STREAM") == nullptr;
    return enabled;
}

// a region must save at least this many kernels in series
static int ggml_cuda_side_min_gain() {
    return 2;
}

static bool ggml_cuda_side_is_kernel(const ggml_tensor * node) {
    return !ggml_cuda_is_view_or_noop(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

// What a kernel that reads src may read as well, later than the graph says: the fused conv of a replayed window
// (ggml_cuda_match_conv_replay) launches nothing at the GET_ROWS of the window and reads the history and the window
// columns at its CONT node. The GET_ROWS may be the last reader of its index, so a region keeps both in mind: the
// allocator must not hand them to a side node, which runs beside that kernel.
std::array<const ggml_tensor *, 2> ggml_cuda_side_late_reads(const ggml_tensor * src) {
    if (src == nullptr || src->op != GGML_OP_GET_ROWS) {
        return { nullptr, nullptr };
    }
    return { src->src[0], src->src[1] };
}

namespace {

// longest side chain looked at, in kernels and views
constexpr int side_max_units = 96;

// what the two waits of a region cost, in kernels (measured: with 0 the plan has the same regions a few nodes
// wider and a decode step is 0.7 % longer, with 2 it loses the regions that save two kernels and 2 %)
constexpr int side_region_cost = 1;

struct side_planner {
    int n = 0;
    // per node: the earlier kernel nodes whose results it reads (through views), -1: a graph input
    struct node_deps {
        int idx[GGML_MAX_SRC + 1];
    };
    std::vector<node_deps> dep;
    // a unit is one kernel (the nodes it covers) or one node without a kernel
    std::vector<int>  ustart;
    std::vector<int>  uend;
    std::vector<char> ukernel;
    std::vector<int>  unit_of;
    // kernels in the units before unit u
    std::vector<int> ksum;

    side_planner(const ggml_cgraph * cgraph, const std::vector<int> * group_len) {
        n = cgraph->n_nodes;

        std::unordered_map<const ggml_tensor *, int> index;
        index.reserve((size_t) n * 2);
        // per node: the kernel node that wrote what the node holds
        std::vector<int>  real(n, -1);
        std::vector<char> kernel(n, 0);
        dep.resize(n);

        // per tensor that kernels write through views of it (a cache, an in-place result): the last such kernel
        std::unordered_map<const ggml_tensor *, int> last_write;

        const auto real_of = [&](const ggml_tensor * t) {
            if (t == nullptr) {
                return -1;
            }
            const auto it = index.find(t);
            // not found: a graph input, or the node itself
            int res = it == index.end() ? -1 : real[it->second];
            const auto w = last_write.find(t->view_src != nullptr ? t->view_src : t);
            if (w != last_write.end()) {
                res = std::max(res, w->second);
            }
            return res;
        };

        for (int i = 0; i < n; ++i) {
            const ggml_tensor * node = cgraph->nodes[i];
            int d = real_of(node->view_src);
            dep[i].idx[GGML_MAX_SRC] = d;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                dep[i].idx[s] = real_of(node->src[s]);
                d = std::max(d, dep[i].idx[s]);
            }
            kernel[i]   = ggml_cuda_side_is_kernel(node);
            // a node without a kernel hands on the latest of what it views (one tensor, as a rule)
            real[i]     = kernel[i] ? i : d;
            index[node] = i;
            if (kernel[i] && node->view_src != nullptr) {
                last_write[node->view_src] = i;
            }
        }

        const bool have_groups = group_len != nullptr && (int) group_len->size() == n;
        unit_of.assign(n, 0);
        for (int i = 0; i < n;) {
            int len = 1;
            if (kernel[i] && have_groups && (*group_len)[i] > 1) {
                len = std::min((*group_len)[i], n - i);
            }
            for (int j = i; j < i + len; ++j) {
                unit_of[j] = (int) ustart.size();
            }
            ustart.push_back(i);
            uend.push_back(i + len);
            ukernel.push_back(kernel[i]);
            i += len;
        }

        ksum.assign(ustart.size() + 1, 0);
        for (size_t u = 0; u < ustart.size(); ++u) {
            ksum[u + 1] = ksum[u] + (ukernel[u] ? 1 : 0);
        }
    }

    // the regions inside the nodes [lo, hi) that save the most kernels in series, appended to out
    void plan(const int lo, const int hi, const int min_gain, std::vector<ggml_cuda_side_region> & out) const {
        const int n_units = (int) ustart.size();
        int u0 = 0;
        while (u0 < n_units && ustart[u0] < lo) {
            u0++;
        }
        int u1 = u0;
        while (u1 < n_units && uend[u1] <= hi) {
            u1++;
        }
        if (u1 - u0 < 2) {
            return;
        }

        // best[e]: kernels saved by the best set of regions inside the units [u0, u0 + e)
        std::vector<int>                 best(u1 - u0 + 1, 0);
        std::vector<std::pair<int, int>> choice(u1 - u0 + 1, { -1, -1 });

        for (int a = u0; a <= u1; ++a) {
            const int ia = a - u0;
            if (ia > 0 && best[ia - 1] > best[ia]) {
                best[ia]   = best[ia - 1];
                choice[ia] = { -1, -1 };
            }
            if (a == u1 || !ukernel[a]) {
                continue;
            }
            // the side chain is the units [a, b); d: the latest node before it that it reads
            int d = -1;
            for (int b = a + 1; b <= u1 && b - a <= side_max_units; ++b) {
                const int u = b - 1;
                if (!ukernel[u]) {
                    continue;
                }
                for (int j = ustart[u]; j < uend[u]; ++j) {
                    for (const int k : dep[j].idx) {
                        if (k < ustart[a]) {
                            d = std::max(d, k);
                        }
                    }
                }
                // the main nodes start after d, and not far back: all they touch stays allocated to the end of the chain
                const int ms     = std::max({ d < 0 ? 0 : unit_of[d] + 1, u0, a - side_max_units });
                const int main_k = ksum[a] - ksum[ms];
                if (main_k <= 0) {
                    // d only moves up with b
                    break;
                }
                const int gain = std::min(main_k, ksum[b] - ksum[a]);
                if (gain < min_gain) {
                    continue;
                }
                const int cand = best[ms - u0] + gain - side_region_cost;
                if (cand > best[b - u0]) {
                    best[b - u0]   = cand;
                    choice[b - u0] = { ms, a };
                }
            }
        }

        const size_t first = out.size();
        for (int e = u1; e > u0;) {
            const std::pair<int, int> c = choice[e - u0];
            if (c.first < 0) {
                e--;
                continue;
            }
            out.push_back({ ustart[c.first], ustart[c.second], uend[e - 1] });
            e = c.first;
        }
        std::reverse(out.begin() + first, out.end());
    }
};

struct side_range {
    const char * begin;
    const char * end;
};

static void side_add_range(std::vector<side_range> & ranges, const ggml_tensor * t) {
    if (t != nullptr && t->data != nullptr) {
        const char * begin = (const char *) t->data;
        ranges.push_back({ begin, begin + ggml_nbytes(t) });
    }
}

static bool side_ranges_overlap(const std::vector<side_range> & a, const std::vector<side_range> & b) {
    for (const side_range & x : a) {
        for (const side_range & y : b) {
            if (x.begin < y.end && y.begin < x.end) {
                return true;
            }
        }
    }
    return false;
}

static void side_collect(const ggml_cgraph * cgraph, const int begin, const int end, std::vector<side_range> & reads, std::vector<side_range> & writes) {
    for (int i = begin; i < end; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_side_is_kernel(node)) {
            continue;
        }
        side_add_range(writes, node);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            side_add_range(reads, node->src[s]);
            for (const ggml_tensor * t : ggml_cuda_side_late_reads(node->src[s])) {
                side_add_range(reads, t);
            }
        }
    }
}

} // namespace

std::vector<ggml_cuda_side_region> ggml_cuda_side_plan(
    const ggml_cgraph * cgraph, const std::vector<int> * group_len, const std::vector<ggml_cuda_side_region> * within) {
    std::vector<ggml_cuda_side_region> res;
    const side_planner planner(cgraph, group_len);
    if (within == nullptr) {
        planner.plan(0, cgraph->n_nodes, ggml_cuda_side_min_gain(), res);
    } else {
        for (const ggml_cuda_side_region & w : *within) {
            if (w.m0 >= 0 && w.m0 < w.s1 && w.s1 <= cgraph->n_nodes) {
                planner.plan(w.m0, w.s1, ggml_cuda_side_min_gain(), res);
            }
        }
    }
    return res;
}

bool ggml_cuda_side_region_is_valid(const ggml_cgraph * cgraph, const ggml_cuda_side_region & r) {
    if (r.m0 < 0 || r.m0 >= r.s0 || r.s0 >= r.s1 || r.s1 > cgraph->n_nodes) {
        return false;
    }
    std::vector<side_range> main_reads;
    std::vector<side_range> main_writes;
    std::vector<side_range> side_reads;
    std::vector<side_range> side_writes;
    side_collect(cgraph, r.m0, r.s0, main_reads, main_writes);
    side_collect(cgraph, r.s0, r.s1, side_reads, side_writes);
    return !side_ranges_overlap(side_writes, main_reads) && !side_ranges_overlap(side_writes, main_writes) &&
           !side_ranges_overlap(side_reads, main_writes);
}

uint64_t ggml_cuda_side_signature(const ggml_cgraph * cgraph) {
    uint64_t h = 0xcbf29ce484222325ull ^ (uint64_t) cgraph->n_nodes;
    const auto mix = [&h](const uint64_t v) {
        h = (h ^ v) * 0x100000001b3ull;
    };
    for (int i = 0; i < cgraph->n_nodes; i += 8) {
        const ggml_tensor * node = cgraph->nodes[i];
        mix((uint64_t) node->op);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            mix((uint64_t) node->ne[d]);
        }
    }
    return h;
}

size_t ggml_cuda_side_region_nbytes(const ggml_cgraph * cgraph, const ggml_cuda_side_region & r) {
    size_t res = 0;
    for (int i = r.m0; i < r.s1; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_side_is_kernel(node)) {
            // a SET_ROWS is a view of the whole cache it writes rows of (as large as the context): the rows count
            res += node->op == GGML_OP_SET_ROWS ? ggml_nbytes(node->src[1]) : ggml_nbytes(node);
        }
    }
    return res;
}
