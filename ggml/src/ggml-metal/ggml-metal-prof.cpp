#include "ggml-metal-prof.h"

#include "ggml.h"
#include "ggml-impl.h"

#include <mach/mach_time.h>
#include <pthread.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

int ggml_metal_prof_level = 0;

// the summary goes to stderr directly (llama.cpp tools may silence the log callback) and to GGML_METAL_PROFILE_OUT.txt
static FILE * g_sum = nullptr;

static void prof_print(const char * fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fputs(buf, stderr);
    if (g_sum) {
        fputs(buf, g_sum);
    }
}

static double g_tick_s = 0.0; // seconds per tick
static int    g_skip   = 2;
static std::string g_out;

void ggml_metal_prof_global_init(void) {
    static std::once_flag once;
    std::call_once(once, []() {
        const char * v = getenv("GGML_METAL_PROFILE");
        ggml_metal_prof_level = v ? atoi(v) : 0;
        const char * s = getenv("GGML_METAL_PROFILE_SKIP");
        g_skip = s ? atoi(s) : 2;
        const char * o = getenv("GGML_METAL_PROFILE_OUT");
        g_out = o ? o : "";
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        g_tick_s = (double) tb.numer / (double) tb.denom * 1e-9;
    });
}

uint64_t ggml_metal_prof_now(void) {
    return mach_absolute_time();
}

double ggml_metal_prof_sec(uint64_t ticks) {
    return (double) ticks * g_tick_s;
}

namespace {

struct tl_acc {
    uint64_t ticks[GGML_METAL_PROF_N]  = {};
    uint64_t count[GGML_METAL_PROF_N]  = {};
    uint64_t op_ticks[GGML_OP_COUNT]   = {};
    uint64_t op_count[GGML_OP_COUNT]   = {};
    uint64_t op_fused[GGML_OP_COUNT]   = {};
};

thread_local tl_acc t_acc;

struct cb_rec {
    uint64_t t0 = 0, t1 = 0, tc = 0; // encode start / end, commit (host ticks)
    int      n_nodes = 0;
    uint64_t tid = 0;
    tl_acc   d;                      // the encoding thread's accumulators over [t0, t1]
    double   gpu0 = 0, gpu1 = 0, k0 = 0, k1 = 0;
    bool     used = false;
};

struct graph_rec {
    uint64_t t_enter = 0, t_exit = 0, t_next = 0;
    int      n_nodes = 0, n_cb = 0;
    cb_rec   cbs[9];
    uint64_t sync_ticks = 0;          // waits in synchronize after this graph's exit (until the next graph)
    int      n_sync = 0;
    uint64_t t_sync0 = 0, t_sync1 = 0; // first sync start, last sync end
    uint64_t host_ticks[4] = {};      // set / get / graph-optimize / event, after this graph's exit
    int      host_n[4] = {};
};

double med(std::vector<double> v) {
    if (v.empty()) {
        return NAN;
    }
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n/2] : 0.5*(v[n/2 - 1] + v[n/2]);
}

double mean(const std::vector<double> & v) {
    if (v.empty()) {
        return NAN;
    }
    double s = 0;
    for (double x : v) {
        s += x;
    }
    return s/v.size();
}

const char * cat_name(int c) {
    switch (c) {
        case GGML_METAL_PROF_SUPPORTS_OP:  return "supports_op";
        case GGML_METAL_PROF_MEM_RANGES:   return "mem_ranges (concurrency)";
        case GGML_METAL_PROF_FUSION:       return "fusion matching";
        case GGML_METAL_PROF_PIPELINE:     return "pipeline lookup (lock+map)";
        case GGML_METAL_PROF_BUFFER_ID:    return "buffer id";
        case GGML_METAL_PROF_SET_PIPELINE: return "setComputePipelineState";
        case GGML_METAL_PROF_SET_BYTES:    return "setBytes";
        case GGML_METAL_PROF_SET_BUFFER:   return "setBuffer";
        case GGML_METAL_PROF_SET_TGMEM:    return "setThreadgroupMemoryLength";
        case GGML_METAL_PROF_DISPATCH:     return "dispatchThreadgroups";
        case GGML_METAL_PROF_BARRIER:      return "memoryBarrier";
        case GGML_METAL_PROF_ENCODER:      return "encoder create/end";
        default:                           return "?";
    }
}

} // namespace

struct ggml_metal_prof {
    std::string name;
    std::mutex  mtx;
    std::vector<graph_rec> recs;
    graph_rec * cur = nullptr;          // the graph being encoded / waited for
    // host events before the first graph
    uint64_t pre_ticks[4] = {};

    // level 3: the pending nodes' descriptions; per description: nodes, GPU us; per harvest (graph): the sum
    std::vector<std::string> node_desc;
    std::vector<double>      node_us;
    int                      n_harvest = 0;
    std::map<std::string, std::pair<double, double>> node_stats;
    std::vector<double>      graph_node_sum, graph_node_span;
    double                   pend_first = 0, pend_last = 0, pend_sum = 0;
};

void ggml_metal_prof_node_add(ggml_metal_prof_t p, const char * desc) {
    if (!p) {
        return;
    }
    std::lock_guard<std::mutex> lk(p->mtx);
    p->node_desc.emplace_back(desc);
}

void ggml_metal_prof_node_gpu(ggml_metal_prof_t p, int i, double gpu0, double gpu1) {
    if (!p) {
        return;
    }
    std::lock_guard<std::mutex> lk(p->mtx);
    if (i < 0 || i >= (int) p->node_desc.size() || gpu0 <= 0) {
        return;
    }
    const double dt = (gpu1 - gpu0)*1e6;
    if (p->n_harvest >= g_skip) {
        auto & s = p->node_stats[p->node_desc[i]];
        s.first  += 1;
        s.second += dt;
    }
    p->pend_sum += dt;
    if (p->pend_first == 0 || gpu0 < p->pend_first) {
        p->pend_first = gpu0;
    }
    p->pend_last = std::max(p->pend_last, gpu1);
}

void ggml_metal_prof_node_done(ggml_metal_prof_t p) {
    if (!p) {
        return;
    }
    std::lock_guard<std::mutex> lk(p->mtx);
    if (p->node_desc.empty()) {
        return;
    }
    if (p->n_harvest >= g_skip) {
        p->graph_node_sum.push_back(p->pend_sum);
        p->graph_node_span.push_back((p->pend_last - p->pend_first)*1e6);
    }
    p->n_harvest++;
    p->node_desc.clear();
    p->pend_first = p->pend_last = p->pend_sum = 0;
}

void ggml_metal_prof_add(int cat, uint64_t t0) {
    t_acc.ticks[cat] += mach_absolute_time() - t0;
    t_acc.count[cat] += 1;
}

void ggml_metal_prof_op(int op, uint64_t t0, int n_fuse) {
    if (op < 0 || op >= GGML_OP_COUNT) {
        return;
    }
    t_acc.op_ticks[op] += mach_absolute_time() - t0;
    t_acc.op_count[op] += 1;
    t_acc.op_fused[op] += n_fuse > 1 ? 1 : 0;
}

ggml_metal_prof_t ggml_metal_prof_init(const char * name) {
    ggml_metal_prof_global_init();
    if (ggml_metal_prof_level <= 0) {
        return nullptr;
    }
    auto * p = new ggml_metal_prof();
    p->name = name ? name : "";
    p->recs.reserve(4096);
    GGML_LOG_INFO("%s: GGML_METAL_PROFILE=%d (summary when the backend is freed)\n", __func__, ggml_metal_prof_level);
    return p;
}

void ggml_metal_prof_graph_begin(ggml_metal_prof_t p, int n_nodes, int n_cb) {
    if (!p) {
        return;
    }
    const uint64_t t = mach_absolute_time();
    std::lock_guard<std::mutex> lk(p->mtx);
    if (!p->recs.empty()) {
        p->recs.back().t_next = t;
    }
    if (p->recs.size() == p->recs.capacity()) {
        // keep the pointers stable: drop the oldest half of the records beyond the skip window
        p->recs.erase(p->recs.begin() + g_skip, p->recs.begin() + g_skip + p->recs.size()/2);
    }
    p->recs.emplace_back();
    p->cur = &p->recs.back();
    p->cur->t_enter = t;
    p->cur->n_nodes = n_nodes;
    p->cur->n_cb    = n_cb;
}

void ggml_metal_prof_graph_end(ggml_metal_prof_t p) {
    if (!p || !p->cur) {
        return;
    }
    p->cur->t_exit = mach_absolute_time();
}

void ggml_metal_prof_cb_begin(ggml_metal_prof_t p, int cb_idx, int n_nodes) {
    if (!p || !p->cur || cb_idx < 0 || cb_idx > 8) {
        return;
    }
    cb_rec & c = p->cur->cbs[cb_idx];
    c.used    = true;
    c.n_nodes = n_nodes;
    uint64_t tid = 0;
    pthread_threadid_np(nullptr, &tid);
    c.tid = tid;
    c.d   = t_acc; // snapshot; replaced by the difference at cb_end
    c.t0  = mach_absolute_time();
}

void ggml_metal_prof_cb_end(ggml_metal_prof_t p, int cb_idx) {
    if (!p || !p->cur || cb_idx < 0 || cb_idx > 8) {
        return;
    }
    cb_rec & c = p->cur->cbs[cb_idx];
    c.t1 = mach_absolute_time();
    for (int i = 0; i < GGML_METAL_PROF_N; ++i) {
        c.d.ticks[i] = t_acc.ticks[i] - c.d.ticks[i];
        c.d.count[i] = t_acc.count[i] - c.d.count[i];
    }
    for (int i = 0; i < GGML_OP_COUNT; ++i) {
        c.d.op_ticks[i] = t_acc.op_ticks[i] - c.d.op_ticks[i];
        c.d.op_count[i] = t_acc.op_count[i] - c.d.op_count[i];
        c.d.op_fused[i] = t_acc.op_fused[i] - c.d.op_fused[i];
    }
}

void ggml_metal_prof_cb_commit(ggml_metal_prof_t p, int cb_idx) {
    if (!p || !p->cur || cb_idx < 0 || cb_idx > 8) {
        return;
    }
    p->cur->cbs[cb_idx].tc = mach_absolute_time();
}

void ggml_metal_prof_cb_gpu(ggml_metal_prof_t p, int cb_idx, double gpu0, double gpu1, double k0, double k1) {
    if (!p || !p->cur || cb_idx < 0 || cb_idx > 8) {
        return;
    }
    cb_rec & c = p->cur->cbs[cb_idx];
    c.gpu0 = gpu0;
    c.gpu1 = gpu1;
    c.k0   = k0;
    c.k1   = k1;
}

void ggml_metal_prof_sync(ggml_metal_prof_t p, uint64_t t0, uint64_t t1) {
    if (!p) {
        return;
    }
    std::lock_guard<std::mutex> lk(p->mtx);
    if (!p->cur) {
        return;
    }
    graph_rec & r = *p->cur;
    r.sync_ticks += t1 - t0;
    if (r.n_sync == 0) {
        r.t_sync0 = t0;
    }
    r.t_sync1 = t1;
    r.n_sync++;
}

void ggml_metal_prof_host(ggml_metal_prof_t p, int kind, uint64_t t0) {
    if (!p || kind < 0 || kind > 3) {
        return;
    }
    const uint64_t dt = mach_absolute_time() - t0;
    std::lock_guard<std::mutex> lk(p->mtx);
    if (!p->cur) {
        p->pre_ticks[kind] += dt;
        return;
    }
    p->cur->host_ticks[kind] += dt;
    p->cur->host_n[kind]++;
}

void ggml_metal_prof_free(ggml_metal_prof_t p) {
    if (!p) {
        return;
    }

    std::lock_guard<std::mutex> lk(p->mtx);

    auto us = [](uint64_t ticks) { return ggml_metal_prof_sec(ticks)*1e6; };

    FILE * fo = nullptr;
    if (!g_out.empty()) {
        fo = fopen(g_out.c_str(), "a");
    }
    if (fo) {
        fprintf(fo, "graph,n_nodes,n_cb,wall_us,compute_call_us,after_us,sync_us,n_sync,set_us,get_us,gopt_us,host_other_us");
        for (int s = 0; s < 3; ++s) {
            fprintf(fo, ",cb%d_slot,cb%d_nodes,cb%d_disp,cb%d_enc_start_us,cb%d_enc_us,cb%d_commit_us,cb%d_gpu_start_us,cb%d_gpu_us,cb%d_kern_us", s, s, s, s, s, s, s, s, s);
        }
        fprintf(fo, ",gpu_end_us,sync_end_us\n");
    }

    // only the graphs with a successor (t_next) or a sync, after the skip window
    std::vector<double> v_wall, v_call, v_after, v_sync, v_set, v_get, v_gopt, v_other, v_nsync;
    std::vector<double> v_busy, v_span, v_first_lat, v_gpu_end_to_sync_end, v_idle_in_span, v_enc_total, v_disp;
    std::vector<double> v_gpu_before_exit, v_gpu_after_exit;
    const int max_slots = 9;
    std::vector<double> v_cb_enc[max_slots], v_cb_start[max_slots], v_cb_lat[max_slots], v_cb_gpu[max_slots], v_cb_kern[max_slots], v_cb_nodes[max_slots], v_cb_disp[max_slots], v_cb_enc_n[max_slots], v_cb_bar[max_slots];
    std::vector<double> v_cb_gap[max_slots];
    double cat_ticks[GGML_METAL_PROF_N] = {}, cat_count[GGML_METAL_PROF_N] = {};
    std::vector<double> op_ticks(GGML_OP_COUNT, 0), op_count(GGML_OP_COUNT, 0), op_fused(GGML_OP_COUNT, 0);
    int n_used = 0;

    for (size_t gi = 0; gi < p->recs.size(); ++gi) {
        graph_rec & r = p->recs[gi];
        if (r.t_next == 0) {
            r.t_next = r.t_sync1 ? r.t_sync1 : r.t_exit;
        }
        const double wall  = us(r.t_next - r.t_enter);
        const double call  = us(r.t_exit - r.t_enter);
        const double after = us(r.t_next - r.t_exit);
        const double sync  = us(r.sync_ticks);
        const double hset  = us(r.host_ticks[0]);
        const double hget  = us(r.host_ticks[1]);
        const double hgopt = us(r.host_ticks[2]);
        const double other = after - sync - hset - hget - hgopt - us(r.host_ticks[3]);

        // queue order: the main thread's command buffer (slot n_cb) first, then 0..n_cb-1
        std::vector<int> order;
        order.push_back(r.n_cb);
        for (int s = 0; s < r.n_cb; ++s) {
            order.push_back(s);
        }

        const double t_enter_s = ggml_metal_prof_sec(r.t_enter);
        double busy = 0, gpu_first = 0, gpu_last = 0, prev_end = 0;
        bool have_gpu = true;
        for (int s : order) {
            const cb_rec & c = r.cbs[s];
            if (!c.used || c.gpu0 <= 0 || c.gpu1 <= 0) {
                have_gpu = false;
                continue;
            }
            if (gpu_first == 0) {
                gpu_first = c.gpu0;
            }
            const double b0 = std::max(c.gpu0, prev_end);
            if (c.gpu1 > b0) {
                busy += c.gpu1 - b0;
            }
            prev_end = std::max(prev_end, c.gpu1);
            gpu_last = std::max(gpu_last, c.gpu1);
        }

        if (fo) {
            fprintf(fo, "%zu,%d,%d,%.1f,%.1f,%.1f,%.1f,%d,%.1f,%.1f,%.1f,%.1f", gi, r.n_nodes, r.n_cb, wall, call, after, sync, r.n_sync, hset, hget, hgopt, other);
            for (int k = 0; k < 3; ++k) {
                if (k < (int) order.size()) {
                    const cb_rec & c = r.cbs[order[k]];
                    fprintf(fo, ",%d,%d,%llu,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f", order[k], c.n_nodes, (unsigned long long) c.d.count[GGML_METAL_PROF_DISPATCH],
                            us(c.t0 - r.t_enter), us(c.t1 - c.t0), c.tc ? us(c.tc - r.t_enter) : -1.0,
                            c.gpu0 > 0 ? (c.gpu0 - t_enter_s)*1e6 : -1.0, c.gpu0 > 0 ? (c.gpu1 - c.gpu0)*1e6 : -1.0,
                            c.k0 > 0 ? (c.k1 - c.k0)*1e6 : -1.0);
                } else {
                    fprintf(fo, ",,,,,,,,,");
                }
            }
            fprintf(fo, ",%.1f,%.1f\n", gpu_last > 0 ? (gpu_last - t_enter_s)*1e6 : -1.0, r.t_sync1 ? us(r.t_sync1 - r.t_enter) : -1.0);
        }

        if ((int) gi < g_skip) {
            continue;
        }
        n_used++;

        v_wall.push_back(wall);
        v_call.push_back(call);
        v_after.push_back(after);
        v_sync.push_back(sync);
        v_nsync.push_back(r.n_sync);
        v_set.push_back(hset);
        v_get.push_back(hget);
        v_gopt.push_back(hgopt);
        v_other.push_back(other);

        double enc_total = 0, disp = 0;
        for (int k = 0; k < (int) order.size(); ++k) {
            const int s = order[k];
            const cb_rec & c = r.cbs[s];
            if (!c.used) {
                continue;
            }
            enc_total += us(c.t1 - c.t0);
            disp      += c.d.count[GGML_METAL_PROF_DISPATCH];
            v_cb_enc[k].push_back(us(c.t1 - c.t0));
            v_cb_start[k].push_back(us(c.t0 - r.t_enter));
            v_cb_nodes[k].push_back(c.n_nodes);
            v_cb_disp[k].push_back(c.d.count[GGML_METAL_PROF_DISPATCH]);
            v_cb_enc_n[k].push_back(c.d.count[GGML_METAL_PROF_ENCODER]);
            v_cb_bar[k].push_back(c.d.count[GGML_METAL_PROF_BARRIER]);
            if (c.gpu0 > 0 && c.tc) {
                v_cb_lat[k].push_back((c.gpu0 - ggml_metal_prof_sec(c.tc))*1e6);
                v_cb_gpu[k].push_back((c.gpu1 - c.gpu0)*1e6);
                if (c.k0 > 0) {
                    v_cb_kern[k].push_back((c.k1 - c.k0)*1e6);
                }
                if (k > 0) {
                    const cb_rec & cp = r.cbs[order[k - 1]];
                    if (cp.gpu1 > 0) {
                        v_cb_gap[k].push_back((c.gpu0 - cp.gpu1)*1e6);
                    }
                }
            }
            for (int i = 0; i < GGML_METAL_PROF_N; ++i) {
                cat_ticks[i] += c.d.ticks[i];
                cat_count[i] += c.d.count[i];
            }
            for (int i = 0; i < GGML_OP_COUNT; ++i) {
                op_ticks[i] += c.d.op_ticks[i];
                op_count[i] += c.d.op_count[i];
                op_fused[i] += c.d.op_fused[i];
            }
        }
        v_enc_total.push_back(enc_total);
        v_disp.push_back(disp);

        if (have_gpu && gpu_first > 0) {
            const double exit_s = ggml_metal_prof_sec(r.t_exit);
            v_busy.push_back(busy*1e6);
            v_span.push_back((gpu_last - gpu_first)*1e6);
            v_idle_in_span.push_back((gpu_last - gpu_first - busy)*1e6);
            v_first_lat.push_back((gpu_first - t_enter_s)*1e6);
            v_gpu_before_exit.push_back(std::max(0.0, std::min(gpu_last, exit_s) - gpu_first)*1e6);
            v_gpu_after_exit.push_back(std::max(0.0, gpu_last - std::max(exit_s, gpu_first))*1e6);
            if (r.t_sync1) {
                v_gpu_end_to_sync_end.push_back((ggml_metal_prof_sec(r.t_sync1) - gpu_last)*1e6);
            }
        }
    }

    if (fo) {
        fclose(fo);
    }
    if (!g_out.empty()) {
        g_sum = fopen((g_out + ".txt").c_str(), "a");
    }

    if (n_used == 0) {
        prof_print("%s: %s: no graphs after the first %d\n", __func__, p->name.c_str(), g_skip);
        if (g_sum) {
            fclose(g_sum);
            g_sum = nullptr;
        }
        delete p;
        return;
    }

    prof_print("ggml_metal_prof: %s: %d graph_compute calls (the first %d left out), GGML_METAL_PROFILE=%d; mean (median) per call, us\n",
            p->name.c_str(), n_used, g_skip, ggml_metal_prof_level);
    auto line = [](const char * what, const std::vector<double> & v) {
        if (!v.empty()) {
            prof_print("ggml_metal_prof:   %-58s %10.1f (%10.1f)\n", what, mean(v), med(v));
        }
    };
    line("wall: graph_compute entry to the next entry", v_wall);
    line("  graph_compute call (encode + commit)", v_call);
    line("  after the call: synchronize waits", v_sync);
    line("  after the call: number of synchronize calls", v_nsync);
    line("  after the call: set_tensor_async (host)", v_set);
    line("  after the call: get_tensor_async (host)", v_get);
    line("  after the call: graph optimize (host)", v_gopt);
    line("  after the call: other host time (llama.cpp, scheduler, CPU ops)", v_other);
    line("encode, all command buffers (CPU, summed over threads)", v_enc_total);
    line("dispatches per graph", v_disp);
    for (int k = 0; k < max_slots; ++k) {
        if (v_cb_enc[k].empty()) {
            continue;
        }
        char b[128];
        snprintf(b, sizeof(b), "cb #%d (queue order): nodes", k);              line(b, v_cb_nodes[k]);
        snprintf(b, sizeof(b), "cb #%d: dispatches", k);                       line(b, v_cb_disp[k]);
        snprintf(b, sizeof(b), "cb #%d: compute encoders", k);                 line(b, v_cb_enc_n[k]);
        snprintf(b, sizeof(b), "cb #%d: memory barriers", k);                  line(b, v_cb_bar[k]);
        snprintf(b, sizeof(b), "cb #%d: encode start after entry", k);         line(b, v_cb_start[k]);
        snprintf(b, sizeof(b), "cb #%d: encode time (CPU)", k);                line(b, v_cb_enc[k]);
        snprintf(b, sizeof(b), "cb #%d: commit to GPU start", k);              line(b, v_cb_lat[k]);
        snprintf(b, sizeof(b), "cb #%d: GPU start to end", k);                 line(b, v_cb_gpu[k]);
        snprintf(b, sizeof(b), "cb #%d: kernel start to end", k);              line(b, v_cb_kern[k]);
        snprintf(b, sizeof(b), "cb #%d: GPU idle after the previous cb", k);   line(b, v_cb_gap[k]);
    }
    line("GPU: entry to the first GPU start", v_first_lat);
    line("GPU: busy (union of the command buffers)", v_busy);
    line("GPU: first start to last end", v_span);
    line("GPU: idle inside that span", v_idle_in_span);
    line("GPU: busy before graph_compute returned", v_gpu_before_exit);
    line("GPU: busy after graph_compute returned", v_gpu_after_exit);
    line("GPU: last end to the last synchronize return", v_gpu_end_to_sync_end);

    if (ggml_metal_prof_level >= 3 && !p->graph_node_sum.empty()) {
        const double n_g = p->graph_node_sum.size();
        prof_print("ggml_metal_prof: GGML_METAL_PROFILE=3, every node in a command buffer of its own (%d graphs): GPU start to end per node, summed %.1f us (median %.1f), first start to last end %.1f us\n",
                (int) n_g, mean(p->graph_node_sum), med(p->graph_node_sum), mean(p->graph_node_span));
        std::vector<std::pair<std::string, std::pair<double, double>>> v(p->node_stats.begin(), p->node_stats.end());
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.second > b.second.second; });
        // by op (the description up to the first space)
        std::map<std::string, std::pair<double, double>> by_op;
        for (const auto & e : v) {
            const std::string op = e.first.substr(0, e.first.find(' '));
            by_op[op].first  += e.second.first;
            by_op[op].second += e.second.second;
        }
        std::vector<std::pair<std::string, std::pair<double, double>>> vo(by_op.begin(), by_op.end());
        std::sort(vo.begin(), vo.end(), [](const auto & a, const auto & b) { return a.second.second > b.second.second; });
        prof_print("ggml_metal_prof: GPU time by op, per graph: us, nodes, us per node\n");
        for (const auto & e : vo) {
            prof_print("ggml_metal_prof:   %-40s %9.1f %7.1f %8.2f\n", e.first.c_str(), e.second.second/n_g, e.second.first/n_g, e.second.second/e.second.first);
        }
        // GGML_METAL_PROFILE_KINDS=N: the top N node kinds (default 60)
        static const int n_kinds = getenv("GGML_METAL_PROFILE_KINDS") ? atoi(getenv("GGML_METAL_PROFILE_KINDS")) : 60;
        prof_print("ggml_metal_prof: GPU time by node kind (top %d), per graph: us, nodes, us per node\n", n_kinds);
        int k = 0;
        for (const auto & e : v) {
            if (k++ >= n_kinds) {
                break;
            }
            prof_print("ggml_metal_prof:   %-100s %9.1f %7.1f %8.2f\n", e.first.c_str(), e.second.second/n_g, e.second.first/n_g, e.second.second/e.second.first);
        }
    }

    if (ggml_metal_prof_level >= 2) {
        prof_print("ggml_metal_prof: encode time by call, per graph: total us, calls, ns per call\n");
        for (int i = 0; i < GGML_METAL_PROF_N; ++i) {
            if (cat_count[i] == 0) {
                continue;
            }
            prof_print("ggml_metal_prof:   %-30s %9.1f %9.1f %8.0f\n", cat_name(i), us(cat_ticks[i])/n_used, cat_count[i]/n_used,
                    us(cat_ticks[i])*1e3/cat_count[i]);
        }
        prof_print("ggml_metal_prof: encode time by op of the first node, per graph: total us, nodes, fused groups, ns per node\n");
        std::vector<int> idx;
        for (int i = 0; i < GGML_OP_COUNT; ++i) {
            if (op_count[i] > 0) {
                idx.push_back(i);
            }
        }
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return op_ticks[a] > op_ticks[b]; });
        double tot = 0, totn = 0;
        for (int i : idx) {
            tot  += us(op_ticks[i]);
            totn += op_count[i];
            prof_print("ggml_metal_prof:   %-30s %9.1f %9.1f %8.1f %8.0f\n", ggml_op_name((ggml_op) i), us(op_ticks[i])/n_used, op_count[i]/n_used,
                    op_fused[i]/n_used, us(op_ticks[i])*1e3/op_count[i]);
        }
        prof_print("ggml_metal_prof:   %-30s %9.1f %9.1f\n", "all", tot/n_used, totn/n_used);
    }

    if (g_sum) {
        fclose(g_sum);
        g_sum = nullptr;
    }

    delete p;
}
