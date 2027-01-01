#!/usr/bin/env python3
"""run_corners.py: runs a list of llama.cpp benchmarks on one machine and keeps what the speed estimator needs.

  python3 run_corners.py OUT --corners corners.json --on r3060 --tools BIN --models DIR
  python3 run_corners.py OUT --new MODEL.gguf [--table TABLE.gguf] --id NAME --tools BIN     the standard list, for a
                                                         model that was just built (see `standard` for what is in it)
  python3 run_corners.py OUT --new MODEL.gguf --short [--cache-in-ram] ...    about ten minutes, for one more computer
  --list            print the commands and stop              --model NAME    corners of one model
  --minutes N       start no corner after N minutes          --only WORD     corners whose id contains WORD
  --text FILE       real text for the runs that need it (default: some of Python's own code and documentation)
  --private FILE    words, one a line, that must not appear in any result

BIN holds llama-bench, llama-batched-bench, llama-completion and route_trace, or one folder with them for each release
tag. route_trace.cpp is built against the release: g++ -O2 -std=c++17 route_trace.cpp -Iinclude -Iggml/include
-Lbuild/bin -lllama -lggml -lggml-base -Wl,-rpath,$PWD/build/bin -o BIN/route_trace

Every corner is one process with a time limit; if it fails, the next one starts. Run the same line again to go on
after a stop: finished corners are skipped, failed ones are tried again.

Results in OUT, each line written as soon as the tool prints it:
  measured.jsonl    one line for each speed or memory figure, in the format of the estimator's data/measured.jsonl
  machines.json     the machine, in the format of data/machines.json, with memory, PCIe and drive speeds measured here
  NAME.experts.json how often each expert was used, how many a batch touches, and what a cache of them would hit
  state.jsonl       what ran, for how long, and why something failed
  logs/             raw output of the tools. It holds paths: not for sharing
Only Python's standard library is used. Made for Linux with NVIDIA cards; written so that a list of corners also runs on
a Mac (without drive figures and memory limits), which nobody has tried yet.
"""
import argparse, array, collections, contextlib, ctypes, getpass, gzip, hashlib, json, math, mmap, os, platform, random, re, shlex, shutil
import signal, socket, statistics, struct, subprocess, sys, threading, time

T0 = time.time()
LINUX = sys.platform.startswith("linux")


# ---------------------------------------------------------------------------------------------------- the machine
def text_of(path, default=""):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return default


def output_of(*cmd, limit=30):
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=limit).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def cores_to_use():
    """One hardware thread of each core this process may use; only the large cores where there are two kinds."""
    if not LINUX:
        n = output_of("sysctl", "-n", "hw.perflevel0.physicalcpu").strip() or output_of("sysctl", "-n", "hw.physicalcpu").strip()
        return list(range(int(n or os.cpu_count() or 1)))
    allowed = os.sched_getaffinity(0)
    large = set()
    for part in text_of("/sys/devices/cpu_core/cpus").strip().split(","):
        if part:
            a, _, b = part.partition("-")
            large |= set(range(int(a), int(b or a) + 1))
    allowed = (allowed & large) or allowed
    seen, use = set(), []
    for c in sorted(allowed):
        top = "/sys/devices/system/cpu/cpu%d/topology/" % c
        key = (text_of(top + "physical_package_id"), text_of(top + "core_id")) if os.path.exists(top) else c
        if key not in seen:
            seen.add(key)
            use.append(c)
    # A container that may use a share of the time: with as many threads as that share, the system stops all of them for a
    # part of each tenth of a second. The driver of a card needs some of the share too.
    quota = text_of("/sys/fs/cgroup/cpu.max").split()
    if len(quota) == 2 and quota[0] != "max":
        use = use[: max(1, int(float(quota[0]) / float(quota[1]) - 0.7))]
    return use


def two_kinds():
    """A processor with large and small cores. Since GCC 14, OpenMP's library lets the threads sleep at every barrier there,
    thousands of times for a token; with GOMP_SPINCOUNT they wait awake, as on all other processors."""
    return LINUX and bool(text_of("/sys/devices/cpu_core/cpus").strip()) and bool(text_of("/sys/devices/cpu_atom/cpus").strip())


def processor():
    """(name without the maker's, family as in the estimator's hardware.json)"""
    if not LINUX:
        name = output_of("sysctl", "-n", "machdep.cpu.brand_string").strip()
        return re.sub(r"^Apple ", "", name) or platform.machine(), "mac"
    info = text_of("/proc/cpuinfo")
    get = lambda k: (re.search(r"^%s\s*:\s*(.*)$" % re.escape(k), info, re.M) or [None, ""])[1].strip()
    name, family, model, flags = get("model name"), int(get("cpu family") or 0), int(get("model") or 0), get("flags").split()
    if not name:
        return "arm " + get("CPU part"), "arm-server"
    base = "avx2"
    if family == 26:
        base = "zen5"
    elif family == 25:
        base = "zen4" if 0x10 <= model <= 0x1F or 0x60 <= model <= 0x7F or 0xA0 <= model <= 0xAF else "zen3"
    elif family == 23 and model >= 0x30:
        base = "zen2"
    elif "Ultra" in name:
        base = "intel-ultra"
    elif re.search(r"1[234]th Gen|i[3579]-1[234]\d{3}", name):
        base = "intel-hybrid"
    elif re.search(r"11th Gen|i[3579]-11\d{3}", name):
        base = "intel-11"
    elif re.search(r"i[3579]-(\d{4}|10\d{3})(?!\d)", name):
        base = "intel-old"
    elif "xeon" in name.lower() and "avx512_vnni" in flags:
        base = "xeon"
    name = re.sub(r"\((R|TM|C)\)|\b(AMD|Intel|CPU|Processor|\d+-Core|1[1234]th Gen)(?=\s|$|\()|\s(w/|with |@).*$", " ", name, flags=re.I)
    return " ".join(name.split()), base


def slug(name):
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]", "-", name.lower())).strip("-")


def card_id(name, mib):
    """The estimator's name of a card: rtx-3060-12-gb. The size is part of it where a card is sold with two sizes."""
    s = slug(re.sub(r"NVIDIA|GeForce|Laptop GPU$|(Server|Workstation|Max-Q Workstation) Edition$", " ", name)) + ("-laptop" if "Laptop" in name else "")
    size = min((6, 8, 10, 11, 12, 16, 20, 24, 32, 40, 48, 64, 72, 80, 96), key=lambda g: abs(g - mib / 1024))
    two = {"rtx-3060", "rtx-4060-ti", "rtx-5060-ti", "rtx-3050", "rtx-3080", "a100", "tesla-v100", "rtx-a2000", "rtx-pro-5000-blackwell"}
    for t in two:
        if s == t or s.startswith(t + "-sxm") or s.startswith(t + "-pcie"):
            return "%s-%d-gb" % (t, size)
    return s


def cards():
    out = []
    ask = "name,memory.total,pcie.link.gen.max,pcie.link.width.max,driver_version,power.limit,power.default_limit"
    for line in output_of("nvidia-smi", "--query-gpu=" + ask, "--format=csv,noheader,nounits").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 7 and p[1].isdigit():
            watts = [round(float(x)) if re.match(r"[\d.]+$", x) else 0 for x in p[5:]]
            out.append({"id": card_id(p[0], int(p[1])), "MiB": int(p[1]), "link": [int(x) if x.isdigit() else 0 for x in p[2:4]], "driver": p[4], "watts": watts})
    return out


class CardMemory(threading.Thread):
    """Memory in use on all cards, from one nvidia-smi that prints it twice a second. `take` gives the most since last time."""

    def __init__(self, cards):
        super().__init__(daemon=True)
        self.cards, self.now, self.peak, self.first = cards, 0, 0, threading.Event()
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "500"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.start()
        self.first.wait(10)
        self.before = self.now

    def run(self):
        tick = []
        for line in self.p.stdout:
            if line.strip().isdigit():
                tick.append(int(line))
                if len(tick) == self.cards:
                    self.now, tick = sum(tick), []
                    self.peak = max(self.peak, self.now)
                    self.first.set()

    def take(self):
        peak, self.peak = self.peak, 0
        return peak - self.before

    def close(self):
        self.p.kill()
        self.p.wait()


def read_test(cores, seconds=1.0):
    """GB/s that 1, half and all cores read from RAM: C's memchr looks for a byte that is not there."""
    libc = ctypes.CDLL(None)
    libc.memchr.argtypes, libc.memchr.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t], ctypes.c_void_p
    piece = 32 << 20
    size = piece * max(8, len(cores), min(32, 4 * len(cores)))
    free = int((re.search(r"MemAvailable:\s*(\d+)", text_of("/proc/meminfo")) or [0, 8 << 20])[1]) * 1024
    size = max(piece * 4, min(size, free // 4) // piece * piece)
    buf = mmap.mmap(-1, size)
    page = b"\1" * (1 << 20)
    for _ in range(size >> 20):
        buf.write(page)
    start = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    out = {}
    for n in sorted({1, (len(cores) + 1) // 2, len(cores)}):
        share = size // piece // n
        done = [0] * n
        begin = threading.Barrier(n + 1)

        def work(k):
            begin.wait()
            end, i = time.perf_counter() + seconds, 0
            while time.perf_counter() < end:
                libc.memchr(start + (k * share + i % share) * piece, 0, piece)
                done[k] += piece
                i += 1

        threads = [threading.Thread(target=work, args=(k,)) for k in range(n)]
        for t in threads:
            t.start()
        begin.wait()
        t0 = time.perf_counter()
        for t in threads:
            t.join()
        out[str(n)] = round(sum(done) / (time.perf_counter() - t0) / 1e9, 1)
    return out


def pcie_test(size=256 << 20):
    """GB/s to and from the first card, from pinned and from ordinary memory, through the driver's own library."""
    cu = ctypes.CDLL("libcuda.so.1")

    def ok(code, what):
        if code:
            raise OSError("%s gave %d" % (what, code))

    dev, ctx, card, pinned = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_uint64(), ctypes.c_void_p()
    ok(cu.cuInit(0), "cuInit")
    ok(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ok(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "context")
    ok(cu.cuCtxSetCurrent(ctx), "context")
    ok(cu.cuMemAlloc_v2(ctypes.byref(card), ctypes.c_size_t(size)), "memory on the card")
    ok(cu.cuMemHostAlloc(ctypes.byref(pinned), ctypes.c_size_t(size), 0), "pinned memory")
    ctypes.memset(pinned, 1, size)
    plain = mmap.mmap(-1, size)
    for _ in range(size >> 20):
        plain.write(b"\1" * (1 << 20))
    plain_at = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(plain)))

    def rate(copy):
        best = 0
        for _ in range(6):
            t = time.perf_counter()
            ok(copy(), "copy")
            best = max(best, size / (time.perf_counter() - t) / 1e9)
        return round(best, 1)

    n = ctypes.c_size_t(size)
    return {"up": rate(lambda: cu.cuMemcpyHtoD_v2(card, pinned, n)), "up_pageable": rate(lambda: cu.cuMemcpyHtoD_v2(card, plain_at, n)), "down": rate(lambda: cu.cuMemcpyDtoH_v2(pinned, card, n))}


def drive_test(path, readers, seconds=2.0):
    """GB/s from the drive that holds the model, past the page cache: in long runs, and in scattered 16 KB pieces."""
    size = os.path.getsize(path)
    if not LINUX or size < 64 << 20:
        return None
    out = {}
    for what, block, crowd in (("seqGBs", 4 << 20, 2), ("scattered1", 16384, 1), ("scattered%d" % readers, 16384, readers)):
        done, errors = [0] * crowd, []

        def work(k):
            try:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            except OSError as e:
                errors.append(e.strerror)
                return
            buf, rnd, blocks = mmap.mmap(-1, block), random.Random(k), size // block
            at, end = blocks * k // crowd, time.perf_counter() + seconds
            try:
                while time.perf_counter() < end:
                    at = (at + 1) % blocks if block > 65536 else rnd.randrange(blocks)
                    done[k] += os.preadv(fd, [buf], at * block)
            except OSError as e:
                errors.append(e.strerror)
            os.close(fd)

        threads = [threading.Thread(target=work, args=(k,)) for k in range(crowd)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            return {"error": errors[0]}
        out[what] = round(sum(done) / (time.perf_counter() - t0) / 1e9, 3)
    dev = output_of("findmnt", "-no", "SOURCE", "-T", path).strip()
    ahead = re.sub(r"\D", "", text_of("/sys/class/block/%s/queue/read_ahead_kb" % os.path.basename(dev)) if dev.startswith("/dev/") else "")
    if ahead:
        out["readAheadKB"] = int(ahead)
    return out


def facts(use, a_model, log):
    """(id of the machine, its entry for machines.json)"""
    name, base = processor()
    e = {"base": base, "ramGBs": 0, "cores": len(use), "name": name}
    kb = re.search(r"MemTotal:\s*(\d+)", text_of("/proc/meminfo"))
    limit = text_of("/sys/fs/cgroup/memory.max").strip()
    ram = int(kb[1]) * 1024 if kb else int(output_of("sysctl", "-n", "hw.memsize") or 0)
    e["ramGB"] = round((min(ram, int(limit)) if limit.isdigit() else ram) / 2**30, 1)
    quota = text_of("/sys/fs/cgroup/cpu.max").split()
    if len(quota) == 2 and quota[0] != "max":
        e["cpuShare"] = round(float(quota[0]) / float(quota[1]), 2)
    if "microsoft" in text_of("/proc/version").lower():
        e["os"] = "windows, wsl2"
    try:
        e["readGBs"] = read_test(use)
        e["ramGBs"] = max(e["readGBs"].values())
    except (OSError, AttributeError, ValueError) as err:
        log("memory test left out: %s" % err)
    found = cards()
    if found:
        e["cards"] = found
        # in a process of its own: the driver's memory must be free again before anything is measured
        raw = output_of(sys.executable, os.path.abspath(__file__), "--pcie-test", limit=60)
        if raw.strip():
            e["pcieGBs"] = json.loads(raw)
        else:
            log("PCIe test left out: the driver's library did not answer")
    if a_model:
        try:
            e["drive"] = drive_test(a_model, len(use))
        except OSError as err:
            log("drive test left out: %s" % err.strerror)
    return "%s-%d" % (slug(name), round(e["ramGBs"])), e


# --------------------------------------------------------------------------------------- what the tools print, as rows
def bench_rows(line, c, who):
    """A JSON line of llama-bench or llama-batched-bench."""
    if not line.startswith("{"):
        return []
    try:
        d = json.loads(line)
    except ValueError:
        return []
    rows = []
    if "avg_ts" in d:
        kind = "prompt" if d["n_prompt"] and not d["n_gen"] else "decode" if d["n_gen"] and not d["n_prompt"] else None
        if kind:
            r = {"kind": kind, "value": d["avg_ts"], "runs": len(d["samples_ts"]), "threads": d["n_threads"], "ub": min(d["n_ubatch"], d["n_batch"])}
            if len(d["samples_ts"]) > 1:
                r["swing"] = round((max(d["samples_ts"]) - min(d["samples_ts"])) / d["avg_ts"], 3)
            if kind == "prompt" and d["n_prompt"] != 512:
                r["prompt_tokens"] = d["n_prompt"]
            if d["n_depth"]:
                r["depth"] = d["n_depth"]
            if d["type_k"] != "f16" or d["type_v"] != "f16":
                r["kv"] = d["type_k"] if d["type_k"] == d["type_v"] else d["type_k"] + "/" + d["type_v"]
            if d["no_kv_offload"]:
                r["kv_in_ram"] = True
            r["ctx_size"], r["commit"] = d["n_prompt"] + d["n_gen"] + d["n_depth"], d["build_commit"]
            # an option with two values gives lines that differ only here
            r["tables_in_ram"] = "map" in d["tensor_buft_overrides"]
            r["pinned"] = d["load_mode"] == "none"
            rows.append(r)
    elif "speed_tg" in d:
        n = d["pl"]
        base = {"threads": d["n_threads"], "ub": d["n_ubatch"]}
        # the tool prints the speed of all users together; the estimator's rows hold the speed of one
        rows.append(dict(base, kind="decode", value=d["speed_tg"] / n, **({"users": n} if n > 1 else {}), **({"depth": d["pp"]} if d["pp"] > 512 else {})))
        rows.append(dict(base, kind="prompt", value=d["speed_pp"], **({"prompts": n} if n > 1 else {}), **({"prompt_tokens": d["pp"]} if d["pp"] != 512 else {})))
    return [r for r in rows if isinstance(r["value"], (int, float)) and math.isfinite(r["value"]) and r["value"] > 0]


TIMING = re.compile(r"(prompt eval|eval) time =\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs)")


def text_rows(line, c, who):
    """The timing lines of llama-completion: the only one of the three that reads real text."""
    m = TIMING.search(line)
    if not m or float(m[2]) <= 0:
        return []
    r = {"kind": "prompt" if m[1] == "prompt eval" else "decode", "value": 1000 * int(m[3]) / float(m[2]), "threads": who["threads"], "text": True}
    if r["kind"] == "prompt":
        r["prompt_tokens"] = int(m[3])
    else:
        r["lasted"] = float(m[2]) / 1000
        r["tokens"] = int(m[3])
    return [r]


def read_routes(path):
    """What route_trace wrote: header, experts a token uses, and for each text {block: [ids of one pass over the tokens]}."""
    raw = open(path, "rb").read()
    cut = raw.index(b"\n")
    head, at = json.loads(raw[:cut]), cut + 1
    for used in range(1, 65):  # not in the header: the number that makes all records fit
        pos, texts, good = at, [], True
        while pos < len(raw):
            block, tokens = struct.unpack_from("<ii", raw, pos)
            pos += 8
            if block == -1:
                texts.append({})
                continue
            size = 2 * used * tokens
            if not texts or not 0 <= block <= 4096 or not 1 <= tokens <= 4096 or pos + size > len(raw):
                good = False
                break
            ids = array.array("H")
            ids.frombytes(raw[pos : pos + size])
            texts[-1].setdefault(block, []).append(ids)
            pos += size
        if good and pos == len(raw) and texts:
            return head, used, texts
    raise ValueError("not a routes file")


def passes_of(parts, tokens, used):
    n = sum(map(len, parts)) // used // tokens
    out = [array.array("H") for _ in range(n)]
    for i, p in enumerate(parts if n else []):  # the last block may hold a few tokens only: llama.cpp skips it in prompts
        out[i % n].extend(p)
    return out


def expert_use(path):
    """How often each expert was used, how many a batch of n tokens touches, and what share of the uses a cache that
    keeps the experts used last would hold. The last two are tables that the estimator otherwise has to guess."""
    head, used, texts = read_routes(path)
    n = int(head["experts"])
    count, touch, dist, total = {}, collections.defaultdict(list), [0] * (n + 1), 0
    for info, blocks in zip(head["texts"], texts):
        # a looped block writes its passes one after the other for each batch
        for b, ids in ((b, ids) for b, parts in blocks.items() for ids in passes_of(parts, info["tokens"], used)):
            c = count.setdefault(b, [0] * n)
            for e in ids:
                c[e] += 1
            for size in (1, 32, 128, 512, 1024, 2048, 4096):
                for i in range(0, len(ids) // used - size + 1, max(size, 16)):
                    touch[size].append(len(set(ids[i * used : (i + size) * used])) / n)
            recent = []  # the experts of this block, the one used last at the end
            for i, e in enumerate(ids):
                try:
                    k = recent.index(e)
                    if i >= used * 256:  # the first tokens fill the cache
                        dist[len(recent) - k] += 1
                        total += 1
                    recent.pop(k)
                except ValueError:
                    if i >= used * 256:
                        total += 1
                recent.append(e)
    share = lambda f: round(sum(dist[: int(f * n) + 1]) / total, 3) if total else None
    busy = [sorted(c, reverse=True) for c in count.values()]
    return {
        "experts": n, "used": used, "tokens": sum(t["tokens"] for t in head["texts"]), "texts": len(texts),
        "busiest": {str(f): round(statistics.mean(sum(c[: round(f * n)]) / sum(c) for c in busy), 3) for f in (0.1, 0.25, 0.45)},
        "batch_touches": {str(k): round(statistics.mean(v), 3) for k, v in sorted(touch.items()) if v},
        "found_in_cache": {str(f): share(f) for f in (0.05, 0.1, 0.25, 0.5, 0.8)},
        "uses": {str(b): c for b, c in sorted(count.items())},
    }


def step_rows(path, c, who):
    """route_trace --steps: time and bytes from the drive for each token of real text, after the first 64."""
    rows = [line.split(",") for line in text_of(path).splitlines()[1:]]
    rows = [r for r in rows if len(r) == 5 and int(r[1]) >= 64]
    if not rows:
        return []
    ms = [float(r[2]) for r in rows]
    return [{"kind": "decode", "value": 1000 / statistics.mean(ms), "threads": who["threads"], "text": True, "read_mb": round(statistics.mean(int(r[3]) for r in rows) / 1e6, 1), "tokens": len(ms)}]


# ------------------------------------------------------------------------------------------------- running a corner
def children(pid):
    kids = collections.defaultdict(list)
    for p in os.listdir("/proc"):
        if p.isdigit():
            s = text_of("/proc/%s/stat" % p).rpartition(")")[2].split()
            if len(s) > 1:
                kids[int(s[1])].append(int(p))
    out, todo = [], [pid]
    while todo:
        x = todo.pop()
        out.append(x)
        todo += kids[x]
    return out


def drive_bytes(pid):
    """Bytes that a process and its children fetched from the drive so far, page faults included."""
    return sum(int((re.search(r"^read_bytes: (\d+)", text_of("/proc/%d/io" % p), re.M) or [0, 0])[1]) for p in children(pid)) if LINUX else 0


class Balloon:
    """Holds memory so that only `leave` GB are left for the benchmark and the page cache. Works without root."""

    def __init__(self, leave, already=None):
        if not LINUX:
            raise RuntimeError("runs with less memory work on Linux only")
        free = already if already is not None else int(re.search(r"MemAvailable:\s*(\d+)", text_of("/proc/meminfo"))[1]) * 1024
        limit, now = text_of("/sys/fs/cgroup/memory.max").strip(), text_of("/sys/fs/cgroup/memory.current").strip()
        if limit.isdigit() and now.isdigit():
            free = min(free, int(limit) - int(now) + int((re.search(r"^file (\d+)", text_of("/sys/fs/cgroup/memory.stat"), re.M) or [0, 0])[1]))
        if len(text_of("/proc/swaps").splitlines()) > 1:
            raise RuntimeError("swap is on: turn it off for runs with less memory")
        self.size = int(free - leave * 2**30)
        if self.size <= 0:
            raise RuntimeError("the machine has less free memory than the %g GB asked for" % leave)
        code = "import mmap,sys\nn=int(sys.argv[1]);b=mmap.mmap(-1,n);p=b'\\1'*(1<<20)\nfor i in range(n>>20): b.write(p)\nprint('full',flush=True);sys.stdin.read()"
        self.p = subprocess.Popen([sys.executable, "-c", code, str(self.size)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        if self.p.stdout.readline().strip() != b"full":
            self.close()
            raise RuntimeError("could not hold %d GB" % (self.size >> 30))

    def close(self):
        self.p.kill()
        self.p.wait()


def cage(leave):
    """A command prefix that limits memory, page cache included, or None if this machine does not let us."""
    limits = ["-p", "MemoryMax=%dM" % (leave * 1024), "-p", "MemorySwapMax=0"]
    for front in (["systemd-run", "--user"], ["sudo", "-n", "systemd-run", "--uid=%d" % os.getuid()]):
        cmd = front + ["--scope", "--quiet"] + limits
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            if shutil.which(front[0]) and subprocess.run(cmd + ["true"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20).returncode == 0:
                return cmd
    return None


def forget(paths):
    """Drops the model files from the page cache."""
    if LINUX:
        for p in paths:
            with contextlib.suppress(OSError):
                fd = os.open(p, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)


class Runner:
    def __init__(self, out, who, hidden, source, tools):
        self.out, self.who, self.hidden, self.source, self.tools = out, who, hidden, source, tools
        os.makedirs(os.path.join(out, "logs"), exist_ok=True)
        self.path = os.path.join(out, "measured.jsonl")
        self.child, self.awake = None, two_kinds()
        self.mend(self.path)
        self.mend(os.path.join(out, "state.jsonl"))
        self.keys = {self.key(json.loads(x)) for x in text_of(self.path).splitlines()}

    @staticmethod
    def mend(path):
        """A line that was cut short by a crash is taken out, so that the file stays readable."""
        if os.path.exists(path):
            raw = open(path, "rb").read()
            if raw and not raw.endswith(b"\n"):
                with open(path, "r+b") as f:
                    f.truncate(raw.rfind(b"\n") + 1)

    @staticmethod
    def key(row):
        return json.dumps({k: v for k, v in row.items() if k not in ("value", "swing", "runs", "read_mb", "tokens")}, sort_keys=True)

    def clean(self, text):
        for word, by in self.hidden:
            text = re.sub(re.escape(word), by, text, flags=re.I)
        return text

    def append(self, name, record):
        line = json.dumps(record)
        if self.clean(line) != line:
            if name == "measured.jsonl":
                raise RuntimeError("a result holds a private word and was not written")
            line = self.clean(line)
        with open(os.path.join(self.out, name), "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def row(self, c, r):
        """Fills in what the tool does not say, and keeps the order and the habits of measured.jsonl."""
        r = {**r, **c.get("row", {})}
        on_card = self.who["card"] and "-ngl 0" not in c["args"] and c["tool"] != "route_trace"
        if not r.get("experts") or r.get("kernels") == "packed":
            r.pop("pinned", None)
        if not r.get("experts"):
            r.pop("tables_in_ram", None)
        out = {"model": c["model"], "kind": r.pop("kind"), "value": round(r.pop("value"), 2)}
        threads = r.pop("threads", None)
        if on_card:
            out["gpu"] = self.who["card"]
            if self.who["cards"] > 1:
                out["gpus"] = self.who["cards"]
        # scripts/fit.mjs takes a row without `cpu` for one where the card did all the work
        if self.who["mac"] and "-ngl 0" not in c["args"]:
            out["mac"] = self.who["mac"]
        elif r.get("experts") or not on_card:
            out["cpu"], out["threads"] = self.who["id"], threads
        out["machine"] = self.who["id"]
        if self.awake and "cpu" in out:
            out["awake"] = True
        if r.get("ub") == 512:
            r.pop("ub")
        commit = r.pop("commit", "")
        tag = c.get("tag", "")
        out.update({k: v for k, v in r.items() if v not in (None, False)})
        if out["kind"] != "vram":
            out.pop("ctx_size", None)
        out["build"] = tag if tag and (not commit or commit[:7] in tag) else commit or tag or "unknown"
        out["source"] = self.source
        return out

    def keep(self, c, r):
        r = self.row(c, r)
        k = self.key(r)
        if k in self.keys:
            return 0
        self.keys.add(k)
        self.append("measured.jsonl", r)
        return 1

    def run(self, c, cmd, files):
        """Runs one corner. Returns (status, rows kept, why)."""
        log, t0, n = os.path.join(self.out, "logs", c["id"]), time.time(), 0
        balloon, leave = None, c.get("ram_limit_gb")
        try:
            if leave:
                forget(files)
                front = cage(leave)
                if front:
                    cmd = front + cmd
                else:
                    balloon = Balloon(leave)
        except (RuntimeError, OSError) as e:
            return "failed", 0, str(e)
        parse = text_rows if c["tool"] == "llama-completion" else bench_rows
        ssd, fetched, stop, memory = c.get("row", {}).get("experts") == "ssd", [], threading.Event(), None

        def watch():
            while not stop.wait(1):
                if self.child:
                    fetched.append((time.time(), drive_bytes(self.child.pid)))

        lines, limit = collections.deque(maxlen=4), c.get("limit", 900)
        try:
            with open(log + ".out", "wb") as fo, open(log + ".err", "wb") as fe:
                fo.write((self.clean(shlex.join(cmd)) + "\n").encode())
                memory = CardMemory(self.who["cards"]) if self.who["card"] else None
                env = dict(os.environ, GOMP_SPINCOUNT=os.environ.get("GOMP_SPINCOUNT", "300000")) if self.awake else None
                p = self.child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, env=env)
                if ssd:
                    threading.Thread(target=watch, daemon=True).start()
                late = [False]

                def cut():
                    late[0] = True
                    self.kill()

                timer = threading.Timer(limit, cut)
                timer.start()
                rows, seen, trouble, lock = [], [], [], threading.Lock()

                def follow(stream, copy):
                    for raw in iter(stream.readline, b""):
                        copy.write(raw)
                        line = raw.decode("utf-8", "replace").strip()
                        if stream is p.stderr and line:
                            lines.append(line)
                        try:
                            found = parse(line, c, self.who)
                            with lock:
                                if found:
                                    seen.append(len(found))
                                    rows.append(sum(self.keep(c, r) for r in self.complete(found, ssd, leave, fetched, memory)))
                        except (RuntimeError, KeyError, ValueError, TypeError) as e:
                            trouble.append("%s: %s" % (type(e).__name__, e))

                followers = [threading.Thread(target=follow, args=x) for x in ((p.stdout, fo), (p.stderr, fe))]
                for t in followers:
                    t.start()
                for t in followers:
                    t.join()
                code = p.wait()
                timer.cancel()
        except OSError as e:
            return "failed", 0, "cannot start: %s" % e.strerror
        finally:
            stop.set()
            self.child = None
            if memory:
                memory.close()
            if balloon:
                balloon.close()
        n = sum(rows)
        if c["tool"] == "route_trace" and code == 0:
            routes, steps = os.path.join(self.out, c["id"] + ".routes"), os.path.join(self.out, c["id"] + ".steps.csv")
            for r in step_rows(steps, c, self.who):
                n += self.keep(c, dict(r, ram_limit_gb=leave))
                seen.append(1)
            if "--steps" not in cmd:
                with open(os.path.join(self.out, c["model"] + ".experts.json"), "w", encoding="utf-8") as f:
                    json.dump(expert_use(routes), f)
                n += 1
                seen.append(1)
            with open(routes, "rb") as a, gzip.open(routes + ".gz", "wb", 9) as b:
                shutil.copyfileobj(a, b)
            os.remove(routes)
        if late[0]:
            return "timeout", n, "longer than %d s" % limit
        if code:
            why = "signal %d" % -code if code < 0 else "exit code %d" % code
            return "failed", n, why + (": " + lines[-1] if lines else "")
        if trouble:
            return "failed", n, trouble[0]
        return ("ok", n, "") if seen else ("failed", 0, "no figure in the output")

    @staticmethod
    def complete(found, ssd, leave, fetched, memory):
        """Adds to the figures of one line what only this runner knows: memory on the card, bytes from the drive."""
        for r in found:
            lasted = r.pop("lasted", None)
            if ssd and leave:
                r["ram_limit_gb"] = leave
            if ssd and lasted and len(fetched) > 1:
                # the timing lines come at the end: count back from here
                end, start = fetched[-1], min(fetched, key=lambda x: abs(x[0] - (time.time() - lasted)))
                r["read_mb"] = round((end[1] - start[1]) / 1e6 / r["tokens"], 1)
        used = memory.take() if memory else 0
        if used > 0 and "ctx_size" in found[0]:
            found.append(dict({k: found[0][k] for k in ("ub", "kv", "ctx_size", "tables_in_ram", "pinned", "commit") if k in found[0]}, kind="vram", value=used))
        return found

    def kill(self):
        if self.child:
            with contextlib.suppress(OSError):
                os.killpg(self.child.pid, signal.SIGKILL)
                return
            # under sudo the tool belongs to root
            subprocess.run(["sudo", "-n", "kill", "-9", "--", "-%d" % self.child.pid], stderr=subprocess.DEVNULL)


# ------------------------------------------------------------------------------------------- the list for a new model
def header(path):
    """Keys and tensors of a GGUF file: (dict, [(name, dims, type, bytes)])"""
    kinds = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        take = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
        string = lambda: f.read(take("Q")).decode("utf-8", "replace")

        def value(t):
            if t in kinds:
                return take(kinds[t])
            if t == 8:
                return string()
            inner, n = take("I"), take("Q")
            return [value(inner) for _ in range(n)]

        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file: " + path)
        take("I")
        n_tensors, n_keys = take("Q"), take("Q")
        keys = {}
        for _ in range(n_keys):
            k = string()
            keys[k] = value(take("I"))
        found = []
        for _ in range(n_tensors):
            name = string()
            dims = [take("Q") for _ in range(take("I"))]
            found.append([name, dims, take("I"), take("Q")])
        end = os.path.getsize(path) - f.tell()
    order = sorted(range(len(found)), key=lambda i: found[i][3])
    sizes = {}
    for a, b in zip(order, order[1:] + [None]):
        sizes[a] = (found[b][3] if b is not None else end) - found[a][3]
    return keys, [(t[0], t[1], t[2], sizes[i]) for i, t in enumerate(found)]


def parts_of(path):
    m = re.search(r"-00001-of-(\d+)\.gguf$", path)
    return [path[: m.start()] + "-%05d-of-%s.gguf" % (i + 1, m[1]) for i in range(int(m[1]))] if m else [path]


def standard(path, name, tag, table, vram, short=False, cache_in_ram=False, in_file=False, ram=0, users=False):
    """The corners every new model gets: speed with the experts on the card and in RAM, both sets of processor kernels,
    batch sizes, cache types, a long context, several users, and the use of the experts. About 40 minutes for 30 GB.
    `short` is for a computer that is new and a model that is not: the figures that say how fast the computer is.
    `in_file`: the build can leave experts in the model file (--experts-ram). These corners do not want that, so they switch it
    off; with packed experts that needs room for all of them in `ram` bytes, and without it those corners are left out."""
    tensors = [t for p in parts_of(path) for t in header(p)[1]]
    layer = collections.Counter()
    lookup = 0
    for t, _, _, size in tensors:
        m = re.match(r"blk\.(\d+)\.ffn_\w*exps", t)
        if m:
            layer[int(m[1])] += size
        elif t.startswith("per_layer_token_embd"):
            lookup += size
    maps = any("_map_" in t[0] for t in tensors)
    apart = bool(table) or lookup > 0
    dense = sum(t[3] for t in tensors) - sum(layer.values()) - lookup
    # room for experts on the card, with 3 GB kept for the context and the work buffers
    room, there = vram * 2**20 - dense - 3e9, []
    for b in sorted(layer, reverse=True):
        room -= layer[b]
        if room < 0:
            break
        there.append(b)
    rest = "" if not apart else ";per_layer_token_embd=CPU"
    # (a build with --experts-ram computes the small tables beside the experts where it computes the experts, wherever they lie)
    what = "ffn_.*_(exps|map)" if maps and not in_file else "ffn_.*_exps"
    in_ram = '-ot "%s=CPU%s"' % (what, rest)
    left = [b for b in sorted(layer) if b not in there]
    split = "" if not left else '-ot "blk\\.(%s)\\.%s=CPU%s"' % ("|".join(map(str, left)), what, rest)
    lone = split or ('-ot "per_layer_token_embd=CPU"' if apart else "")
    base = "-m {model}" + (" --ple {table}" if table else "") + " -ngl 999"
    some = {"experts": "ram", "kernels": "packed", "layers": len(there)} if left else {}
    pack = " --no-host 1 -t {threads}" if left else ""
    out = []

    fits = not in_file or not ram or sum(layer.values()) * 1.03 + (dense if not vram else 0) + 5e9 < ram

    def add(kind, args, row=None, tool="llama-bench", **more):
        packed = (row or {}).get("kernels") == "packed"
        if in_file and tool == "llama-bench" and layer and (packed or (row or {}).get("kernels")):
            if packed and not fits:
                return
            args += " --experts-ram 0"
        out.append(dict({"id": "%s-%s" % (name, kind), "model": name, "tag": tag, "tool": tool, "args": args, "row": row or {}}, **more))

    alone = "-m {model}%s -ngl 0 -dev none" % (" --ple {table}" if table else "")
    if short and users:  # several chats at once, with all of the model on the card
        if vram and not left and not table:
            add("users", "%s %s -c 20480 -npp 512 -ntg 64 -npl 1,4,8,16 --output-format jsonl" % (base, lone), {}, "llama-batched-bench")
        return out
    if short:
        if vram:
            speed = "%s %s%s -fa 1 -p 512 -n 64 -d 0,8192,32768 -r 3 -o jsonl" % (base, lone, pack)
            if apart:  # llama-bench takes the same random tokens each time: at first their rows of the table are on the drive
                add("card-first", speed, dict(some, first=True))
            add("card", speed, some)
            add("card-q8_0", "%s %s%s -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 32768 -r 2 -o jsonl" % (base, lone, pack), some)
            if cache_in_ram:
                add("cache-in-ram", "%s %s%s -fa 1 -nkvo 1 -p 512 -n 64 -d 8192,32768 -r 2 -o jsonl" % (base, lone, pack), some)
            if layer:
                add("ram", "%s %s --no-host 1 -t {half},{threads} -p 512 -n 64 -r 3 -o jsonl" % (base, in_ram), {"experts": "ram", "kernels": "packed", "layers": 0})
                add("plain", "%s %s --repack 0 -t {threads} -b 4096 -ub 512,2048 -p 4096 -n 64 -r 2 -o jsonl" % (base, in_ram), {"experts": "ram", "kernels": "plain", "layers": 0})
                if not left:  # half of them, to see whether the two ends predict the middle
                    some_left = sorted(layer)[: len(layer) // 2]
                    half = '-ot "blk\\.(%s)\\.%s=CPU%s"' % ("|".join(map(str, some_left)), what, rest)
                    add("half", "%s %s --no-host 1 -t {threads} -p 512 -n 64 -r 2 -o jsonl" % (base, half), {"experts": "ram", "kernels": "packed", "layers": len(layer) - len(some_left)})
        add("processor", alone + " -t {half},{threads} -p 512 -n 64 -r 2 -o jsonl", {"kernels": "packed"})
        add("processor-plain", alone + " --repack 0 -t {threads} -p 512 -n 32 -r 2 -o jsonl", {"kernels": "plain"})
        add("processor-deep", alone + " -t {threads} -p 0 -n 32 -d 4096 -r 1 -o jsonl", {"kernels": "packed"})
        return out
    if vram:
        add("speed", "%s %s%s -p 512,4096 -n 64 -d 0,4096 -r 3 -o jsonl" % (base, lone, pack), some)
        if layer:
            # with the small tables beside the experts, and as the model cards say it: llama-bench takes both in one go
            both = in_ram if not maps else '-ot "ffn_.*_(exps|map)=CPU%s,ffn_.*_exps=CPU%s"' % (rest, rest)
            add("ram", "%s %s --no-host 1 -t {half},{threads} -p 512 -n 64 -r 3 -o jsonl" % (base, both), {"experts": "ram", "kernels": "packed", "layers": 0})
            add("plain", "%s %s --repack 0 -t {threads} -b 4096 -ub 512,2048,4096 -p 8192 -n 64 -r 2 -o jsonl" % (base, in_ram), {"experts": "ram", "kernels": "plain", "layers": 0})
            if not apart:
                add("pinned", "%s %s --repack 0 -lm none -t {threads} -b 4096 -ub 512,2048,4096 -p 8192 -n 0 -r 2 -o jsonl" % (base, in_ram), {"experts": "ram", "kernels": "plain", "layers": 0})
        for kv in ("q8_0", "q4_0"):
            add(kv, "%s %s%s -ctk %s -ctv %s -p 512 -n 64 -d 32768 -r 2 -o jsonl" % (base, lone, pack, kv, kv), some)
        add("long", "%s %s%s -p 512 -n 64 -d 32768,100000 -r 2 -o jsonl" % (base, lone, pack), some)
        if not table:  # llama-batched-bench accepts --ple and then ignores it
            batched = lone.replace(";", '" -ot "') + (" --no-host -t {threads}" if left else "")
            add("users", "%s %s -c 20480 -npp 512 -ntg 64 -npl 1,4,8,16 --output-format jsonl" % (base, batched), some, "llama-batched-bench")
    # the processor alone: these three give the calculator what a model needs outside its weights, and the plain kernels
    add("processor", alone + " -t {half},{threads} -p 512 -n 64 -r 2 -o jsonl", {"kernels": "packed"})
    add("processor-plain", alone + " --repack 0 -t {threads} -p 512 -n 64 -r 2 -o jsonl", {"kernels": "plain"})
    add("processor-deep", alone + " -t {threads} -p 0 -n 32 -d 4096 -r 1 -o jsonl", {"kernels": "packed"})
    if layer:
        add("experts", "{out}/%s-experts.routes -m {model}%s -t {threads} -n 4096 {texts}" % (name, " -m {table}" if table else ""), {}, "route_trace", limit=3600)
    return out


# ---------------------------------------------------------------------------------------------------------- the whole
def sample_texts(out):
    """Real text that every machine has: a module of Python as code, the documentation of others as prose."""
    code, prose, paths = text_of(statistics.__file__), "", []
    for name in ("statistics", "decimal", "doctest", "optparse", "pickletools", "random", "heapq", "fractions", "sched", "struct", "turtle", "datetime", "logging", "unittest"):
        with contextlib.suppress(ImportError):
            prose += (__import__(name).__doc__ or "") + "\n\n"
    for name, body in (("code", code), ("prose", prose + (argparse.__doc__ or "") + __doc__)):
        paths.append(os.path.join(out, "logs", name + ".txt"))
        with open(paths[-1], "w", encoding="utf-8") as f:
            f.write(body[:20000])  # about 5,000 tokens
    return paths


def main():
    if sys.argv[1:] == ["--pcie-test"]:
        print(json.dumps(pcie_test()))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="More at the top of the file.")
    ap.add_argument("out")
    ap.add_argument("--corners")
    ap.add_argument("--new")
    ap.add_argument("--table")
    ap.add_argument("--id", default="new")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tools", required=True)
    ap.add_argument("--models", default=".")
    ap.add_argument("--on")
    ap.add_argument("--model")
    ap.add_argument("--only")
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--text", action="append")
    ap.add_argument("--private")
    ap.add_argument("--source", default="own run")
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--cache-in-ram", action="store_true", help="with --short: the build has the cache in system memory that the card reads in place")
    ap.add_argument("--in-file", action="store_true", help="the build has --experts-ram: switch it off here, and leave out what does not fit into the RAM")
    ap.add_argument("--users", action="store_true", help="with --short: only several chats at once on the card")
    ap.add_argument("--list", action="store_true")
    o = ap.parse_args()
    if bool(o.corners) == bool(o.new):
        ap.error("give either --corners or --new")
    os.makedirs(os.path.join(o.out, "logs"), exist_ok=True)
    out = os.path.abspath(o.out)
    log = lambda s: print("[%5.1f min] %s" % ((time.time() - T0) / 60, s), flush=True)

    # one runner for a directory
    lock = open(os.path.join(out, "logs", "lock"), "w")
    if LINUX or sys.platform == "darwin":
        import fcntl
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("another run is using " + o.out, file=sys.stderr)
            return 2

    found = cards()
    if o.new:
        models = {o.id: {"file": os.path.abspath(o.new), "table": o.table and os.path.abspath(o.table)}}
        ram = int((re.search(r"MemTotal:\s*(\d+)", text_of("/proc/meminfo")) or [0, 0])[1]) * 1024
        limit = text_of("/sys/fs/cgroup/memory.max").strip()
        ram = min(ram, int(limit)) if limit.isdigit() else ram
        todo = standard(models[o.id]["file"], o.id, o.tag, models[o.id]["table"], sum(c["MiB"] for c in found), o.short, o.cache_in_ram, o.in_file, ram, o.users)
    else:
        with open(o.corners, encoding="utf-8") as f:
            spec = json.load(f)
        models, todo = spec["models"], spec["corners"]
    todo = [c for c in todo if (not o.on or c.get("on") == o.on) and (not o.model or c["model"] == o.model) and (not o.only or o.only in c["id"])]
    if not todo:
        print("no corner fits --on, --model and --only", file=sys.stderr)
        return 2
    if len({c["id"] for c in todo}) < len(todo):
        print("two corners have the same id", file=sys.stderr)
        return 2

    use = cores_to_use()
    if LINUX:
        os.sched_setaffinity(0, use)  # inherited by the tools: two of their threads never share a core
    # what must not appear in a result: names of this machine, its user and its directories, and the caller's own list
    names = {socket.gethostname(), socket.gethostname().split(".")[0], getpass.getuser(), os.path.basename(os.path.expanduser("~"))}
    names = {w for w in names if len(w) > 3 and w not in ("root", "ubuntu", "user", "localhost")}
    names |= {w.strip() for w in text_of(o.private).splitlines() if w.strip()} if o.private else set()
    if o.private and not text_of(o.private).strip():
        print("no words in " + o.private, file=sys.stderr)
        return 2
    paths = {os.path.abspath(p) for p in (out, o.tools, o.models, os.path.expanduser("~"), os.getcwd())} - {"/"}
    hidden = [(p, "<dir>") for p in sorted(paths, key=len, reverse=True)] + [(w, "<name>") for w in sorted(names, key=len, reverse=True)]

    def place(name):
        return name if not name or os.path.isabs(name) else os.path.join(o.models, name)

    def fill(c):
        m = models[c["model"]]
        values = {"model": place(m["file"]), "table": place(m.get("table")) or "", "threads": str(len(use)), "half": str(max(1, len(use) // 2)), "out": out, "text": (texts or [""])[0]}
        args = []
        for word in shlex.split(c["args"]):
            if word == "{texts}":
                args += texts
            else:
                args.append(re.sub(r"\{(model|table|threads|half|out|text)\}", lambda k: values[k[1]], word))
        tag = c.get("tag") or m.get("tag", "")
        c.setdefault("tag", tag)
        own = os.path.join(o.tools, tag, c["tool"])
        return [os.path.abspath(own if tag and os.path.exists(own) else os.path.join(o.tools, c["tool"]))] + args

    texts = [os.path.abspath(t) for t in o.text] if o.text else sample_texts(out)
    if o.list:
        for c in todo:
            print("# %s\n%s\n" % (c["id"], shlex.join(fill(c))))
        return 0

    first = next((p for c in todo for p in parts_of(place(models[c["model"]]["file"])) if os.path.exists(p)), None)
    where = os.path.join(out, "machines.json")
    known = json.loads(text_of(where, "{}") or "{}")
    same = hashlib.sha256((socket.gethostname() + str(processor()) + str(found)).encode()).hexdigest()[:12]
    kept = text_of(os.path.join(out, "logs", "this_machine")).split()
    if len(kept) == 2 and kept[0] == same and kept[1] in known:
        name = kept[1]
    else:
        log("measuring memory, PCIe and the drive")
        name, entry = facts(use, first, log)
        known[name] = entry
        with open(where + ".new", "w", encoding="utf-8") as f:
            json.dump(known, f, indent=1)
        os.replace(where + ".new", where)
        with open(os.path.join(out, "logs", "this_machine"), "w") as f:
            f.write(same + " " + name)
    e = known[name]
    who = {"id": name, "threads": len(use), "card": found[0]["id"] if found else None, "cards": len(found), "mac": slug(e["name"]) if e["base"] == "mac" else None}
    log("%s, %d cores, %s GB of RAM at %s GB/s, %s" % (e["name"], len(use), e["ramGB"], e["ramGBs"], " + ".join(c["id"] for c in found) or "no card"))

    r = Runner(out, who, hidden, o.source, o.tools)

    def leave(*_):
        r.kill()
        log("stopped; run the same line again to go on")
        os._exit(130)

    signal.signal(signal.SIGINT, leave)
    signal.signal(signal.SIGTERM, leave)
    mark = lambda c, cmd: hashlib.sha256(json.dumps([c["id"], c["args"], c.get("ram_limit_gb"), name]).encode()).hexdigest()[:12]
    done = {s["mark"] for s in map(json.loads, text_of(os.path.join(out, "state.jsonl")).splitlines()) if s["status"] == "ok"}
    bad = 0
    for c in todo:
        cmd = fill(c)
        m = mark(c, cmd)
        if m in done:
            log("%s: done before" % c["id"])
            continue
        if (time.time() - T0) / 60 >= o.minutes:
            log("%s: no time left" % c["id"])
            bad += 1
            continue
        t, load = time.time(), round(os.getloadavg()[0], 1)
        try:
            files = [p for f in ("file", "table") if models[c["model"]].get(f) for p in parts_of(place(models[c["model"]][f]))]
            missing = [p for p in files + cmd[:1] if not os.path.exists(p)]
            status, n, why = ("failed", 0, "missing: " + os.path.basename(missing[0])) if missing else r.run(c, cmd, files)
        except (RuntimeError, ValueError, KeyError, OSError) as err:  # a mistake in one corner must not end the others
            status, n, why = "failed", 0, "%s: %s" % (type(err).__name__, err)
        bad += status != "ok"
        r.append("state.jsonl", {"corner": c["id"], "mark": m, "status": status, "rows": n, "seconds": round(time.time() - t), "load": load, "why": r.clean(why)[:200]})
        log("%s: %s, %d figures, %d s%s" % (c["id"], status, n, time.time() - t, "  !! " + r.clean(why)[:160] if why else ""))
    log("run_corners: finished, %d of %d corners without a full result" % (bad, len(todo)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
