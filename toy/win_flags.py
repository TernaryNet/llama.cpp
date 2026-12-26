# win_flags.py <source tree>: builds ggml-cpu on Windows with several pairs of compilers and with the instruction sets switched on by hand,
# so that the machine's own processor does not decide which files are compiled how. Prints the flags of a C and of a C++ file. Runs nothing.
import json, os, re, subprocess, sys

src = sys.argv[1]
pairs = [("cl", "cl"), ("cl", "icx"), ("icx", "icx"), ("clang-cl", "clang-cl"), ("clang", "clang++")]
common = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DBUILD_SHARED_LIBS=ON", "-DGGML_NATIVE=OFF",
          "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_COMMON=OFF"]
avx2 = ["-DGGML_SSE42=ON", "-DGGML_AVX=ON", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON", "-DGGML_BMI2=ON"]
sets = {
    "avx2": avx2,
    "avx2+avxvnni": avx2 + ["-DGGML_AVX_VNNI=ON"],
    "avx512": avx2 + ["-DGGML_AVX512=ON"],
    "avx512+vbmi+vnni+avxvnni": avx2 + ["-DGGML_AVX512=ON", "-DGGML_AVX512_VBMI=ON", "-DGGML_AVX512_VNNI=ON", "-DGGML_AVX_VNNI=ON"],
}
failed = []
for c, cxx in pairs:
    for name, options in sets.items():
        d = "b_%s_%s_%s" % (c, cxx.replace("+", "p"), re.sub(r"\W", "_", name))
        def run(args, log):
            with open(log, "w") as f:
                return subprocess.run(args, stdout=f, stderr=subprocess.STDOUT).returncode
        code = run(["cmake", "-S", src, "-B", d, "-DCMAKE_C_COMPILER=" + c, "-DCMAKE_CXX_COMPILER=" + cxx] + common + options, d + ".cfg.txt")
        what = "configure"
        if code == 0:
            for command in json.load(open(os.path.join(d, "compile_commands.json"))):
                file = command["file"].replace("\\", "/")
                if file.endswith(("ggml-cpu/arch/x86/quants.c", "ggml-cpu/repack-fork.cpp")):
                    flags = re.findall(r"(?:[-/]arch:\S+|-m(?:avx|sse|f16c|fma|bmi)\S*|-D(?:__|GGML_)(?:AVX|BMI|FMA|F16C|SSE)\S*)", command["command"])
                    print("  flags  %-26s %-16s %s" % (name, os.path.basename(file), " ".join(flags)))
            code = run(["cmake", "--build", d, "--target", "ggml-cpu"], d + ".build.txt")
            what = "build"
        print("%-4s %s + %s, %s: %s exit %d" % ("OK" if code == 0 else "FAIL", c, cxx, name, what, code), flush=True)
        if code:
            failed.append(d)
            text = open(d + (".build.txt" if what == "build" else ".cfg.txt"), errors="replace").read()
            errors = re.findall(r".*error.*", text)
            print("\n".join(line[:260] for line in (errors or text.splitlines()[-15:])[:3]), flush=True)
print("%d of %d failed" % (len(failed), len(pairs) * len(sets)))
sys.exit(bool(failed))
