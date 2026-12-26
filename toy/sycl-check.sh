#!/bin/bash
# sycl-check.sh <build>: what the SYCL backend does with this fork's weight types, on Intel's OpenCL runtime for processors
b=$1; export ONEAPI_DEVICE_SELECTOR=opencl:cpu TMPDIR=${RUNNER_TEMP:-/tmp}
run() { # <name> <seconds> <command ...>: the last lines, and how it ended
    local name=$1 s=$2; shift 2
    timeout "$s" "$@" > "out.$name.txt" 2>&1; local code=$?
    echo "== $name: exit $code, OK $(grep -ac '1;32mOK\|: OK' "out.$name.txt"), FAIL $(grep -ac 'FAIL' "out.$name.txt"), not supported $(grep -ac 'not supported' "out.$name.txt")"
    grep -aE 'tests passed|fatal error|ASSERT|terminate|what\(\)' "out.$name.txt" | sort | uniq -c | head -5
    [ $code = 0 ] || tail -3 "out.$name.txt" | cut -c1-300
}
sycl-ls
o=$b/bin/test-backend-ops
if [ "${OPS:-0}" = 1 ]; then
    for t in q4_0 t3_2 p5_1 u27_1 u81_1; do
        run mul_mat.$t 1200 "$o" test -b SYCL0 -o MUL_MAT -p "type_a=$t,type_b=f32.*bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\]"
        run mul_mat_id.$t 1200 "$o" test -b SYCL0 -o MUL_MAT_ID -p "type_a=$t,"
        run cpy.$t 600 "$o" test -b SYCL0 -o CPY -p "type_(src|dst)=$t,"
        run get_rows.$t 600 "$o" test -b SYCL0 -o GET_ROWS -p "type=$t,"
    done
    for t in f32 q8_0; do run mul_mat_id.$t 1200 "$o" test -b SYCL0 -o MUL_MAT_ID -p "type_a=$t,"; done
fi
D='blk.*(attn_|hc_|ssm_out|ssm_beta|shexp|indexer|ple_key|ple_value).*\.weight' E='.*(up|gate|down)_exps\.weight' EH='.*exps_hi\.weight'
O='output_hi\.weight=U81_1,output_lo\.weight=U27_1,token_embd\.weight=U27_1'
q="$E=Q8_0,$EH=Q8_0,$D=Q8_0,output_(hi|lo)\.weight=Q8_0,token_embd\.weight=Q8_0"
# the processor has none of the GPU's explicit SIMD instructions: first without them, then without everything that can be switched off
export GGML_SYCL_ENABLE_ESIMD=0 GGML_SYCL_MMID_ESIMD=0 GGML_SYCL_ENABLE_XMX_ESIMD=0 GGML_SYCL_FA_DPAS=0
toys() { # <name of the settings>
    run toy.control.$1 1200 "$b/bin/toy-q4e" SYCL0 640 640 640 16 4 1 "$q"
    tail -5 out.toy.control.$1.txt | cut -c1-300
    run toy.fork.$1 1200 "$b/bin/toy-q4e" SYCL0 512 512 512 32 8 7 "$E=T3_2,$EH=P5_1,$D=U27_1,$O"
    tail -5 out.toy.fork.$1.txt | cut -c1-300
}
toys noesimd
export GGML_SYCL_ENABLE_FUSION=0 GGML_SYCL_ENABLE_OPT=0 GGML_SYCL_ENABLE_FLASH_ATTN=0 GGML_SYCL_FA_ONEDNN=0 GGML_SYCL_ENABLE_MKL_FA=0 GGML_SYCL_MMID_SCHED=0 GGML_SYCL_USE_ASYNC_MEM_OP=0
toys plain
# which operation comes last before an error
export GGML_SYCL_DEBUG=1
toys debug > /dev/null
for n in control fork; do echo "== last operations, $n"; tail -c 6000 out.toy.$n.debug.txt | tail -30 | cut -c1-260; tail -c 400000 out.toy.$n.debug.txt > cut.txt; mv cut.txt out.toy.$n.debug.txt; done
