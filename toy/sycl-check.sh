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
run devices 300 "$o" test -b none -o NONE
for t in q4_0 t3_2 p5_1 u27_1 u81_1; do
    run mul_mat.$t 1200 "$o" test -b SYCL0 -o MUL_MAT -p "type_a=$t,type_b=f32.*bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\]"
    run mul_mat_id.$t 1200 "$o" test -b SYCL0 -o MUL_MAT_ID -p "type_a=$t,"
    run cpy.$t 600 "$o" test -b SYCL0 -o CPY -p "type_(src|dst)=$t,"
    run get_rows.$t 600 "$o" test -b SYCL0 -o GET_ROWS -p "type=$t,"
done
for t in f32 q8_0; do run mul_mat_id.$t 1200 "$o" test -b SYCL0 -o MUL_MAT_ID -p "type_a=$t,"; done
D='blk.*(attn_|hc_|ssm_out|ssm_beta|shexp|indexer|ple_key|ple_value).*\.weight' E='.*(up|gate|down)_exps\.weight' EH='.*exps_hi\.weight'
O='output_hi\.weight=U81_1,output_lo\.weight=U27_1,token_embd\.weight=U27_1'
q="$E=Q8_0,$EH=Q8_0,$D=Q8_0,output_(hi|lo)\.weight=Q8_0,token_embd\.weight=Q8_0"
run toy.control 1200 "$b/bin/toy-q4e" SYCL0 640 640 640 16 4 1 "$q"
tail -5 out.toy.control.txt | cut -c1-300
run toy.fork 1200 "$b/bin/toy-q4e" SYCL0 512 512 512 32 8 7 "$E=T3_2,$EH=P5_1,$D=U27_1,$O"
tail -5 out.toy.fork.txt | cut -c1-300
