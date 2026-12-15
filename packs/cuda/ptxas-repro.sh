#!/usr/bin/env bash
# ptxas-repro.sh [WORKDIR]: is ptxas deterministic on identical input? (sammasak/paddock#44)
#
# Two Nix builds of the kernel pack at 4fcba3e differed in one kernel only,
# pd_inkling2_attn_res_kernel<1,3> in an sm_86 cubin (0x3b00 vs 0x3a80 bytes of
# .text), with ASLR already off in the Nix sandbox. This compiles pack.cu once
# for sm_86 with the release pack's defines, keeping the intermediates, then
# runs each ptxas step nvcc used five more times on the same PTX and compares
# that kernel's .text (and the whole cubin) across the runs.
#
# Needs nvcc, ptxas and binutils on PATH and about 5 GB of RAM; no GPU. From
# the repo root:
#   nix develop .#paddock-cuda-pack --command bash packs/cuda/ptxas-repro.sh /tmp/ptxas-repro
# Prints one line per run and a VERDICT line; exit 0 identical, 1 differs,
# 2 the setup failed.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
W="${1:-$PWD/ptxas-repro}"
K=_Z27pd_inkling2_attn_res_kernelILj1ELj3EEv11PdIk2StatesPKfS2_Pfjjf
RUNS=5
[ ! -e "$W" ] || { echo "VERDICT setup: $W exists; name a new directory"; exit 2; }
mkdir -p "$W/keep"
# the release pack's flags for 86,100,120 (build.sh), with sm_86 the only target
flags=(-O3 --threads 1 "-gencode=arch=compute_86,code=sm_86" -DPD_TC5_HOST=1 -DPD_BS_HOST=1
    -Xcompiler -fPIC --shared)
nvcc --version | tail -2 | tee "$W/nvcc.txt"
nvcc --dryrun --keep --keep-dir "$W/keep" "${flags[@]}" -o "$W/pack.so" "$here/pack.cu" \
    > "$W/dryrun.txt" 2>&1
echo "compiling pack.cu for sm_86 (keeping intermediates) - this takes a while"
nvcc --keep --keep-dir "$W/keep" "${flags[@]}" -o "$W/pack.so" "$here/pack.cu"
# the ptxas steps nvcc ran, with the variable assignments they may read
grep -E '^#\$ (_[A-Z_]+_=|ptxas )' "$W/dryrun.txt" | sed 's/^#\$ //' > "$W/steps.sh"
n=$(grep -c '^ptxas ' "$W/steps.sh") || true
[ "$n" -ge 1 ] || { echo "VERDICT setup: no ptxas step in nvcc --dryrun"; exit 2; }
text() {  # text CUBIN: "<.text bytes> <sha256 of the kernel's .text>"
    # a CUDA ELF's machine is unknown to binutils, so read it as generic ELF
    local err
    if ! err=$(objcopy -I elf64-little -O binary --only-section=".text.$K" "$1" "$1.k" 2>&1); then
        echo "VERDICT setup: objcopy on $1: $err" >&2
        exit 2
    fi
    [ -s "$1.k" ] && echo "$(stat -c %s "$1.k") $(sha256sum < "$1.k" | cut -c1-16)" || echo "absent -"
}
differ=0; found=0
for j in $(seq "$n"); do
    line=$(grep '^ptxas ' "$W/steps.sh" | sed -n "${j}p")
    orig=$(sed -E 's/.* -o "?([^" ]+)"?.*/\1/' <<<"$line")
    [ -f "$orig" ] || { echo "VERDICT setup: ptxas output $orig missing"; exit 2; }
    first="$(text "$orig")"
    echo "step $j run 0 (nvcc): kernel .text $first  cubin $(sha256sum < "$orig" | cut -c1-16)"
    [ "${first%% *}" = absent ] && continue
    found=1
    for r in $(seq "$RUNS"); do
        out="$W/step$j-run$r.cubin"
        ( grep -E '^_[A-Z_]+_=' "$W/steps.sh" | sed 's/^/export /'; echo "${line/$orig/$out}" ) > "$W/run.sh"
        bash "$W/run.sh"
        t="$(text "$out")"
        echo "step $j run $r: kernel .text $t  cubin $(sha256sum < "$out" | cut -c1-16)"
        [ "$t" = "$first" ] || differ=1
    done
done
[ "$found" = 1 ] || { echo "VERDICT setup: $K not in any sm_86 cubin"; exit 2; }
if [ "$differ" = 0 ]; then
    echo "VERDICT identical: ptxas gave the same $K code on $RUNS reruns of identical PTX"
else
    echo "VERDICT differs: ptxas gave different $K code from identical PTX"
    exit 1
fi
