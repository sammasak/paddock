#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
W="${1:-$PWD/ptx-twice}"
K=_Z27pd_inkling2_attn_res_kernelILj1ELj3EEv11PdIk2StatesPKfS2_Pfjjf
[ ! -e "$W" ] || { echo "VERDICT setup: $W exists; name a new directory"; exit 2; }
mkdir -p "$W"
flags=(-O3 --threads 1 "-gencode=arch=compute_86,code=sm_86" -DPD_TC5_HOST=1 -DPD_BS_HOST=1
    -Xcompiler -fPIC --shared)
nvcc --version | tail -2

entry() {
    awk -v k="$K" 'index($0, ".entry " k "(") {on=1} on {print} on && $0 == "}" {exit}' "$1"
}
text() {
    objcopy -I elf64-little -O binary --only-section=".text.$K" "$1" "$1.k"
    echo "$(stat -c %s "$1.k") $(sha256sum < "$1.k" | cut -c1-16)"
}

for b in 1 2; do
    mkdir -p "$W/keep"
    echo "build $b: nvcc sm_86, intermediates kept in $W/keep"
    nvcc --keep --keep-dir "$W/keep" "${flags[@]}" -o "$W/keep/pack.so" "$here/pack.cu"
    mv "$W/keep" "$W/b$b"
    ptx=$(ls "$W/b$b"/*.ptx)
    [ "$(echo "$ptx" | wc -l)" = 1 ] || { echo "VERDICT setup: expected one .ptx, got: $ptx"; exit 2; }
    entry "$ptx" > "$W/b$b.entry.ptx"
    [ -s "$W/b$b.entry.ptx" ] || { echo "VERDICT setup: no .entry $K in $ptx"; exit 2; }
    cubin="$W/b$b/pack.cubin"
    echo "build $b: kernel .text $(text "$cubin")  entry ptx $(wc -l < "$W/b$b.entry.ptx") lines $(sha256sum < "$W/b$b.entry.ptx" | cut -c1-16)  whole ptx $(sha256sum < "$ptx" | cut -c1-16)"
done

for f in "$W/b1"/*.ii "$W/b1"/*.cudafe1.*; do
    [ -e "$f" ] || continue
    g="$W/b2/$(basename "$f")"
    if cmp -s "$f" "$g"; then echo "cicc input $(basename "$f"): identical"
    else echo "cicc input $(basename "$f"): DIFFERS"; diff "$f" "$g" > "$W/input.diff" || true; head -12 "$W/input.diff"; fi
done

if cmp -s "$W/b1.entry.ptx" "$W/b2.entry.ptx"; then
    echo "VERDICT ptx-identical: the .entry $K PTX is byte-identical across the two builds"
    exit 0
fi
echo "VERDICT ptx-differs: the .entry $K PTX differs across the two builds; first differing lines:"
diff "$W/b1.entry.ptx" "$W/b2.entry.ptx" > "$W/entry.diff" || true
head -24 "$W/entry.diff"
echo "differing lines in the entry: $(grep -c '^[<>]' "$W/entry.diff")"
exit 1
