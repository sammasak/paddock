# gguf_head.py <url> [bytes]: parse a GGUF header from the first <bytes> of a URL (HTTP Range), print the
# architecture keys and a count of tensor types by name pattern. Stdlib only.
import collections, re, struct, sys, urllib.request
url = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 16 << 20
buf = open(url, "rb").read(); o = 0
def rd(fmt):
    global o; v = struct.unpack_from("<" + fmt, buf, o); o += struct.calcsize("<" + fmt); return v[0]
def rs():
    global o; l = rd("Q"); s = buf[o:o + l].decode("utf-8", "replace"); o += l; return s
SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def val(t):
    if t == 8: return rs()
    if t == 9:
        et = rd("I"); c = rd("Q"); return [val(et) for _ in range(c)] if c < 64 else f"<array {c} of type {et}>" + ("" if [val(et) for _ in range(c)] else "")
    return rd(SC[t])
assert buf[:4] == b"GGUF", buf[:4]; o = 4; ver = rd("I"); nt = rd("Q"); nkv = rd("Q")
print("version", ver, "tensors", nt, "kv", nkv)
for _ in range(nkv):
    k = rs(); t = rd("I"); v = val(t)
    if not k.startswith("tokenizer.") or k in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
        print("KV", k, v if not isinstance(v, str) or len(v) < 200 else v[:200] + "...")
TY = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
      13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
      22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 39: "MXFP4"}
c = collections.Counter()
for _ in range(nt):
    name = rs(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; t = rd("I"); rd("Q")
    c[(re.sub(r"\d+", "N", name), TY.get(t, t))] += 1
for (k, t), m in sorted(c.items()): print("T", k, t, m)
