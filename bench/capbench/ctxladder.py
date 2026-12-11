#!/usr/bin/env python3
"""ctxladder.py: how one served context size behaves, over the OpenAI chat API (greedy, seed 7, thinking off).

  ctxladder.py --base http://HOST:PORT --size N --out DIR [--fills 0.25,0.5] [--decode-tokens 128]

Requests, in order (each prints one line and appends to DIR/ladder.jsonl):
  short    a 59-token prompt, 128 tokens out: decode tok/s at an empty context
  fill-F   for each F in --fills: a cold haystack of F x N tokens (its own seed, so no prefix reuse): TTFT,
           prefill tok/s = prompt tokens / TTFT
  full-k   one haystack filling N less 512 tokens with five passphrases at 10/30/50/70/90 percent depth; request
           k asks for passphrase k (k = 1..5) on the same text, so request 1 is a cold prefill of the full window
           and 2..5 resume it from the prefix cache (cached tokens, TTFT); each scores exact-match recall, and
           request 1's tokens after the first give decode tok/s at a full context
  repeat   request 1 again, unchanged: the prefix cache's best case
Haystack sentences come from capbench's generator; the size of a sentence in tokens is measured once on the server."""
import argparse, json, pathlib, random, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import capbench as cb  # noqa: E402


def ask(a, text, n):
    return cb.chat(a, [{"role": "user", "content": text}], n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True); ap.add_argument("--size", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fills", default="0.25,0.5"); ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--effort", default="off")
    a = ap.parse_args(); a.think = "off"; a.gate = False
    o = pathlib.Path(a.out); o.mkdir(parents=True, exist_ok=True); log = open(o / "ladder.jsonl", "a")

    def rec(kind, r, **kw):
        row = {"size": a.size, "kind": kind, **kw, **{k: r.get(k) for k in ("prompt_tokens", "cached_tokens", "completion_tokens",
               "ttft_s", "decode_tps", "wall_s", "finish")}, "answer": (r.get("content") or "")[:120]}
        if r.get("prompt_tokens") and r.get("ttft_s"):
            row["prefill_tps"] = round(r["prompt_tokens"] / r["ttft_s"], 1)
        log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)

    rec("short", ask(a, "Write a short paragraph about why the sky is blue.", a.decode_tokens))
    probe = cb.haystack(random.Random(1), 400)
    tps = ask(a, " ".join(probe), 1)["prompt_tokens"] / 400  # tokens a sentence on this server's tokenizer
    for f in [float(x) for x in a.fills.split(",") if x]:
        sents = cb.haystack(random.Random(int(f * 1000) + a.size), int((f * a.size - 200) / tps))
        rec(f"fill-{f}", ask(a, " ".join(sents) + "\n\nIn one sentence, what is this text about?", 32), fill=f)
    rng = random.Random(cb.SEED + a.size)
    sents = cb.haystack(random.Random(a.size), int((a.size - 512) / tps))
    secrets = []
    for k, depth in enumerate((0.1, 0.3, 0.5, 0.7, 0.9), 1):
        s = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5)) + f"-{rng.randint(1000, 9999)}"
        secrets.append(s)
        sents.insert(int(len(sents) * depth) + k - 1, f"Passphrase number {k} for the vault is {s}.")
    body = " ".join(sents)
    for k in range(1, 6):
        r = ask(a, body + f"\n\nWhat is passphrase number {k} for the vault? Answer with the passphrase only.",
                a.decode_tokens if k == 1 else 32)
        rec(f"full-{k}", r, depth=(0.1, 0.3, 0.5, 0.7, 0.9)[k - 1], secret=secrets[k - 1], recall=secrets[k - 1] in (r.get("content") or ""))
    r = ask(a, body + "\n\nWhat is passphrase number 1 for the vault? Answer with the passphrase only.", a.decode_tokens)
    rec("repeat", r, secret=secrets[0], recall=secrets[0] in (r.get("content") or ""))


if __name__ == "__main__":
    sys.exit(main())
