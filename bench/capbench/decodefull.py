#!/usr/bin/env python3
"""decodefull.py --base URL --tokens N --out FILE: decode speed at a full context and prefix reuse on an exact repeat.
Sends the same haystack of about N tokens twice with a 128-token answer forced (ignore_eos, greedy, seed 7, thinking
off); each request's tokens after the first are timed, so decode tok/s is measured at that context. The second request
shows what the prefix cache resumed (cached tokens, TTFT). One JSON line per request to stdout and FILE."""
import argparse, json, pathlib, random, sys, time, urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import capbench as cb  # noqa: E402


def run(base, text, n):
    body = {"model": "default", "messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "seed": cb.SEED,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    t0 = time.time(); ts = []; usage = None
    with cb.post(base, "/v1/chat/completions", body) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:]); usage = d.get("usage") or usage
            if any((c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("reasoning_content") for c in d.get("choices", [])):
                ts.append(time.time())
    u = usage or {}
    return {"prompt_tokens": u.get("prompt_tokens"), "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": u.get("completion_tokens"), "ttft_s": round(ts[0] - t0, 2) if ts else None,
            "decode_tps": round((u.get("completion_tokens", 1) - 1) / (time.time() - ts[0]), 2) if ts else None,
            "wall_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    probe = cb.haystack(random.Random(1), 400)
    tps = run(a.base, " ".join(probe), 1)["prompt_tokens"] / 400
    text = " ".join(cb.haystack(random.Random(a.tokens + 99), int((a.tokens - 300) / tps))) + "\n\nContinue this log with more entries in the same style."
    with open(a.out, "a") as f:
        for k in ("first", "repeat"):
            r = {"tokens": a.tokens, "kind": k, **run(a.base, text, 128)}
            f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)


if __name__ == "__main__":
    sys.exit(main())
