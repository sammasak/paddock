#!/usr/bin/env python3
"""capbench.py: one model, five capability dimensions, greedy (temperature 0) with a fixed seed, over the
OpenAI chat API of a Paddock runner.

  capbench.py --base http://HOST:PORT --label NAME --out DIR [--dims needle,tools,code,if]
              [--think off|default] [--needle-sizes 4096,8192,16384,32768] [--gate]

Dimensions (fixtures.json beside this file, made by make_fixtures.py, proven by check_fixtures.py):
  needle  a passphrase hidden at 5 depths (10/30/50/70/90 percent) in a seeded haystack at each size; exact match of
          the passphrase in the answer. Also gives TTFT at each size (the context dimension's timing).
  tools   20 tool-call prompts: valid JSON arguments, right tool (or no call), right arguments.
  code    20 Python functions with hidden tests, pass@1; the model's code runs in bubblewrap (no network, read-only
          root, 10 s).
  if      10 prompts with checkable format constraints, all checks must hold.
--think off: chat_template_kwargs enable_thinking false and reasoning_effort "off" (the runner's effort names);
default: no kwargs. Scoring reads the answer (`content`) only; reasoning is recorded. --gate waits before each
request until the server reports no running or waiting request (shares a live service with Pi runs).
Writes DIR/raw.jsonl (one line a request) and DIR/summary.json; prints one table a dimension."""
import argparse, json, pathlib, random, re, subprocess, sys, tempfile, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
SEED = 7


def post(base, path, body, timeout=1800):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def idle(base):
    for _ in range(360):
        try:
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                busy = sum(float(l.split()[-1]) for l in r.read().decode().splitlines()
                           if l.startswith(("paddock_num_requests_running ", "paddock_num_requests_waiting ")))
            if busy == 0:
                return
        except OSError:
            return
        time.sleep(10)


def chat(a, messages, max_tokens, tools=None):
    """Streamed greedy request; returns content, reasoning, tool_calls, usage, ttft, decode tok/s, finish."""
    if a.gate:
        idle(a.base)
    body = {"model": "default", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": SEED,
            "stream": True, "stream_options": {"include_usage": True}}
    if a.think == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": a.effort}
    if tools:
        body["tools"] = tools
    t0 = time.time(); ts = []; content = []; reasoning = []; calls = {}; usage = None; finish = None
    with post(a.base, "/v1/chat/completions", body) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:]); usage = d.get("usage") or usage
            for c in d.get("choices", []):
                dl = c.get("delta") or {}; got = False
                if dl.get("content"):
                    content.append(dl["content"]); got = True
                if dl.get("reasoning_content"):
                    reasoning.append(dl["reasoning_content"]); got = True
                for tc in dl.get("tool_calls") or []:
                    e = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""}); got = True
                    fn = tc.get("function") or {}
                    e["name"] += fn.get("name") or ""; e["arguments"] += fn.get("arguments") or ""
                if got:
                    ts.append(time.time())
                finish = c.get("finish_reason") or finish
    u = usage or {}
    return {"content": "".join(content), "reasoning": "".join(reasoning), "tool_calls": [calls[k] for k in sorted(calls)],
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "finish": finish,
            "ttft_s": round(ts[0] - t0, 2) if ts else None, "wall_s": round(time.time() - t0, 2),
            "decode_tps": round((len(ts) - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 1 and ts[-1] > ts[0] else None}


# ---- needle ----
SUBJ = "archivist harbour clerk river miller orchard lantern meadow ledger weaver forge tower".split()
VERB = "recorded counted carried painted repaired measured described weighed copied sorted".split()
OBJ = "the barrels the letters the sacks of grain the old maps the copper pots the wool bales the lamps the ropes".split(" the ")


def haystack(rng, n_sentences):
    return [f"The {rng.choice(SUBJ)} {rng.choice(VERB)} the {rng.choice(OBJ).strip()} on day {rng.randint(1, 999)}."
            for _ in range(n_sentences)]


def needle(a, out):
    rng = random.Random(SEED)
    probe = haystack(random.Random(1), 400)
    r = chat(a, [{"role": "user", "content": " ".join(probe)}], 1)
    tok_per_sentence = r["prompt_tokens"] / 400
    rows = []
    for size in a.needle_sizes:
        n = int((size - 120) / tok_per_sentence)
        base_sents = haystack(random.Random(size), n)
        for depth in (0.1, 0.3, 0.5, 0.7, 0.9):
            word = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5))
            secret = f"{word}-{rng.randint(1000, 9999)}"
            sents = list(base_sents); sents.insert(int(len(sents) * depth), f"The secret passphrase for the vault is {secret}.")
            q = " ".join(sents) + "\n\nWhat is the secret passphrase for the vault? Answer with the passphrase only."
            try:
                r = chat(a, [{"role": "user", "content": q}], a.needle_max)
                ok = secret in r["content"]
            except Exception as e:
                r, ok = {"error": str(e)[:300]}, False
            row = {"dim": "needle", "size": size, "depth": depth, "secret": secret, "pass": ok, **r}
            rows.append(row); out.write(json.dumps(row) + "\n"); out.flush()
            print(f"needle {size} {depth} {'PASS' if ok else 'fail'} prompt={r.get('prompt_tokens')} ttft={r.get('ttft_s')} {r.get('content', '')[:40]!r}", flush=True)
    return rows


# ---- tools ----
def norm(v):
    return v.strip().lower() if isinstance(v, str) else [norm(x) for x in v] if isinstance(v, list) else v


def tools(a, out, fx):
    rows = []
    for t in fx["tools"]:
        r = chat(a, [{"role": "user", "content": t["prompt"]}], 1024, tools=t["tools"])
        exp = t["expect"]; calls = r["tool_calls"]
        valid = all(_json_ok(c["arguments"]) for c in calls)
        if exp["tool"] is None:
            right_tool = not calls; right_args = not calls
        else:
            right_tool = bool(calls) and calls[0]["name"] == exp["tool"]
            args = json.loads(calls[0]["arguments"]) if right_tool and valid else {}
            right_args = right_tool and all(k in args and norm(args[k]) == norm(v) for k, v in exp["args"].items())
        row = {"dim": "tools", "id": t["id"], "valid_json": valid, "right_tool": right_tool, "right_args": right_args, **r}
        rows.append(row); out.write(json.dumps(row) + "\n"); out.flush()
        print(f"tools {t['id']} json={valid} tool={right_tool} args={right_args} {calls[:1]}", flush=True)
    return rows


def _json_ok(s):
    try:
        json.loads(s or "{}"); return True
    except ValueError:
        return False


# ---- code ----
RUNNER = r'''
import json, sys
ns = {}
exec(open(sys.argv[1]).read(), ns)
f = ns[sys.argv[2]]
tests = json.load(open(sys.argv[3]))
ok = 0
for args, want in tests:
    try:
        got = f(*args)
        ok += got == want or (isinstance(want, float) and isinstance(got, (int, float)) and abs(got - want) < 1e-9)
    except Exception:
        pass
print(json.dumps({"passed": ok, "total": len(tests)}))
'''


def run_sandboxed(src, fname, tests):
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)
        (p / "cand.py").write_text(src); (p / "run.py").write_text(RUNNER); (p / "tests.json").write_text(json.dumps(tests))
        py = str(pathlib.Path(sys.executable).resolve())
        cmd = ["bwrap", "--ro-bind", "/nix", "/nix", "--ro-bind", d, "/w", "--proc", "/proc", "--dev", "/dev",
               "--unshare-all", "--die-with-parent", "--chdir", "/w", py, "-I", "/w/run.py", "/w/cand.py", fname, "/w/tests.json"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            return json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {"passed": 0, "total": len(tests), "err": r.stderr[-300:]}
        except (subprocess.TimeoutExpired, ValueError) as e:
            return {"passed": 0, "total": len(tests), "err": str(e)[:200]}


def code(a, out, fx):
    rows = []
    for c in fx["code"]:
        fname = re.match(r"def (\w+)", c["signature"]).group(1)
        prompt = (f"Write a Python 3 function with exactly this signature:\n\n{c['signature']}\n\n{c['description']}\n\n"
                  "Use only the standard library. Reply with one ```python code block containing the complete function "
                  "(and any imports it needs), nothing else.")
        r = chat(a, [{"role": "user", "content": prompt}], 1536)
        m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", r["content"], re.S)
        src = m[0] if m else r["content"]
        res = run_sandboxed(src, fname, c["tests"])
        ok = res["passed"] == res["total"]
        row = {"dim": "code", "id": c["id"], "pass": ok, "tests": res, **r}
        rows.append(row); out.write(json.dumps(row) + "\n"); out.flush()
        print(f"code {c['id']} {'PASS' if ok else 'fail'} {res.get('passed')}/{res.get('total')} finish={r['finish']}", flush=True)
    return rows


# ---- instruction following ----
def check(kind, args, text):
    t = text.strip(); lines = [l for l in t.splitlines() if l.strip()]
    words = re.findall(r"[A-Za-z']+", t)
    if kind == "bullets_exact":
        return sum(1 for l in lines if re.match(r"\s*[-*+]\s+\S", l)) == args[0]
    if kind == "no_other_lines":
        return all(re.match(r"\s*[-*+]\s+\S", l) for l in lines)
    if kind == "all_lowercase":
        return t == t.lower() and any(ch.isalpha() for ch in t)
    if kind == "max_sentences":
        return len([s for s in re.split(r"[.!?]+", t) if s.strip()]) <= args[0]
    if kind in ("json_keys", "json_types"):
        try:
            o = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", t))
        except ValueError:
            return False
        if kind == "json_keys":
            return isinstance(o, dict) and set(o) == set(args[0])
        return all(type(o.get(k)).__name__ == v for k, v in args[0].items())
    if kind == "not_contains_char":
        return args[0] not in t.lower()
    if kind == "min_words":
        return len(words) >= args[0]
    if kind == "one_line":
        return len(lines) == 1
    if kind == "comma_items_sorted":
        items = [x.strip().rstrip(".") for x in t.split(",")]
        return len(items) == args[0] and items == sorted(items, key=str.lower) and all(items)
    if kind == "paragraphs_exact":
        paras = [p for p in re.split(r"\n\s*\n", t) if p.strip()]
        return len(paras) == args[0] and all(len([s for s in re.split(r"[.!?]+", p) if s.strip()]) == 1 for p in paras)
    if kind == "one_of":
        return t in args[0]
    if kind == "regex_full":
        return re.fullmatch(args[0], t) is not None
    if kind == "word_range":
        return args[0] <= len(words) <= args[1]
    if kind == "ends_with_word":
        return bool(words) and words[-1].lower() == args[0]
    if kind == "lines_exact":
        return [l.strip() for l in lines] == args[0]
    raise ValueError(kind)


def iff(a, out, fx):
    rows = []
    for p in fx["if"]:
        r = chat(a, [{"role": "user", "content": p["prompt"]}], 512)
        res = {c[0]: check(c[0], c[1:], r["content"]) for c in p["checks"]}
        ok = all(res.values())
        row = {"dim": "if", "id": p["id"], "pass": ok, "checks": res, **r}
        rows.append(row); out.write(json.dumps(row) + "\n"); out.flush()
        print(f"if {p['id']} {'PASS' if ok else 'fail'} {res} {r['content'][:60]!r}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True); ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dims", default="needle,tools,code,if"); ap.add_argument("--think", choices=["off", "default"], default="off")
    ap.add_argument("--needle-sizes", default="4096,8192,16384,32768"); ap.add_argument("--gate", action="store_true")
    ap.add_argument("--effort", default="off", help="reasoning_effort with --think off; Inkling's template has no off, its least is low")
    ap.add_argument("--needle-max", type=int, default=64, help="answer budget for a needle request")
    a = ap.parse_args()
    a.needle_sizes = [int(x) for x in a.needle_sizes.split(",")]
    fx = json.loads((HERE / "fixtures.json").read_text())
    o = pathlib.Path(a.out); o.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(a.base + "/v1/models", timeout=10) as r:
        served = [m["id"] for m in json.load(r)["data"]]
    summary = {"label": a.label, "served": served, "think": a.think, "effort": a.effort, "needle_max": a.needle_max, "seed": SEED, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(o / "raw.jsonl", "a") as out:
        for d in a.dims.split(","):
            rows = {"needle": needle, "tools": tools, "code": code, "if": iff}[d](a, out, *([] if d == "needle" else [fx]))
            if d == "needle":
                summary["needle"] = {str(s): {"pass": sum(r["pass"] for r in rows if r["size"] == s), "of": 5,
                                              "prompt_tokens": max((r.get("prompt_tokens") or 0) for r in rows if r["size"] == s),
                                              "ttft_s": [r.get("ttft_s") for r in rows if r["size"] == s]} for s in a.needle_sizes}
            elif d == "tools":
                summary["tools"] = {k: sum(r[k] for r in rows) for k in ("valid_json", "right_tool", "right_args")} | {"of": len(rows)}
            else:
                summary[d] = {"pass": sum(r["pass"] for r in rows), "of": len(rows),
                              "length_cut": sum(r["finish"] == "length" for r in rows)}
            (o / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    sys.exit(main())
