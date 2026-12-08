# lane5.py <id>...: nixos-config #807 lane tasks on asus without the pool. Per task: a fresh local clone at the
# base (no remote, so nothing can be pushed), real Pi straight at the live paddock.service through a logging
# proxy, the lane's own prompt (scripts/local-lane.py PROMPT and OUTSIDE), then `local-lane.py gate` (reviewer
# none); one retry from the base with the gate's output, as `run` does. One JSON line per attempt to
# results.jsonl. The service is never stopped or restarted.
import importlib.util, json, os, pathlib, shutil, subprocess, sys, time, urllib.request

W = pathlib.Path.home() / "paddock-runs/w"
LANE = W / "lane"; REPO = W / "nixpin"; NC = LANE / "nc"
BASE = "e7470562ace62ec887fb0a5dd56504674b2d2a38"
SERVICE = os.environ.get("LANE_SERVICE", "192.168.10.113:11540"); PORT = 11571
MODEL = os.environ.get("LANE_MODEL", "Qwen3.6-35B-A3B-UD-Q4_K_XL")
spec = importlib.util.spec_from_file_location("ll", NC / "scripts/local-lane.py")
ll = importlib.util.module_from_spec(spec); spec.loader.exec_module(ll)

NIXLINT = "nix shell --inputs-from . nixpkgs#nixfmt -c nixfmt --check {f}"
TASKS = {
    "n01": "modules/programs/cli/direnv/default.nix", "n02": "modules/programs/cli/fish.nix",
    "n03": "modules/programs/cli/tui/default.nix", "n04": "modules/programs/cli/comma/default.nix",
    "n05": "modules/programs/terminal/ghostty/default.nix",
}
TEXT = ("In {f}, the module's argument pattern `{{ ... }}:` binds nothing. Replace it with `_:` (statix W10). "
        "Change nothing else; keep the file nixfmt-formatted (nixfmt puts `_: {{` on one line).")

def metrics():
    with urllib.request.urlopen(f"http://{SERVICE}/metrics", timeout=10) as r:
        out = {}
        for l in r.read().decode().splitlines():
            if l.startswith(("paddock_prompt_tokens_total", "paddock_generation_tokens_total", "paddock_prefix_cache_hits_total")):
                k, _, v = l.rpartition(" "); out[k.split("{")[0]] = float(v)
        return out

def sh(*a, **k): return subprocess.run(a, capture_output=True, text=True, **k)

def attempt(tid, n, prompt, outdir):
    f = TASKS[tid]; clone = LANE / "runs" / f"{tid}-{n}"
    shutil.rmtree(clone, ignore_errors=True)
    sh("git", "clone", "-q", str(REPO), str(clone)); sh("git", "-C", str(clone), "checkout", "-q", "-b", f"lane/{tid}", BASE)
    sh("git", "-C", str(clone), "remote", "remove", "origin")
    agent = outdir / f"agent-{n}"; shutil.rmtree(agent, ignore_errors=True); shutil.copytree(W / "pidry/agent", agent)
    m = json.load(open(agent / "models.json")); md = m["providers"]["paddock"]["models"][0]
    md.update(id=MODEL, contextWindow=int(os.environ.get("LANE_CTX", "32768")), maxTokens=4096); m["providers"]["paddock"]["baseUrl"] = f"http://127.0.0.1:{PORT}/v1"
    json.dump(m, open(agent / "models.json", "w"), indent=2)
    s = json.load(open(agent / "settings.json")); s["compaction"] = {"reserveTokens": 2048, "keepRecentTokens": 3000}
    json.dump(s, open(agent / "settings.json", "w"), indent=2)
    pathlib.Path("/tmp/lane-check.py").unlink(missing_ok=True)
    plog = outdir / f"proxy-{n}.log"; plog.write_text("")
    proxy = subprocess.Popen(["python3", "-I", str(W / "four/proxy4.py"), str(PORT), SERVICE, str(plog)])
    time.sleep(1); m0 = metrics(); t0 = time.time()
    env = dict(os.environ, PI_CODING_AGENT_DIR=str(agent), PI_OFFLINE="1")
    with open(outdir / f"pi-{n}.jsonl", "w") as o, open(outdir / f"pi-{n}.err", "w") as e:
        rc = subprocess.run(["timeout", "1800", "pi", "-p", "--mode", "json", "--no-session", "--no-mcp", "--no-extensions",
                             "--provider", "paddock", "--model", MODEL, "--thinking", "off"],
                            input=prompt, text=True, stdout=o, stderr=e, cwd=clone, env=env).returncode
    secs = round(time.time() - t0, 1); m1 = metrics(); proxy.terminate()
    calls = [json.loads(l) for l in open(plog)]
    gate = sh("python3", str(NC / "scripts/local-lane.py"), "gate", "--repo", str(clone), "--prepared", BASE, "--head", "HEAD",
              "--check-script", str(LANE / f"checks/{tid}.py"), "--scope", f, "--task", TEXT.format(f=f),
              "--lint", NIXLINT.format(f=f), "--reviewer", "none", cwd=clone)
    try: verdict = json.loads(gate.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError): verdict = {"result": "error", "failed": "gate", "why": gate.stderr[-500:]}
    u = [c.get("usage") or {} for c in calls]
    row = {"task": tid, "attempt": n, "pi_rc": rc, "seconds": secs, "model_calls": len(calls),
           "served_by": f"{SERVICE} direct" if calls and all(c.get("status") == 200 for c in calls) else "error",
           "prompt_tokens": sum(x.get("prompt_tokens", 0) for x in u),
           "cached_tokens": sum((x.get("prompt_tokens_details") or {}).get("cached_tokens", 0) for x in u),
           "completion_tokens": sum(x.get("completion_tokens", 0) for x in u),
           "service_prompt_delta": m1.get("paddock_prompt_tokens_total", 0) - m0.get("paddock_prompt_tokens_total", 0),
           "service_generation_delta": m1.get("paddock_generation_tokens_total", 0) - m0.get("paddock_generation_tokens_total", 0),
           "lengths": sum(c.get("finish") == "length" for c in calls),
           "own_check_on_head": sh("python3", "-I", str(LANE / f"checks/{tid}.py"), cwd=clone).returncode == 0,
           "diff": sh("git", "-C", str(clone), "diff", "--stat", BASE, "HEAD").stdout.strip().splitlines()[-1:] ,
           "uncommitted": sh("git", "-C", str(clone), "status", "--short").stdout.strip()[:300],
           "gate": verdict}
    with open(os.environ.get("LANE_RESULTS", str(LANE / "results.jsonl")), "a") as r: r.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    return verdict

for tid in sys.argv[1:]:
    f = TASKS[tid]; outdir = LANE / "runs" / tid; outdir.mkdir(parents=True, exist_ok=True)
    prompt = ll.PROMPT.format(task=TEXT.format(f=f), scope=f, lines=ll.MAX_LINES, check="python3 -I /tmp/lane-check.py",
                              guard=ll.OUTSIDE.format(source=(LANE / f"checks/{tid}.py").read_text()))
    v = attempt(tid, 1, prompt, outdir)
    if v.get("result") != "passed":
        attempt(tid, 2, prompt + f"\n\nA first attempt failed the gate at {v.get('failed')}: {v.get('why')}.\n{v.get('output', '')}", outdir)
