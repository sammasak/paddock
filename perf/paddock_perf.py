"""Paddock performance and profiling, the devenv `perf:*` tasks. Standard library only.

bench    Streamed chat turns against a running runner's /v1, a fresh prompt each so prefill is cold, then one JSON
         record in perf/runs/: this checkout's git sha, the runner's version and commit, model, ctx, prompt tokens,
         TTFT, prefill tok/s, decode tok/s, peak VRAM, host RSS and MemAvailable. Server-side numbers are the delta
         of the runner's /metrics over the run (its gen_ai TTFT and time-per-output-token histograms), so a mean over
         the runs; client-side numbers come from the stream, a median over the runs. Every value names its source; a
         value that could not be read is null, and the server TTFT is null when any turn hit the prefix cache.
compare  Two records; exit 1 when a key metric moved past the threshold the wrong way, 2 when they do not compare
         (different model, ctx, settings or metric sources, a metric missing on one side, a record that cannot be read).
         A file may hold a list of records from one run set (the A/B records): each metric is then their median.
         --arms (PADDOCK_BENCH_ARMS=1) compares two models, an A/B's arms, on the same ctx and settings; without it
         a model change is 2.
cpu      perf record on the runner's PID while one bench turn runs, then a flamegraph SVG through inferno and the
         top self-time symbols. Another user's process goes through sudo -n.
gpu      nsys profile of a command (an in-process paddock-bench, a runner on a free GPU), then its kernel summary.
ncu      Nsight Compute on a command, the basic section set, per-kernel summary.

Records and profiles land in perf/runs; summaries go to stderr, so `devenv tasks run` shows them. The endpoint is
PADDOCK_ENDPOINT, else the runner's own PADDOCK_HOST and PADDOCK_PORT with the runner's defaults.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

SCHEMA = "paddock-perf/1"
say = partial(print, file=sys.stderr)
RUNS = Path("perf/runs")
METRICS = {
    "server_ttft_s": ("gen_ai_server_time_to_first_token_seconds", {"prompt": "fresh"}),
    "server_tpot_s": ("gen_ai_server_time_per_output_token_seconds", {}),
}
SAMPLE = re.compile(r"^(\w+)\{([^}]*)\} (\S+)$", re.MULTILINE)
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
HIGHER_IS_BETTER = {
    "decode_tok_s": True,
    "prefill_tok_s": True,
    "ttft_s": False,
    "peak_vram_mib": False,
    "host_rss_mib": False,
}


@dataclass(frozen=True)
class Server:
    version: str
    commit: str
    pid: int
    model: str
    ctx: int
    max_batch: int


@dataclass
class Turn:
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    ttft_s: float
    decode_s: float


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        body = json.load(r)
    if not isinstance(body, dict):
        raise TypeError(f"{url}: expected a JSON object")
    return body


def get_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode()


def server(endpoint: str) -> Server:
    info = get_json(f"{endpoint}/api/server")
    if info.get("role") != "runner":
        raise ValueError(f"{endpoint} is not a paddock runner")
    build = re.search(
        r'^paddock_build_info\{version="([^"]*)",commit="([^"]*)"\}', get_text(f"{endpoint}/metrics"), re.MULTILINE
    )
    return Server(
        version=str(info["version"]),
        commit=build.group(2) if build else "",
        pid=int(info["pid"]),
        model=str(info["model"]),
        ctx=int(info["max_ctx"]),
        max_batch=int(info["max_batch"]),
    )


def prompt(target_tokens: int) -> str:
    filler = " ".join(f"item {i} of the inventory list" for i in range(max(target_tokens // 7, 1)))
    return (
        f"Benchmark {uuid.uuid4()}. Here is a list:\n{filler}\n"
        "Now count upward from one, one number per line, and keep going until you are stopped."
    )


def turn(endpoint: str, model: str, prompt_tokens: int, decode_tokens: int) -> Turn:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt(prompt_tokens)}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": decode_tokens,
            "temperature": 0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    req = urllib.request.Request(f"{endpoint}/v1/chat/completions", body, {"content-type": "application/json"})
    first = last = None
    usage: dict = {}
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                if choice.get("delta", {}).get("content"):
                    now = time.perf_counter()
                    first = first if first is not None else now
                    last = now
    if first is None or last is None or "completion_tokens" not in usage:
        raise RuntimeError("the turn produced no content token or no usage")
    return Turn(
        prompt_tokens=int(usage["prompt_tokens"]),
        cached_tokens=int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)),
        completion_tokens=int(usage["completion_tokens"]),
        ttft_s=first - t0,
        decode_s=last - first,
    )


def metric_sample(text: str, name: str, kind: str, model: str) -> float | None:
    """The bench's own series: live chat turns on its model; other clients' models and operations are other series."""
    metric, labels = METRICS[name]
    want = {"gen_ai_operation_name": "chat", "gen_ai_request_model": model, "origin": "live", **labels}
    for found in SAMPLE.finditer(text):
        if found.group(1) == f"{metric}_{kind}" and dict(LABEL.findall(found.group(2))).items() >= want.items():
            return float(found.group(3))
    return None


def metrics_delta(before: str, after: str, model: str, turns: list[Turn]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for name in METRICS:
        # A cached turn lands in the resumed series, so a concurrent client's fresh turn could fill its place.
        if name == "server_ttft_s" and any(t.cached_tokens > 0 for t in turns):
            out[name] = None
            continue
        # A series the runner has not observed yet is absent from the first scrape: it starts at zero.
        b_sum, b_count = (metric_sample(before, name, k, model) or 0.0 for k in ("sum", "count"))
        a_sum, a_count = (metric_sample(after, name, k, model) for k in ("sum", "count"))
        if a_sum is None or a_count is None:
            out[name] = None
            continue
        count = a_count - b_count
        out[name] = (a_sum - b_sum) / count if count == len(turns) else None
    return out


class Sampler(threading.Thread):
    """Peak VRAM of the runner (nvidia-smi), its peak RSS and the minimum MemAvailable (/proc) during the run."""

    def __init__(self, pid: int) -> None:
        super().__init__(daemon=True)
        self.pid, self.stop = pid, threading.Event()
        self.vram: int | None = None
        self.rss: int | None = None
        self.available: int | None = None
        self.smi = shutil.which("nvidia-smi")

    def run(self) -> None:
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(0.5)
        self.sample()

    def sample(self) -> None:
        if self.smi:
            q = subprocess.run(
                [self.smi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
            )
            for row in q.stdout.splitlines():
                pid, used = (c.strip() for c in row.split(","))
                if pid == str(self.pid):
                    self.vram = max(self.vram or 0, int(used))
        try:
            rss = re.search(r"^VmRSS:\s+(\d+) kB", Path(f"/proc/{self.pid}/status").read_text(), re.MULTILINE)
            self.rss = max(self.rss or 0, int(rss.group(1)) // 1024) if rss else self.rss
        except OSError:
            pass
        avail = re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.MULTILINE)
        if avail:
            value = int(avail.group(1)) // 1024
            self.available = value if self.available is None else min(self.available, value)


def value(v: float | None, source: str, n: int | None = None) -> dict:
    out: dict = {"value": None if v is None else round(v, 4), "source": source if v is not None else "unavailable"}
    if n is not None:
        out["n"] = n
    return out


def public(endpoint: str) -> str:
    """The endpoint without userinfo, so a record never holds a credential."""
    u = urllib.parse.urlsplit(endpoint)
    host = u.hostname or ""
    return urllib.parse.urlunsplit((u.scheme, f"{host}:{u.port}" if u.port else host, u.path, u.query, u.fragment))


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def bench(a: argparse.Namespace) -> int:
    srv = server(a.endpoint)
    sampler = Sampler(srv.pid)
    before = get_text(f"{a.endpoint}/metrics")
    sampler.start()
    turns = [turn(a.endpoint, srv.model, a.prompt_tokens, a.decode_tokens) for _ in range(a.runs)]
    sampler.stop.set()
    sampler.join()
    after = get_text(f"{a.endpoint}/metrics")
    srv_delta = metrics_delta(before, after, srv.model, turns)
    med = statistics.median
    prompt_tokens = int(med(t.prompt_tokens for t in turns))
    ttft = med(t.ttft_s for t in turns)
    decode = med((t.completion_tokens - 1) / t.decode_s for t in turns if t.decode_s > 0 and t.completion_tokens > 1)
    server_ttft, server_tpot = srv_delta["server_ttft_s"], srv_delta["server_tpot_s"]
    cached_tokens = int(med(t.cached_tokens for t in turns))
    # The server histogram counts fresh prompts only; the client estimate is honest only when nothing was cached.
    prefill = (
        value(prompt_tokens / server_ttft, "server_reported", a.runs)
        if server_ttft
        else value(prompt_tokens / ttft if cached_tokens == 0 else None, "client_estimated", a.runs)
    )
    now = datetime.now(UTC)
    record = {
        "schema": SCHEMA,
        "at": now.isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "git_sha": git_sha(),
        "runner": {"version": srv.version, "commit": srv.commit, "pid": srv.pid},
        "model": srv.model,
        "ctx": srv.ctx,
        "max_batch": srv.max_batch,
        "endpoint": public(a.endpoint),
        "settings": {"runs": a.runs, "prompt_tokens_target": a.prompt_tokens, "decode_tokens": a.decode_tokens},
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": int(med(t.completion_tokens for t in turns)),
        "metrics": {
            "ttft_s": value(ttft, "client_measured", a.runs),
            "server_ttft_s": value(server_ttft, "server_reported", a.runs),
            "prefill_tok_s": prefill,
            "decode_tok_s": value(decode, "client_measured", a.runs),
            "server_decode_tok_s": value(1 / server_tpot if server_tpot else None, "server_reported", a.runs),
            "peak_vram_mib": value(sampler.vram, "nvidia_smi_sampled_0.5s"),
            "host_rss_mib": value(sampler.rss, "proc_vmrss_sampled_0.5s"),
            "mem_available_mib": value(sampler.available, "proc_meminfo_sampled_0.5s"),
        },
        "turns": [vars(t) for t in turns],
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{now.strftime('%Y%m%dT%H%M%SZ')}-{record['git_sha'][:7]}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    m = record["metrics"]
    say(
        f"{out}: prompt {prompt_tokens} tok, ttft {m['ttft_s']['value']} s, prefill {m['prefill_tok_s']['value']} tok/s "
        f"({m['prefill_tok_s']['source']}), decode {m['decode_tok_s']['value']} tok/s, vram {m['peak_vram_mib']['value']} MiB, "
        f"rss {m['host_rss_mib']['value']} MiB, avail {m['mem_available_mib']['value']} MiB"
    )
    return 0


RECORD_KEYS = ("schema", "model", "ctx", "max_batch", "settings")


def load_record(path: str) -> dict:
    """One record, or a list of records from one run set reduced to each metric's median (a metric whose
    records disagree on its source, or miss a value, is null)."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        return data
    if not isinstance(data, list) or not data or not all(isinstance(r, dict) for r in data):
        raise ValueError(f"{path}: neither a record nor a non-empty list of records")
    first = data[0]
    for key in RECORD_KEYS:
        if any(r.get(key) != first.get(key) for r in data):
            raise ValueError(f"{path}: its records differ in {key}")
    metrics = {}
    for key in first.get("metrics", {}):
        cells = [r["metrics"].get(key, {}) for r in data]
        sources = {c.get("source") for c in cells}
        values = [c.get("value") for c in cells]
        ok = len(sources) == 1 and None not in values
        metrics[key] = {"value": statistics.median(values) if ok else None, "source": sources.pop() if ok else None}
    return {**first, "metrics": metrics}


def compare(a: argparse.Namespace) -> int:
    try:
        base, new = (load_record(p) for p in (a.base, a.new))
    except (OSError, ValueError, KeyError, TypeError) as e:
        say(f"not comparable: {e}")
        return 2
    for key in RECORD_KEYS:
        if key == "model" and a.arms:
            continue
        if base.get(key) != new.get(key):
            hint = " (two arms of an A/B: pass --arms)" if key == "model" else ""
            say(f"not comparable: {key} {base.get(key)!r} vs {new.get(key)!r}{hint}")
            return 2
    if a.arms:
        say(f"arms: {base.get('model')} -> {new.get('model')}")
    regressions = 0
    say(f"{'metric':<16} {'base':>12} {'new':>12} {'change':>8}  ({base['git_sha'][:7]} -> {new['git_sha'][:7]})")
    for key, higher in HIGHER_IS_BETTER.items():
        b, n = base["metrics"].get(key, {}), new["metrics"].get(key, {})
        if b.get("value") is None or n.get("value") is None or b["source"] != n["source"] or b["value"] == 0:
            say(
                f"not comparable: {key} {b.get('value')!r} ({b.get('source')}) vs {n.get('value')!r} ({n.get('source')})"
            )
            return 2
        change = (n["value"] - b["value"]) / b["value"]
        worse = change < -a.threshold if higher else change > a.threshold
        regressions += worse
        say(f"{key:<16} {b['value']:>12.3f} {n['value']:>12.3f} {change:>+7.1%}{'  REGRESSION' if worse else ''}")
    return 1 if regressions else 0


def cpu(a: argparse.Namespace) -> int:
    srv = server(a.endpoint)
    pid = a.pid or srv.pid
    perf = [*(["sudo", "-n"] if os.stat(f"/proc/{pid}").st_uid != os.geteuid() else []), shutil.which("perf") or "perf"]
    RUNS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    data, svg = RUNS / f"{stamp}-cpu.perf.data", RUNS / f"{stamp}-cpu.svg"
    record = subprocess.Popen([*perf, "record", "-F", str(a.frequency), "-g", "-p", str(pid), "-o", str(data)])
    time.sleep(1)
    try:
        t = turn(a.endpoint, srv.model, a.prompt_tokens, a.decode_tokens)
    finally:
        record.send_signal(signal.SIGINT)
        record.wait()
    script = subprocess.run([*perf, "script", "-i", str(data)], capture_output=True, text=True, check=True)
    folded = subprocess.run(
        ["inferno-collapse-perf"], input=script.stdout, capture_output=True, text=True, check=True
    ).stdout
    svg.write_text(
        subprocess.run(["inferno-flamegraph"], input=folded, capture_output=True, text=True, check=True).stdout
    )
    self_time: dict[str, int] = {}
    for line in folded.splitlines():
        stack, count = line.rsplit(" ", 1)
        leaf = stack.rsplit(";", 1)[-1]
        self_time[leaf] = self_time.get(leaf, 0) + int(count)
    total = sum(self_time.values()) or 1
    say(
        f"{svg}: pid {pid}, one turn ({t.prompt_tokens} prompt, {t.completion_tokens} output tokens); self time by symbol:"
    )
    for leaf, count in sorted(self_time.items(), key=lambda kv: -kv[1])[:10]:
        say(f"{count / total:>6.1%}  {leaf}")
    return 0


def profiled(a: argparse.Namespace, tool: str, options: list[str], report: str, summary: list[str]) -> int:
    """Run the tool as the calling user. ncu's GPU performance counters need a driver loaded with
    NVreg_RestrictProfilingToAdminUsers=0 (asus sets it, nixos-config#1482); without it ncu fails with its own
    ERR_NVGPUCTRPERM."""
    command = shlex.split(a.command)
    if not command:
        say("no command: set PADDOCK_PROFILE_CMD or pass --command")
        return 2
    RUNS.mkdir(parents=True, exist_ok=True)
    base = RUNS / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{tool}"
    subprocess.run([tool, *options, "-o", str(base), "--", *command], check=True)
    if not Path(f"{base}{report}").exists():
        say(f"{tool} wrote no {report}: the command launched nothing it could profile")
        return 1
    say(f"{base}{report}")
    subprocess.run([s.format(base=base) for s in summary], check=True, stdout=sys.stderr)
    return 0


def gpu(a: argparse.Namespace) -> int:
    return profiled(
        a,
        "nsys",
        ["profile", "--trace=cuda,nvtx", "--cuda-memory-usage=true", "--force-overwrite=true"],
        ".nsys-rep",
        ["nsys", "stats", "--report", "cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum", "{base}.nsys-rep"],
    )


def ncu(a: argparse.Namespace) -> int:
    return profiled(
        a,
        "ncu",
        ["--set", "basic", "--force-overwrite"],
        ".ncu-rep",
        ["ncu", "--import", "{base}.ncu-rep", "--print-summary", "per-kernel"],
    )


def main(argv: list[str] | None = None) -> int:
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="task", required=True)

    def target(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--endpoint",
            default=env(
                "PADDOCK_ENDPOINT", f"http://{env('PADDOCK_HOST', '127.0.0.1')}:{env('PADDOCK_PORT', '11540')}"
            ),
        )
        sp.add_argument("--prompt-tokens", type=int, default=int(env("PADDOCK_BENCH_PROMPT_TOKENS", "512")))
        sp.add_argument("--decode-tokens", type=int, default=int(env("PADDOCK_BENCH_DECODE_TOKENS", "64")))

    b = sub.add_parser("bench")
    target(b)
    b.add_argument("--runs", type=int, default=int(env("PADDOCK_BENCH_RUNS", "3")))
    b.set_defaults(run=bench)
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("new")
    c.add_argument("--threshold", type=float, default=float(env("PADDOCK_BENCH_THRESHOLD", "0.10")))
    c.add_argument(
        "--arms",
        action="store_true",
        default=env("PADDOCK_BENCH_ARMS") == "1",
        help="compare two models (an A/B's arms) on the same settings; PADDOCK_BENCH_ARMS=1 for the devenv task",
    )
    c.set_defaults(run=compare)
    u = sub.add_parser("cpu")
    target(u)
    u.add_argument("--pid", type=int, default=int(env("PADDOCK_PID", "0")))
    u.add_argument("--frequency", type=int, default=199)
    u.set_defaults(run=cpu)
    for name, fn in (("gpu", gpu), ("ncu", ncu)):
        g = sub.add_parser(name)
        g.add_argument("--command", default=env("PADDOCK_PROFILE_CMD", ""))
        g.set_defaults(run=fn)
    a = p.parse_args(argv)
    try:
        return a.run(a)
    except subprocess.CalledProcessError as e:
        say(f"{Path(str(e.cmd[0])).name} exited {e.returncode}")
        return e.returncode or 1


if __name__ == "__main__":
    sys.exit(main())
