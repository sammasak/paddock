# textcheck.py <port>: the speed.py request shape (128 tokens out, ignore_eos, thinking off, streamed) on a
# 128-token prompt; prints the streamed content, its sha256[:16] and the usage.
import hashlib, json, sys, urllib.request
URL = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
text = "Run 128-1. Write a numbered list of the first 40 prime numbers, one per line."
body = {"model": "default", "messages": [{"role": "user", "content": text}], "max_tokens": 128, "temperature": 0,
        "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
out = []; usage = None; kinds = set()
with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        d = json.loads(line[6:]); usage = d.get("usage") or usage
        for c in d.get("choices", []):
            dl = c.get("delta") or {}; kinds |= {k for k, v in dl.items() if v}
            if dl.get("content"): out.append(dl["content"])
t = "".join(out)
print(json.dumps({"sha": hashlib.sha256(t.encode()).hexdigest()[:16], "delta_keys": sorted(kinds), "usage": usage, "text": t[:400]}))
