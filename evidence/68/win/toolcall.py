# toolcall.py <port>: one tool-call round trip, streamed off: the model must call get_weather with a city,
# then answer from the tool result. Prints JSON: each step's status, finish_reason, the call and the answer.
import json, sys, urllib.request
URL = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
def post(msgs):
    body = {"model": "default", "messages": msgs, "tools": TOOLS, "max_tokens": 256, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
        return r.status, json.load(r)
msgs = [{"role": "user", "content": "What is the weather in Stockholm right now? Use the tool."}]
s1, r1 = post(msgs); c = r1["choices"][0]; calls = c["message"].get("tool_calls") or []
out = {"step1": {"status": s1, "finish": c["finish_reason"], "calls": calls}}
ok = bool(calls) and calls[0]["function"]["name"] == "get_weather" and "stockholm" in json.loads(calls[0]["function"]["arguments"]).get("city", "").lower()
if ok:
    msgs += [c["message"], {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"city": "Stockholm", "temp_c": -3, "sky": "snow"})}]
    s2, r2 = post(msgs); c2 = r2["choices"][0]
    ans = c2["message"].get("content") or ""
    out["step2"] = {"status": s2, "finish": c2["finish_reason"], "answer": ans[:300]}
    ok = s2 == 200 and ("-3" in ans or "snow" in ans.lower())
out["pass"] = ok
print(json.dumps(out))
