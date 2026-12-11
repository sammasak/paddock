# check_fixtures.py: proves the coding fixtures' hidden tests by running reference solutions against them.
import json, pathlib, re

def is_palindrome(s):
    t = [c.lower() for c in s if c.isalnum()]; return t == t[::-1]
def fizzbuzz(n):
    return ["FizzBuzz" if i % 15 == 0 else "Fizz" if i % 3 == 0 else "Buzz" if i % 5 == 0 else str(i) for i in range(1, n + 1)]
def merge_intervals(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out
def roman_to_int(s):
    v = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}; t = 0
    for i, c in enumerate(s): t += -v[c] if i + 1 < len(s) and v[s[i + 1]] > v[c] else v[c]
    return t
def word_freq(text):
    d = {}
    for w in re.findall(r"[a-z]+", text.lower()): d[w] = d.get(w, 0) + 1
    return d
def flatten(xs):
    out = []
    for x in xs: out.extend(flatten(x) if isinstance(x, list) else [x])
    return out
def rle(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]: j += 1
        out.append(f"{j - i}{s[i]}"); i = j
    return "".join(out)
def two_sum(nums, target):
    for j in range(len(nums)):
        for i in range(j):
            if nums[i] + nums[j] == target: return [i, j]
    return []
def primes_up_to(n):
    return [p for p in range(2, n + 1) if all(p % d for d in range(2, int(p ** 0.5) + 1))]
def balanced(s):
    st, m = [], {")": "(", "]": "[", "}": "{"}
    for c in s:
        if c in "([{": st.append(c)
        elif c in m:
            if not st or st.pop() != m[c]: return False
    return not st
def chunk(xs, n): return [xs[i:i + n] for i in range(0, len(xs), n)]
def caesar(s, k):
    o = []
    for c in s:
        if "a" <= c <= "z": o.append(chr((ord(c) - 97 + k) % 26 + 97))
        elif "A" <= c <= "Z": o.append(chr((ord(c) - 65 + k) % 26 + 65))
        else: o.append(c)
    return "".join(o)
def median(xs):
    s = sorted(xs); n = len(s); return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
def anagram_groups(words):
    g = {}
    for w in words: g.setdefault("".join(sorted(w)), []).append(w)
    return list(g.values())
def to_snake(name):
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name); s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s); return s.lower()
def count_islands(grid):
    seen, c = set(), 0
    for r in range(len(grid)):
        for q in range(len(grid[r])):
            if grid[r][q] == 1 and (r, q) not in seen:
                c += 1; st = [(r, q)]
                while st:
                    a, b = st.pop()
                    if (a, b) in seen or not (0 <= a < len(grid) and 0 <= b < len(grid[a])) or grid[a][b] != 1: continue
                    seen.add((a, b)); st += [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)]
    return c
def version_cmp(a, b):
    x, y = [int(p) for p in a.split(".")], [int(p) for p in b.split(".")]
    n = max(len(x), len(y)); x += [0] * (n - len(x)); y += [0] * (n - len(y))
    return (x > y) - (x < y)
def lcs_len(a, b):
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)): d[i + 1][j + 1] = d[i][j] + 1 if a[i] == b[j] else max(d[i][j + 1], d[i + 1][j])
    return d[-1][-1]
def dedupe(xs):
    out = []
    for x in xs:
        if x not in out: out.append(x)
    return out
def eval_rpn(tokens):
    st = []
    for t in tokens:
        if t in "+-*/" and len(t) == 1:
            b, a = st.pop(), st.pop()
            st.append(a + b if t == "+" else a - b if t == "-" else a * b if t == "*" else int(a / b))
        else: st.append(int(t))
    return st[0]

fx = json.loads(pathlib.Path(__file__).with_name("fixtures.json").read_text())
bad = 0
for c in fx["code"]:
    f = globals()[re.match(r"def (\w+)", c["signature"]).group(1)]
    for args, want in c["tests"]:
        got = f(*json.loads(json.dumps(args)))
        if got != want: bad += 1; print("FIXTURE WRONG", c["id"], args, got, want)
print("code fixtures:", len(fx["code"]), "tests:", sum(len(c["tests"]) for c in fx["code"]), "wrong:", bad)
