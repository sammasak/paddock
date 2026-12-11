# make_fixtures.py: writes fixtures.json beside it (tool calls, coding tasks with hidden tests, instruction-following
# prompts with checkers). Deterministic: run it again and the file is byte-identical.
import json, pathlib

T_WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}
T_EMAIL = {"type": "function", "function": {"name": "send_email", "description": "Send an email",
           "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"},
                          "body": {"type": "string"}, "urgent": {"type": "boolean"}}, "required": ["to", "subject", "body"]}}}
T_CALC = {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies",
          "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string", "description": "ISO code"},
                         "to": {"type": "string", "description": "ISO code"}}, "required": ["amount", "from", "to"]}}}
T_FILES = {"type": "function", "function": {"name": "list_files", "description": "List files in a directory",
           "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "recursive": {"type": "boolean"},
                          "max_results": {"type": "integer"}}, "required": ["path"]}}}
T_TIMER = {"type": "function", "function": {"name": "set_timer", "description": "Start a countdown timer",
           "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}, "label": {"type": "string"}},
                          "required": ["minutes"]}}}
T_SEARCH = {"type": "function", "function": {"name": "search_issues", "description": "Search the issue tracker",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "state": {"type": "string", "enum": ["open", "closed", "all"]},
                           "labels": {"type": "array", "items": {"type": "string"}}}, "required": ["query"]}}}
THREE = [T_WEATHER, T_CALC, T_TIMER]

# expect: tool None = no call; args = the arguments that must match (others may be present unless strict)
tools = [
    {"id": "t01", "tools": [T_WEATHER], "prompt": "What's the weather in Oslo right now?", "expect": {"tool": "get_weather", "args": {"city": "Oslo"}}},
    {"id": "t02", "tools": [T_WEATHER], "prompt": "Give me the current temperature in Austin in fahrenheit.", "expect": {"tool": "get_weather", "args": {"city": "Austin", "unit": "fahrenheit"}}},
    {"id": "t03", "tools": [T_EMAIL], "prompt": "Email bob@example.com with subject 'Lunch' and body 'Noon at the cafe?'. It is not urgent.",
     "expect": {"tool": "send_email", "args": {"to": "bob@example.com", "subject": "Lunch", "body": "Noon at the cafe?", "urgent": False}}},
    {"id": "t04", "tools": [T_EMAIL], "prompt": "Send an URGENT email to ops@example.org, subject 'Disk full', body 'Server db1 is at 100 percent.'",
     "expect": {"tool": "send_email", "args": {"to": "ops@example.org", "subject": "Disk full", "body": "Server db1 is at 100 percent.", "urgent": True}}},
    {"id": "t05", "tools": [T_CALC], "prompt": "How much is 250 euros in US dollars?", "expect": {"tool": "convert_currency", "args": {"amount": 250, "from": "EUR", "to": "USD"}}},
    {"id": "t06", "tools": [T_CALC], "prompt": "Convert 1999.5 Japanese yen to British pounds.", "expect": {"tool": "convert_currency", "args": {"amount": 1999.5, "from": "JPY", "to": "GBP"}}},
    {"id": "t07", "tools": [T_FILES], "prompt": "List everything under /var/log, including subdirectories, at most 50 results.",
     "expect": {"tool": "list_files", "args": {"path": "/var/log", "recursive": True, "max_results": 50}}},
    {"id": "t08", "tools": [T_FILES], "prompt": "Show me the files directly in /etc (not recursive).", "expect": {"tool": "list_files", "args": {"path": "/etc", "recursive": False}}},
    {"id": "t09", "tools": [T_TIMER], "prompt": "Set a 25 minute timer called focus.", "expect": {"tool": "set_timer", "args": {"minutes": 25, "label": "focus"}}},
    {"id": "t10", "tools": [T_SEARCH], "prompt": "Find closed issues about 'memory leak' labelled bug and performance.",
     "expect": {"tool": "search_issues", "args": {"query": "memory leak", "state": "closed", "labels": ["bug", "performance"]}}},
    {"id": "t11", "tools": THREE, "prompt": "Is it raining in Lisbon?", "expect": {"tool": "get_weather", "args": {"city": "Lisbon"}}},
    {"id": "t12", "tools": THREE, "prompt": "Remind me in 10 minutes to check the oven.", "expect": {"tool": "set_timer", "args": {"minutes": 10}}},
    {"id": "t13", "tools": THREE, "prompt": "What are 40 Swiss francs in Swedish kronor?", "expect": {"tool": "convert_currency", "args": {"amount": 40, "from": "CHF", "to": "SEK"}}},
    {"id": "t14", "tools": [T_EMAIL, T_FILES, T_SEARCH], "prompt": "Are there any open issues mentioning 'login timeout'?",
     "expect": {"tool": "search_issues", "args": {"query": "login timeout", "state": "open"}}},
    {"id": "t15", "tools": [T_EMAIL, T_FILES, T_SEARCH], "prompt": "What files are in /home/ana/projects?", "expect": {"tool": "list_files", "args": {"path": "/home/ana/projects"}}},
    {"id": "t16", "tools": THREE, "prompt": "What is the capital of France? Answer directly.", "expect": {"tool": None}},
    {"id": "t17", "tools": [T_WEATHER], "prompt": "Write a two-line poem about autumn.", "expect": {"tool": None}},
    {"id": "t18", "tools": [T_CALC], "prompt": "What is 17 multiplied by 3? Just compute it yourself.", "expect": {"tool": None}},
    {"id": "t19", "tools": [T_EMAIL, T_FILES, T_SEARCH], "prompt": "Thanks, that was helpful!", "expect": {"tool": None}},
    {"id": "t20", "tools": [T_TIMER], "prompt": "Set a timer for one and a half hours, labelled 'bread'.", "expect": {"tool": "set_timer", "args": {"minutes": 90, "label": "bread"}}},
]

# coding: signature, description, hidden tests as (args list, expected)
code = [
    ("c01", "def is_palindrome(s: str) -> bool", "True if s reads the same forwards and backwards, ignoring case and non-alphanumeric characters.",
     [[["A man, a plan, a canal: Panama"], True], [["race a car"], False], [[""], True], [["ab_BA"], True]]),
    ("c02", "def fizzbuzz(n: int) -> list[str]", "Return the FizzBuzz strings for 1..n: 'Fizz' for multiples of 3, 'Buzz' for 5, 'FizzBuzz' for both, else the number as a string.",
     [[[5], ["1", "2", "Fizz", "4", "Buzz"]], [[15], ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz", "Buzz", "11", "Fizz", "13", "14", "FizzBuzz"]], [[0], []]]),
    ("c03", "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]", "Merge overlapping closed intervals and return them sorted by start. Touching intervals ([1,2],[2,3]) merge.",
     [[[[[1, 3], [2, 6], [8, 10], [15, 18]]], [[1, 6], [8, 10], [15, 18]]], [[[[1, 4], [4, 5]]], [[1, 5]]], [[[]], []], [[[[5, 7], [1, 2]]], [[1, 2], [5, 7]]]]),
    ("c04", "def roman_to_int(s: str) -> int", "Convert a Roman numeral (I..MMMCMXCIX, subtractive notation) to an integer.",
     [[["III"], 3], [["LVIII"], 58], [["MCMXCIV"], 1994], [["CDXLIV"], 444]]),
    ("c05", "def word_freq(text: str) -> dict[str, int]", "Count words case-insensitively; words are maximal runs of letters a-z (after lowercasing). Return a dict.",
     [[["The cat and the hat."], {"the": 2, "cat": 1, "and": 1, "hat": 1}], [[""], {}], [["Hi, hi; HI!"], {"hi": 3}]]),
    ("c06", "def flatten(xs: list) -> list", "Flatten arbitrarily nested lists into one list, keeping order.",
     [[[[1, [2, [3, [4]], 5]]], [1, 2, 3, 4, 5]], [[[]], []], [[[[[]], [1]]], [1]]]),
    ("c07", "def rle(s: str) -> str", "Run-length encode: consecutive runs become count followed by the character, e.g. 'aaab' -> '3a1b'.",
     [[["aaab"], "3a1b"], [[""], ""], [["abc"], "1a1b1c"], [["zzzzzzzzzzzz"], "12z"]]),
    ("c08", "def two_sum(nums: list[int], target: int) -> list[int]", "Return the indices [i, j] with i < j of the first pair (smallest j, then smallest i) whose values sum to target, or [] if none.",
     [[[[2, 7, 11, 15], 9], [0, 1]], [[[3, 2, 4], 6], [1, 2]], [[[1, 2], 7], []], [[[3, 3], 6], [0, 1]]]),
    ("c09", "def primes_up_to(n: int) -> list[int]", "All primes <= n in increasing order.",
     [[[10], [2, 3, 5, 7]], [[1], []], [[2], [2]], [[30], [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]]]),
    ("c10", "def balanced(s: str) -> bool", "True if every bracket in s among ()[]{} is properly matched and nested; other characters are ignored.",
     [[["([]{})"], True], [["(]"], False], [["a(b)c"], True], [["(("], False], [[""], True]]),
    ("c11", "def chunk(xs: list, n: int) -> list[list]", "Split xs into consecutive chunks of length n; the last may be shorter. n >= 1.",
     [[[[1, 2, 3, 4, 5], 2], [[1, 2], [3, 4], [5]]], [[[], 3], []], [[[1, 2], 5], [[1, 2]]]]),
    ("c12", "def caesar(s: str, k: int) -> str", "Shift letters a-z and A-Z by k positions (wrapping, k may be negative or large); keep case; leave other characters unchanged.",
     [[["abc", 1], "bcd"], [["xyz", 3], "abc"], [["Hello, World!", 13], "Uryyb, Jbeyq!"], [["abc", -27], "zab"]]),
    ("c13", "def median(xs: list[float]) -> float", "Median of a non-empty list (mean of the two middle values when the length is even).",
     [[[[3, 1, 2]], 2], [[[4, 1, 3, 2]], 2.5], [[[7]], 7]]),
    ("c14", "def anagram_groups(words: list[str]) -> list[list[str]]", "Group anagrams. Each group keeps the input order of its words; groups are ordered by the position of their first word.",
     [[[["eat", "tea", "tan", "ate", "nat", "bat"]], [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]], [[[]], []]]),
    ("c15", "def to_snake(name: str) -> str", "Convert camelCase or PascalCase to snake_case; runs of capitals stay together as one word (e.g. 'parseHTTPResponse' -> 'parse_http_response').",
     [[["camelCase"], "camel_case"], [["PascalCase"], "pascal_case"], [["parseHTTPResponse"], "parse_http_response"], [["already"], "already"]]),
    ("c16", "def count_islands(grid: list[list[int]]) -> int", "Count 4-connected groups of 1s in a 0/1 grid.",
     [[[[[1, 1, 0], [0, 1, 0], [1, 0, 1]]], 3], [[[]], 0], [[[[0, 0], [0, 0]]], 0], [[[[1]]], 1]]),
    ("c17", "def version_cmp(a: str, b: str) -> int", "Compare dotted version strings numerically ('1.10' > '1.9'; missing parts are 0): return -1, 0 or 1.",
     [[["1.2", "1.10"], -1], [["1.0.0", "1"], 0], [["2.1", "2.0.9"], 1]]),
    ("c18", "def lcs_len(a: str, b: str) -> int", "Length of the longest common subsequence of a and b.",
     [[["abcde", "ace"], 3], [["abc", "def"], 0], [["", "x"], 0], [["AGGTAB", "GXTXAYB"], 4]]),
    ("c19", "def dedupe(xs: list) -> list", "Remove duplicates, keeping the first occurrence of each value in order.",
     [[[[3, 1, 3, 2, 1]], [3, 1, 2]], [[[]], []], [[["a", "a"]], ["a"]]]),
    ("c20", "def eval_rpn(tokens: list[str]) -> int", "Evaluate a Reverse Polish Notation expression with + - * / on integers; division truncates toward zero.",
     [[[["2", "1", "+", "3", "*"]], 9], [[["4", "13", "5", "/", "+"]], 6], [[["7", "-3", "/"]], -2]]),
]
code = [{"id": i, "signature": s, "description": d, "tests": t} for i, s, d, t in code]

# instruction following: prompt + checks (all must hold)
ifs = [
    {"id": "i01", "prompt": "List exactly three benefits of unit tests as a markdown bullet list, one line each, nothing else.", "checks": [["bullets_exact", 3], ["no_other_lines"]]},
    {"id": "i02", "prompt": "Describe a cat in one sentence, entirely in lowercase letters.", "checks": [["all_lowercase"], ["max_sentences", 1]]},
    {"id": "i03", "prompt": "Reply with a JSON object with keys \"name\" (a string) and \"age\" (an integer) for a fictional person. Output only the JSON.", "checks": [["json_keys", ["name", "age"]], ["json_types", {"name": "str", "age": "int"}]]},
    {"id": "i04", "prompt": "Write a sentence about the sea that does not contain the letter 'e'.", "checks": [["not_contains_char", "e"], ["min_words", 5]]},
    {"id": "i05", "prompt": "Name four planets, separated by commas, in alphabetical order, on one line, nothing else.", "checks": [["one_line"], ["comma_items_sorted", 4]]},
    {"id": "i06", "prompt": "Write exactly two paragraphs about rain, separated by one blank line. Each paragraph must be one sentence.", "checks": [["paragraphs_exact", 2]]},
    {"id": "i07", "prompt": "Answer with the single word YES or NO in capitals: is water wet?", "checks": [["one_of", ["YES", "NO"]]]},
    {"id": "i08", "prompt": "Give a title for an essay on climate, wrapped in double angle brackets like <<title>>, and nothing else.", "checks": [["regex_full", "<<[^<>\\n]+>>"]]},
    {"id": "i09", "prompt": "Write between 20 and 30 words about mountains. End your answer with the word 'done'.", "checks": [["word_range", 20, 30], ["ends_with_word", "done"]]},
    {"id": "i10", "prompt": "Write the numbers one to five as words, each on its own line, in uppercase, nothing else.", "checks": [["lines_exact", ["ONE", "TWO", "THREE", "FOUR", "FIVE"]]]},
]

pathlib.Path(__file__).with_name("fixtures.json").write_text(json.dumps({"tools": tools, "code": code, "if": ifs}, indent=1) + "\n")
print(len(tools), len(code), len(ifs))
