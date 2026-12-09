| agent | call | action | prompt | cached | TTFT s | out | decode tok/s | call s | finish |
|---|---|---|---|---|---|---|---|---|---|
| a1 | 1 | read,read | 2687 | 0 | 12.86 | 75 | 15.41 | 17.7 | tool_calls |
| a1 | 2 | write | 2973 | 2752 | 13.59 | 260 | 14.35 | 31.6 | tool_calls |
| a1 | 3 | bash | 3264 | 0 | 91.73 | 47 | 16.53 | 94.5 | tool_calls |
| a1 | 4 | text | 3343 | 0 | 60.35 | 137 | 14.34 | 69.8 | stop |
| a2 | 1 | bash | 2774 | 2416 | 13.36 | 60 | 15.95 | 17.1 | tool_calls |
| a2 | 2 | edit,edit,edit | 3382 | 2432 | 45.12 | 564 | 14.52 | 83.9 | tool_calls |
| a2 | 3 | bash | 4007 | 0 | 56.19 | 37 | 17.25 | 58.3 | tool_calls |
| a2 | 4 | text | 4076 | 0 | 91.54 | 103 | 14.34 | 98.7 | stop |
| a3 | 1 | bash | 2728 | 2512 | 12.09 | 33 | 17.69 | 13.9 | tool_calls |
| a3 | 2 | write | 3179 | 2720 | 83.31 | 202 | 14.81 | 96.9 | tool_calls |
| a3 | 3 | edit | 3412 | 2720 | 45.68 | 263 | 14.71 | 63.5 | tool_calls |
| a3 | 4 | bash | 3712 | 2720 | 82.35 | 34 | 17.58 | 84.2 | tool_calls |
| a3 | 5 | text | 3820 | 3744 | 1.25 | 134 | 14.34 | 10.5 | stop |
| a4 | 1 | bash | 2703 | 0 | 39.28 | 33 | 17.7 | 41.1 | tool_calls |
| a4 | 2 | read | 2755 | 2688 | 81.45 | 25 | 18.17 | 82.8 | tool_calls |
| a4 | 3 | text | 3033 | 2688 | 70.04 | 345 | 14.34 | 94.0 | stop |

requests 16, output 2352 tok in 284.5 s: total 8.27 tok/s; TTFT median 50.94 s max 91.73 s; decode tok/s per request median 15.11 min 14.34 max 18.17; length cuts 0; non-200 0
delta paddock_generation_tokens_total{gen_ai_operation_name="chat",gen_ai_provider_name="paddock",gen_ai_request_model="Qwen3.6-35B-A3B-UD-Q4_K_XL",origin="live"} 2352
delta paddock_prefix_cache_hits_total 27392
delta paddock_prefix_cache_queries_total 51848
delta paddock_prompt_tokens_total{gen_ai_operation_name="chat",gen_ai_provider_name="paddock",gen_ai_request_model="Qwen3.6-35B-A3B-UD-Q4_K_XL",origin="live"} 51848
