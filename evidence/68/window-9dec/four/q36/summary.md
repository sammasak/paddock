| agent | call | action | prompt | cached | TTFT s | out | decode tok/s | call s | finish |
|---|---|---|---|---|---|---|---|---|---|
| a1 | 1 | read,read | 2786 | 0 | 12.1 | 95 | 22.78 | 16.2 | tool_calls |
| a1 | 2 | bash | 3094 | 2880 | 15.19 | 50 | 22.6 | 17.4 | tool_calls |
| a1 | 3 | edit | 3544 | 2784 | 42.25 | 425 | 22.81 | 60.8 | tool_calls |
| a1 | 4 | bash | 4011 | 2784 | 72.95 | 38 | 24.83 | 74.4 | tool_calls |
| a1 | 5 | text | 4133 | 4048 | 16.41 | 126 | 22.58 | 21.9 | stop |
| a2 | 1 | bash,bash | 2873 | 2528 | 11.16 | 106 | 23.46 | 15.6 | tool_calls |
| a2 | 2 | read,read,read | 3220 | 2976 | 16.41 | 115 | 22.23 | 21.5 | tool_calls |
| a2 | 3 | edit | 3863 | 2864 | 74.28 | 387 | 21.84 | 92.0 | tool_calls |
| a2 | 4 | edit | 4292 | 4240 | 33.97 | 223 | 22.76 | 43.7 | tool_calls |
| a2 | 5 | edit | 4557 | 4512 | 12.09 | 382 | 20.83 | 30.4 | tool_calls |
| a2 | 6 | bash | 4982 | 4928 | 22.27 | 60 | 21.27 | 25.0 | tool_calls |
| a2 | 7 | read,read | 5078 | 5040 | 4.3 | 94 | 20.75 | 8.8 | tool_calls |
| a2 | 8 | text | 5655 | 5168 | 10.59 | 186 | 21.8 | 19.1 | stop |
| a3 | 1 | read,read | 2827 | 2608 | 10.2 | 91 | 22.5 | 14.2 | tool_calls |
| a3 | 2 | edit | 3337 | 2816 | 18.4 | 516 | 20.87 | 43.1 | tool_calls |
| a3 | 3 | edit | 3895 | 2816 | 70.15 | 398 | 21.7 | 88.4 | tool_calls |
| a3 | 4 | bash | 4335 | 4288 | 20.7 | 57 | 21.56 | 23.3 | tool_calls |
| a3 | 5 | edit | 4627 | 4384 | 28.64 | 373 | 19.8 | 47.4 | tool_calls |
| a3 | 6 | bash | 5042 | 4992 | 5.48 | 49 | 22.9 | 7.6 | tool_calls |
| a3 | 7 | text | 5169 | 5088 | 6.71 | 138 | 22.46 | 12.8 | stop |
| a4 | 1 | read | 2802 | 2608 | 13.18 | 38 | 25.73 | 14.6 | tool_calls |
| a4 | 2 | text | 3097 | 2800 | 59.66 | 407 | 22.91 | 77.4 | stop |

requests 22, output 4354 tok in 264.0 s: total 16.49 tok/s; TTFT median 16.41 s max 74.28 s; decode tok/s per request median 22.48 min 19.80 max 25.73; length cuts 0; non-200 0
delta paddock_generation_tokens_total{gen_ai_operation_name="chat",gen_ai_provider_name="paddock",gen_ai_request_model="Qwen3.6-35B-A3B-UD-Q4_K_XL",origin="live"} 4354
delta paddock_prefix_cache_hits_total 77152
delta paddock_prefix_cache_queries_total 87219
delta paddock_prefix_state_steals_total 72
delta paddock_prefix_state_writes_total 326
delta paddock_prompt_tokens_total{gen_ai_operation_name="chat",gen_ai_provider_name="paddock",gen_ai_request_model="Qwen3.6-35B-A3B-UD-Q4_K_XL",origin="live"} 87219
