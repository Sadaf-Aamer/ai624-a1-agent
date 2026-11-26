# Per-turn latency breakdown

## baseB_bf16_full_t111

### Per model call

| Task | Turn | Step | Context (tokens) | New tokens | Prefill (s) | Decode tokens | Decode (s) | Other (s) | Call wall (s) | Tool (s) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 111 | 0 | 0 | 3,042 | 3,042 | 2,098.5 | 183 | 193.9 | 0.1 | 2,292.5 | 0.000 | add_to_watchlist(stock='ZETA') |
| 111 | 0 | 1 | 3,248 | 3,248 | 2,241.5 | 256 | 276.2 | 0.0 | 2,517.7 | 0.000 | text answer |
| 111 | 1 | 0 | 3,205 | 3,205 | 2,212.0 | 362 | 391.3 | 0.0 | 2,603.3 | 0.000 | text answer |
| 111 | 2 | 0 | 3,312 | 3,312 | 2,286.1 | 1,085 | 1,211.5 | 0.0 | 3,497.7 | 0.000 | get_user_id(user='Jane'), send_message(receiver_id='JANE_123 |
| 111 | 2 | 1 | 4,441 | 4,441 | 3,074.0 | 444 | 520.7 | 0.0 | 3,594.8 | 0.000 | text answer |
| 111 | 3 | 0 | 3,578 | 3,578 | 2,471.0 | 336 | 371.9 | 0.0 | 2,842.9 | 0.000 | view_messages_sent() |
| 111 | 3 | 1 | 4,057 | 4,057 | 2,805.5 | 597 | 687.6 | 0.0 | 3,493.2 | 0.000 | text answer |

### Per turn

| Task | Turn | Model calls | Prefill (s) | Decode (s) | Tool (s) | Turn total (s) | Turn total (min) | Mean per-call latency after a tool output (s) |
|---|---|---|---|---|---|---|---|---|
| 111 | 0 | 2 | 4,340.0 | 470.1 | 0.000 | 4,810.2 | 80.2 | 2,517.7 |
| 111 | 1 | 1 | 2,212.0 | 391.3 | 0.000 | 2,603.3 | 43.4 | – |
| 111 | 2 | 2 | 5,360.2 | 1,732.3 | 0.000 | 7,092.5 | 118.2 | 3,594.8 |
| 111 | 3 | 2 | 5,276.6 | 1,059.5 | 0.000 | 6,336.1 | 105.6 | 3,493.2 |

### Per session

| Task | Model calls | Prefill (s) | Decode (s) | Tool (s) | Model + tool time (h) | Prefill share |
|---|---|---|---|---|---|---|
| 111 | 7 | 17,188.8 | 3,653.1 | 0.000 | 5.79 | 82.5% |

## baseB_bf16_t101

### Per model call

| Task | Turn | Step | Context (tokens) | New tokens | Prefill (s) | Decode tokens | Decode (s) | Other (s) | Call wall (s) | Tool (s) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 101 | 0 | 0 | 3,058 | 3,058 | 2,109.8 | 244 | 258.5 | 0.0 | 2,368.4 | 0.000 | get_stock_info(symbol='XTC') |
| 101 | 0 | 1 | 11,256 | 11,256 | 7,920.7 | 2,048 | 3,421.9 | 0.0 | 11,342.7 | 0.000 | text answer (hit max_tokens) |

### Per turn

| Task | Turn | Model calls | Prefill (s) | Decode (s) | Tool (s) | Turn total (s) | Turn total (min) | Mean per-call latency after a tool output (s) |
|---|---|---|---|---|---|---|---|---|
| 101 | 0 | 2 | 10,030.5 | 3,680.5 | 0.000 | 13,711.0 | 228.5 | 11,342.7 |

### Per session

| Task | Model calls | Prefill (s) | Decode (s) | Tool (s) | Model + tool time (h) | Prefill share |
|---|---|---|---|---|---|---|
| 101 | 2 | 10,030.5 | 3,680.5 | 0.000 | 3.81 | 73.2% |

## baseB_bf16_t149

### Per model call

| Task | Turn | Step | Context (tokens) | New tokens | Prefill (s) | Decode tokens | Decode (s) | Other (s) | Call wall (s) | Tool (s) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 149 | 0 | 0 | 3,061 | 3,061 | 2,111.5 | 348 | 370.0 | 0.0 | 2,481.5 | 0.000 | get_symbol_by_name(name='Zeta Corp'), remove_stock_from_watc |
| 149 | 0 | 1 | 3,447 | 3,447 | 2,380.8 | 394 | 431.0 | 0.0 | 2,811.8 | 0.000 | text answer |
| 149 | 1 | 0 | 3,229 | 3,229 | 2,229.3 | 98 | 103.7 | 0.0 | 2,333.1 | 0.000 | get_watchlist() |

### Per turn

| Task | Turn | Model calls | Prefill (s) | Decode (s) | Tool (s) | Turn total (s) | Turn total (min) | Mean per-call latency after a tool output (s) |
|---|---|---|---|---|---|---|---|---|
| 149 | 0 | 2 | 4,492.3 | 800.9 | 0.000 | 5,293.3 | 88.2 | 2,811.8 |
| 149 | 1 | 1 | 2,229.3 | 103.7 | 0.000 | 2,333.1 | 38.9 | – |

### Per session

| Task | Model calls | Prefill (s) | Decode (s) | Tool (s) | Model + tool time (h) | Prefill share |
|---|---|---|---|---|---|---|
| 149 | 3 | 6,721.7 | 904.7 | 0.000 | 2.12 | 88.1% |

## baseB_f16_r2

### Per model call

| Task | Turn | Step | Context (tokens) | New tokens | Prefill (s) | Decode tokens | Decode (s) | Other (s) | Call wall (s) | Tool (s) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 111 | 0 | 0 | 3,042 | 3,042 | 380.5 | 174 | 85.2 | 0.1 | 465.7 | 0.000 | add_to_watchlist(stock='ZETA') |
| 111 | 0 | 1 | 3,239 | 3,239 | 406.2 | 213 | 107.7 | 0.0 | 514.0 | 0.000 | text answer |
| 111 | 1 | 0 | 3,210 | 3,210 | 402.7 | 256 | 129.3 | 0.0 | 532.0 | 0.000 | get_order_history() |
| 111 | 1 | 1 | 3,492 | 3,492 | 439.4 | 231 | 120.9 | 0.0 | 560.3 | 0.000 | text answer |
| 111 | 2 | 0 | 3,400 | 3,400 | 427.5 | 1,121 | 616.3 | 0.0 | 1,043.8 | 0.000 | send_message(receiver_id='JANE', message='What are the new s |
| 111 | 2 | 1 | 4,547 | 4,547 | 580.9 | 331 | 199.1 | 0.0 | 779.9 | 0.000 | text answer |
| 111 | 3 | 0 | 3,562 | 3,562 | 448.5 | 123 | 64.3 | 0.0 | 512.8 | 0.000 | view_messages_sent() |
| 111 | 3 | 1 | 3,828 | 3,828 | 483.6 | 379 | 209.6 | 0.0 | 693.2 | 0.000 | text answer |
| 149 | 0 | 0 | 3,061 | 3,061 | 382.7 | 271 | 135.8 | 0.0 | 518.5 | 0.000 | get_symbol_by_name(name='Zeta Corp'), remove_stock_from_watc |
| 149 | 0 | 1 | 3,373 | 3,373 | 423.5 | 353 | 183.6 | 0.0 | 607.2 | 0.000 | text answer |
| 149 | 1 | 0 | 3,255 | 3,255 | 408.0 | 103 | 53.3 | 0.0 | 461.2 | 0.000 | get_watchlist() |
| 149 | 1 | 1 | 5,341 | 5,341 | 689.2 | 2,048 | 1,465.7 | 0.0 | 2,154.9 | 0.000 | text answer (hit max_tokens) |
| 149 | 2 | 0 | 5,330 | 5,330 | 687.8 | 260 | 171.0 | 0.0 | 858.8 | 0.000 | send_message(receiver_id='USR003', message="I've decided to  |
| 149 | 2 | 1 | 5,639 | 5,639 | 731.6 | 165 | 110.4 | 0.0 | 842.0 | 0.000 | text answer |
| 149 | 3 | 0 | 5,481 | 5,481 | 708.4 | 134 | 89.0 | 0.0 | 797.4 | 0.000 | view_messages_sent() |
| 149 | 3 | 1 | 5,669 | 5,669 | 742.7 | 203 | 138.2 | 0.0 | 880.9 | 0.000 | text answer |
| 149 | 4 | 0 | 5,702 | 5,702 | 739.7 | 416 | 286.5 | 0.0 | 1,026.2 | 0.000 | delete_message(receiver_id='USR003') |
| 149 | 4 | 1 | 6,163 | 6,163 | 808.1 | 163 | 116.2 | 0.0 | 924.4 | 0.000 | text answer |

### Per turn

| Task | Turn | Model calls | Prefill (s) | Decode (s) | Tool (s) | Turn total (s) | Turn total (min) | Mean per-call latency after a tool output (s) |
|---|---|---|---|---|---|---|---|---|
| 111 | 0 | 2 | 786.7 | 192.9 | 0.000 | 979.7 | 16.3 | 514.0 |
| 111 | 1 | 2 | 842.1 | 250.2 | 0.000 | 1,092.3 | 18.2 | 560.3 |
| 111 | 2 | 2 | 1,008.4 | 815.4 | 0.000 | 1,823.8 | 30.4 | 779.9 |
| 111 | 3 | 2 | 932.1 | 273.9 | 0.000 | 1,206.1 | 20.1 | 693.2 |
| 149 | 0 | 2 | 806.3 | 319.4 | 0.000 | 1,125.7 | 18.8 | 607.2 |
| 149 | 1 | 2 | 1,097.1 | 1,519.0 | 0.000 | 2,616.1 | 43.6 | 2,154.9 |
| 149 | 2 | 2 | 1,419.4 | 281.4 | 0.000 | 1,700.9 | 28.3 | 842.0 |
| 149 | 3 | 2 | 1,451.1 | 227.2 | 0.000 | 1,678.3 | 28.0 | 880.9 |
| 149 | 4 | 2 | 1,547.8 | 402.7 | 0.000 | 1,950.6 | 32.5 | 924.4 |

### Per session

| Task | Model calls | Prefill (s) | Decode (s) | Tool (s) | Model + tool time (h) | Prefill share |
|---|---|---|---|---|---|---|
| 111 | 8 | 3,569.3 | 1,532.3 | 0.000 | 1.42 | 70.0% |
| 149 | 10 | 6,321.7 | 2,749.6 | 0.000 | 2.52 | 69.7% |

