// Walkthrough scripts for the 18 diagrams.
// Each step: { say, boxes: [[x1, y1, x2, y2], ...] } in SVG viewBox units.
window.DIAGRAM_GUIDES = {
 "1": [
  {
   "say": "Text is split into tokens; an embedding lookup turns each token into a vector, and RoPE injects its position (see §6).",
   "boxes": [
    [
     4,
     28,
     338,
     92
    ]
   ]
  },
  {
   "say": "Each of the L identical blocks runs self-attention (Q·Kᵀ, softmax, times V), then an MLP with residuals and LayerNorm.",
   "boxes": [
    [
     345,
     12,
     560,
     160
    ]
   ]
  },
  {
   "say": "The final vector becomes logits, one score per vocabulary item. A sampler (greedy, top-p or temperature) picks the next token.",
   "boxes": [
    [
     556,
     98,
     758,
     224
    ]
   ]
  },
  {
   "say": "The sampled token is appended to the input and the whole pass runs again. This looping is the decode phase.",
   "boxes": [
    [
     60,
     228,
     700,
     260
    ]
   ]
  },
  {
   "say": "One pass over the L blocks reads the entire model from memory: 2 bytes per parameter at fp16, about 16 GB for the 8B running example.",
   "boxes": [
    [
     350,
     190,
     552,
     222
    ]
   ]
  }
 ],
 "2": [
  {
   "say": "Prefill handles all N prompt tokens in one parallel pass: Q·Kᵀ is a single big N×N matrix, so it is compute-bound. One 4k-token pass is about 64 TFLOPs, roughly 65 ms at peak.",
   "boxes": [
    [
     5,
     15,
     758,
     115
    ]
   ]
  },
  {
   "say": "Decode emits one token per pass along a serial dependency: 512 output tokens mean 512 steps, and no step can start before the last one ends.",
   "boxes": [
    [
     5,
     125,
     660,
     172
    ]
   ]
  },
  {
   "say": "Each decode step does tiny maths but re-reads about 16 GB of weights plus the whole KV cache: little compute, huge memory traffic.",
   "boxes": [
    [
     5,
     175,
     660,
     200
    ]
   ]
  },
  {
   "say": "So step time is bytes moved divided by bandwidth: 16 GB at 3.35 TB/s is about 4.8 ms, a single-stream ceiling near 210 tokens/s.",
   "boxes": [
    [
     5,
     205,
     660,
     280
    ]
   ]
  }
 ],
 "3": [
  {
   "say": "The KV cache keeps a Key and a Value per token, per layer, per KV head. For one 8B request at 4k context that is only 0.5 GiB.",
   "boxes": [
    [
     5,
     12,
     380,
     85
    ]
   ]
  },
  {
   "say": "Context and model size both scale it: 8B at 32k needs 4 GiB, 70B at 4k needs 1.25 GiB, and 70B at 8k needs 2.5 GiB.",
   "boxes": [
    [
     5,
     86,
     380,
     200
    ]
   ]
  },
  {
   "say": "For contrast the 8B weights take 16 GB, drawn clipped. One request's cache is small next to the model.",
   "boxes": [
    [
     5,
     235,
     756,
     292
    ]
   ]
  },
  {
   "say": "On an 80 GB GPU with 16 GB of weights, about 60 GiB is left for KV: roughly 120 concurrent 4k-token requests.",
   "boxes": [
    [
     470,
     82,
     756,
     160
    ]
   ]
  },
  {
   "say": "That only works if memory is packed: naive pre-allocation and fragmentation can waste 60-80% of the pool (§10). Many concurrent requests make KV the dominant consumer.",
   "boxes": [
    [
     470,
     168,
     756,
     222
    ]
   ]
  }
 ],
 "4": [
  {
   "say": "The roofline plots attainable speed against arithmetic intensity: a diagonal memory roof meets a flat compute roof at the ridge, 295 FLOP per byte on an H100.",
   "boxes": [
    [
     12,
     28,
     60,
     46
    ],
    [
     58,
     30,
     86,
     300
    ],
    [
     80,
     292,
     705,
     318
    ],
    [
     150,
     132,
     420,
     155
    ],
    [
     150,
     190,
     340,
     214
    ],
    [
     600,
     32,
     625,
     50
    ],
    [
     560,
     46,
     690,
     62
    ],
    [
     505,
     150,
     545,
     200
    ],
    [
     535,
     60,
     660,
     90
    ]
   ]
  },
  {
   "say": "At batch 1, decode sits far left on the memory roof with AI near 1: 16 GFLOPs for a 16 GB read is about 1% of peak compute.",
   "boxes": [
    [
     80,
     225,
     340,
     262
    ]
   ]
  },
  {
   "say": "Continuous batching reuses each weight byte across many tokens, moving right toward batch 32, where the weights are reused 32 times (§9).",
   "boxes": [
    [
     345,
     110,
     470,
     172
    ],
    [
     165,
     265,
     300,
     292
    ]
   ]
  },
  {
   "say": "Quantization instead raises the roof for a fixed intensity by moving fewer bytes per weight (§7).",
   "boxes": [
    [
     348,
     180,
     470,
     212
    ]
   ]
  },
  {
   "say": "Prefill with 4k tokens sits at AI near 2000 on the flat compute roof: the whole prompt runs in parallel, so compute is the limit.",
   "boxes": [
    [
     550,
     12,
     700,
     50
    ]
   ]
  }
 ],
 "5": [
  {
   "say": "Standard attention materialises S = Q·Kᵀ and P = softmax(S) in HBM. For 8k tokens each is an N×N matrix of 128 MB.",
   "boxes": [
    [
     15,
     20,
     230,
     58
    ],
    [
     28,
     70,
     160,
     126
    ],
    [
     28,
     134,
     160,
     180
    ],
    [
     28,
     190,
     160,
     236
    ]
   ]
  },
  {
   "say": "O = P·V needs S and P read back, so every intermediate round-trips between slow HBM and small SRAM. Compute is cheap; the round-trips are the cost.",
   "boxes": [
    [
     28,
     246,
     160,
     288
    ],
    [
     188,
     134,
     368,
     238
    ],
    [
     168,
     146,
     190,
     282
    ]
   ]
  },
  {
   "say": "FlashAttention keeps tiles of Q, K, V in SRAM and never materialises the N×N matrix. Only a small S_block, a running online softmax (m, l) and an O accumulator live on chip.",
   "boxes": [
    [
     398,
     20,
     560,
     58
    ],
    [
     415,
     68,
     552,
     250
    ],
    [
     556,
     144,
     576,
     176
    ]
   ]
  },
  {
   "say": "Each tile streams in from HBM and is reused while it sits in SRAM, so only the block inputs and outputs are moved.",
   "boxes": [
    [
     440,
     258,
     530,
     290
    ],
    [
     570,
     140,
     595,
     205
    ]
   ]
  },
  {
   "say": "HBM now holds just Q, K, V and O, O(N·d) bytes each, read once per tile with O written once: same exact result, reported 2 to 4 times faster.",
   "boxes": [
    [
     592,
     110,
     745,
     255
    ]
   ]
  }
 ],
 "6": [
  {
   "say": "RoPE groups head dimensions into pairs and rotates each pair by angle m·θᵢ, where m is the token position. At position 0 the vector is the unrotated baseline.",
   "boxes": [
    [
     20,
     22,
     270,
     42
    ],
    [
     60,
     132,
     300,
     175
    ]
   ]
  },
  {
   "say": "Each later position rotates the same vector further, so absolute position becomes an angle, while rotation leaves the vector's length unchanged.",
   "boxes": [
    [
     60,
     55,
     290,
     135
    ]
   ]
  },
  {
   "say": "Because the angle grows with position, the dot product between a rotated query and key depends only on their difference m − n.",
   "boxes": [
    [
     30,
     230,
     320,
     256
    ]
   ]
  },
  {
   "say": "Across pairs the frequency θᵢ = 10000^(−2i/d) falls geometrically: pair 0 spins fast and captures local order, the last pair turns slowly and carries long-range order.",
   "boxes": [
    [
     370,
     20,
     700,
     44
    ],
    [
     370,
     48,
     700,
     182
    ]
   ]
  },
  {
   "say": "In serving, queries and keys are rotated once when the token arrives: the KV cache stores already-positioned vectors, so positions stay consistent as the sequence grows.",
   "boxes": [
    [
     385,
     196,
     740,
     252
    ]
   ]
  }
 ],
 "7": [
  {
   "say": "Start with fp16: an 8B model needs 2 bytes per parameter, so the weights read on every decode step total 16 GB.",
   "boxes": [
    [
     15,
     20,
     320,
     78
    ]
   ]
  },
  {
   "say": "Rounding to int8 halves the traffic to 8 GB, and int4 cuts it to 4 GB: fewer bytes per weight means fewer bytes read per token.",
   "boxes": [
    [
     15,
     80,
     320,
     146
    ]
   ]
  },
  {
   "say": "Decode time follows bytes read: about 4.8, 2.4 and 1.2 ms per step at H100 bandwidth. Smaller weights also leave room for more KV cache and batch.",
   "boxes": [
    [
     15,
     160,
     320,
     292
    ]
   ]
  },
  {
   "say": "SmoothQuant targets activation outliers: a per-channel scale moves them into the weights, making both weights and activations quantizable to INT8.",
   "boxes": [
    [
     335,
     20,
     750,
     118
    ]
   ]
  },
  {
   "say": "GPTQ quantizes one column at a time, then uses second-order (Hessian) information to update the remaining weights so later errors are compensated.",
   "boxes": [
    [
     330,
     120,
     750,
     192
    ]
   ]
  },
  {
   "say": "AWQ protects the ~1% salient weights with per-channel scaling, staying weight-only at 4 bits. The three methods are complementary: AWQ and GPTQ keep activations in fp16; SmoothQuant also handles INT8 activations.",
   "boxes": [
    [
     330,
     194,
     750,
     292
    ]
   ]
  }
 ],
 "8": [
  {
   "say": "A cheap draft model proposes γ = 4 tokens, x₁ through x₄, one at a time.",
   "boxes": [
    [
     5,
     15,
     305,
     80
    ]
   ]
  },
  {
   "say": "The target model runs ONE forward pass over all 4 candidates, comparing the target distribution p and draft distribution q to accept or reject each token.",
   "boxes": [
    [
     305,
     20,
     690,
     92
    ]
   ]
  },
  {
   "say": "Here x₁ to x₃ are accepted and x₄ is corrected by resampling from max(0, p - q), yielding 4 tokens for the price of one target pass. Acceptance sampling keeps the output distribution exactly right.",
   "boxes": [
    [
     5,
     92,
     750,
     146
    ]
   ]
  },
  {
   "say": "Drafts can branch into a tree of candidate continuations; one attention mask verifies them together, called tree attention.",
   "boxes": [
    [
     15,
     158,
     425,
     292
    ]
   ]
  },
  {
   "say": "Draft sources range from a separate small model (Leviathan / Chen) to extra decoding heads (Medusa) and feature-level heads with a dynamic tree (EAGLE / EAGLE-2). Trees verify several continuations in one pass.",
   "boxes": [
    [
     425,
     178,
     740,
     286
    ]
   ]
  }
 ],
 "9": [
  {
   "say": "Request-level batching queues new requests until the whole group starts together, then runs the group to completion.",
   "boxes": [
    [
     5,
     10,
     650,
     52
    ],
    [
     5,
     50,
     310,
     165
    ],
    [
     110,
     165,
     650,
     195
    ]
   ]
  },
  {
   "say": "Useful work runs until each request finishes: req 1 ends at step 7, req 2 at step 9 and req 4 at step 10, while the longest, req 3, runs to step 11.",
   "boxes": [
    [
     306,
     50,
     452,
     80
    ],
    [
     306,
     80,
     548,
     108
    ],
    [
     306,
     108,
     644,
     136
    ],
    [
     306,
     136,
     596,
     164
    ]
   ]
  },
  {
   "say": "After a request finishes its slot is padded, not reused. The warm blocks are wasted compute, because the batch must wait for req 3 to finish.",
   "boxes": [
    [
     450,
     50,
     645,
     80
    ],
    [
     546,
     80,
     645,
     108
    ],
    [
     594,
     136,
     645,
     164
    ],
    [
     110,
     198,
     750,
     218
    ]
   ]
  },
  {
   "say": "Continuous batching schedules every single step: finished sequences leave, waiting ones join, and lengths no longer have to match.",
   "boxes": [
    [
     5,
     220,
     650,
     255
    ]
   ]
  },
  {
   "say": "Req 1 finishes at step 3, req 2 at step 5, req 3 at step 7 and req 4 at step 9; each one leaves as soon as it is done and its slot returns to the batch.",
   "boxes": [
    [
     5,
     252,
     760,
     370
    ]
   ]
  },
  {
   "say": "No padding is left, and the batch shrinks and grows each step to fit whoever is live. Orca reported up to ~37× throughput over request-level baselines on GPT-3-175B (28).",
   "boxes": [
    [
     5,
     371,
     760,
     392
    ]
   ]
  }
 ],
 "10": [
  {
   "say": "Contiguous allocation reserves a fixed maximum length for every request, here 16 blocks, before its real length is known.",
   "boxes": [
    [
     15,
     20,
     332,
     56
    ],
    [
     15,
     56,
     201,
     205
    ]
   ]
  },
  {
   "say": "Requests use only the blue prefix of their reservation, so the warm reserved tails sit unused and the pool fragments.",
   "boxes": [
    [
     200,
     56,
     332,
     205
    ]
   ]
  },
  {
   "say": "In this picture only about 39% of the reserved space holds actual tokens. The vLLM paper measured pool utilisation of roughly 20-38% in naive systems (37, §4.1).",
   "boxes": [
    [
     20,
     220,
     332,
     304
    ]
   ]
  },
  {
   "say": "PagedAttention cuts the KV cache into fixed 16-token blocks and allocates them on demand; each sequence keeps a block table mapping logical blocks to physical ones.",
   "boxes": [
    [
     360,
     20,
     750,
     140
    ]
   ]
  },
  {
   "say": "Seq A maps its blocks to 7, 2, 9 plus a new one; seq B maps to 7 and 4. Block 7 is shared by A and B with refcount 2 and copy-on-write.",
   "boxes": [
    [
     360,
     150,
     750,
     240
    ]
   ]
  },
  {
   "say": "Free blocks stay unallocated, waste is at most one partly-filled block per sequence, and vLLM reports near-zero fragmentation and 2-4× throughput at equal latency versus contiguous allocators (37).",
   "boxes": [
    [
     365,
     242,
     745,
     308
    ]
   ]
  }
 ],
 "11": [
  {
   "say": "Without chunking, a single 4,000-token prefill takes one entire iteration, so every decode in flight waits, TPOT spikes and SLOs are violated.",
   "boxes": [
    [
     5,
     10,
     760,
     88
    ]
   ]
  },
  {
   "say": "Chunked prefill splits long prompts into chunks and packs them with decode tokens under a fixed token budget; here the budget is 6 tokens per iteration.",
   "boxes": [
    [
     5,
     104,
     500,
     165
    ]
   ]
  },
  {
   "say": "Every later iteration repeats the same shape and amount of work, streaming the rest of the prompt over a few ticks while decodes keep running.",
   "boxes": [
    [
     5,
     166,
     330,
     260
    ]
   ]
  },
  {
   "say": "Iteration time stays flat, so there is no decode stall and TPOT becomes predictable. Chunk is part of one prompt; d is one decode token.",
   "boxes": [
    [
     335,
     185,
     745,
     262
    ]
   ]
  },
  {
   "say": "Prefill chunks piggyback on the decode batch instead of monopolizing it. Sarathi-Serve packs chunks and decodes into this budget; DeepSpeed-FastGen's Dynamic SplitFuse does the same with a different scheduling rule.",
   "boxes": [
    [
     55,
     260,
     740,
     295
    ]
   ]
  }
 ],
 "12": [
  {
   "say": "The KV cache is stored as a radix tree over token sequences. The BOS token and an 800-token system prompt sit at the root, their KV computed once and shared by every request.",
   "boxes": [
    [
     5,
     100,
     280,
     176
    ]
   ]
  },
  {
   "say": "Requests with the same system prompt hit the same green root: each only prefills its own new blue suffix, for example Summarise or Translate.",
   "boxes": [
    [
     275,
     20,
     462,
     200
    ]
   ]
  },
  {
   "say": "Multi-turn conversations extend a branch: turn 2, now shorter, attaches to turn 1's cached green node and reuses it, so only the new turn is prefilled.",
   "boxes": [
    [
     460,
     5,
     650,
     75
    ]
   ]
  },
  {
   "say": "When the pool is full, unused leaves are evicted least-recently-used, here the Translate leaf; reference counts keep in-flight requests safe.",
   "boxes": [
    [
     460,
     115,
     650,
     170
    ]
   ]
  },
  {
   "say": "The three usage patterns: request 1 reuses 800 tokens and prefills its 40-token suffix, request 2 hits the same green node, and a later turn finds the previous turn cached.",
   "boxes": [
    [
     5,
     185,
     450,
     235
    ]
   ]
  },
  {
   "say": "Reported: SGLang pairs RadixAttention with cache-aware scheduling and compressed finite-state machines for up to ~6× throughput on typical LM programs (40).",
   "boxes": [
    [
     5,
     240,
     755,
     295
    ]
   ]
  }
 ],
 "13": [
  {
   "say": "Left: by default each GPU runs both phases. Prefill (P) is compute-bound, decode (D) is memory-bound, and here all three GPUs do both at once.",
   "boxes": [
    [
     16,
     18,
     310,
     132
    ]
   ]
  },
  {
   "say": "That coupling is the problem: a prefill burst delays the decodes beside it (TPOT spikes), one layout cannot optimise both phases, and goodput is left on the table.",
   "boxes": [
    [
     16,
     148,
     310,
     278
    ]
   ]
  },
  {
   "say": "Disaggregation gives each phase its own pool. The prefill pool is sized for compute, using parallelism and replication, instead of sharing chips with decodes.",
   "boxes": [
    [
     330,
     18,
     484,
     160
    ]
   ]
  },
  {
   "say": "The KV cache then crosses the network: 128 KiB per token, so 512 MiB for 4k tokens over RDMA. It must be fast and overlapped with compute, landing in a decode pool sized for memory and large batches.",
   "boxes": [
    [
     484,
     58,
     745,
     248
    ]
   ]
  },
  {
   "say": "A scheduler routes each request to the cheapest prefill plus decode pair under its SLO. DistServe reported up to ~7x more requests meeting SLO; Mooncake pools KV across HBM, DRAM and SSD.",
   "boxes": [
    [
     330,
     155,
     745,
     300
    ]
   ]
  }
 ],
 "14": [
  {
   "say": "Instance A is overloaded: a long 64k-context request, a queue of 8 waiting, and a KV pool nearly full, so preemption risk and p99 both rise.",
   "boxes": [
    [
     16,
     20,
     310,
     145
    ]
   ]
  },
  {
   "say": "Fixed placement leaves that queue stuck: the GPU is busy, but badly, and tail latency grows for every arriving request.",
   "boxes": [
    [
     16,
     148,
     310,
     205
    ]
   ]
  },
  {
   "say": "Instance B meanwhile is idle: an empty queue and roughly 60 GiB of free KV capacity, unused.",
   "boxes": [
    [
     450,
     20,
     745,
     145
    ]
   ]
  },
  {
   "say": "The scheduler sees the imbalance. Should a live request move from B to A? No: the move runs A to B, which is where the free capacity is.",
   "boxes": [
    [
     450,
     148,
     745,
     205
    ]
   ]
  },
  {
   "say": "Llumnix migrates the request and its KV blocks page by page while it is still running. Reported gains include higher throughput at equal latency and large reductions in p99.",
   "boxes": [
    [
     310,
     88,
     450,
     250
    ]
   ]
  }
 ],
 "15": [
  {
   "say": "One batch arrives from three LoRA adapters, in mixed order: A, B, A, C, B, A, C. Serving it together needs the right adapter applied to each token.",
   "boxes": [
    [
     4,
     10,
     380,
     60
    ]
   ]
  },
  {
   "say": "SGMV first gathers the tokens by adapter, forming segments of unequal length: three A tokens, two B, two C.",
   "boxes": [
    [
     385,
     28,
     560,
     60
    ]
   ]
  },
  {
   "say": "Then one kernel launches over all segments. Per adapter r it computes y = x.W0 + (x.Ar).Br, with the base weight W0 shared and only the tiny Ar, Br differing per segment.",
   "boxes": [
    [
     140,
     82,
     485,
     186
    ]
   ]
  },
  {
   "say": "The results are scattered back to the original batch order, so every token gets its own adapter's update without splitting the batch.",
   "boxes": [
    [
     140,
     184,
     485,
     240
    ]
   ]
  },
  {
   "say": "That means one kernel per batch, not per adapter, with base weights shared in memory and adapters cheap to swap. Reported up to ~12x throughput over per-adapter serving; now standard in vLLM, SGLang and TGI.",
   "boxes": [
    [
     505,
     82,
     745,
     250
    ]
   ]
  }
 ],
 "16": [
  {
   "say": "Data parallel: three GPU replicas, each holding the full model and serving different requests. The simplest option when the model already fits on one GPU.",
   "boxes": [
    [
     12,
     14,
     186,
     142
    ]
   ]
  },
  {
   "say": "Tensor parallel: every layer's weights are split across the GPUs (W/4 each) and combined with an all-reduce. Since decode is memory-bandwidth bound, splitting weights divides the bytes each chip reads.",
   "boxes": [
    [
     196,
     14,
     376,
     142
    ]
   ]
  },
  {
   "say": "Pipeline parallel: layers are split by stage, L1 then L17 then L33, passing activations point to point. It pays bubbles but little bandwidth, so it suits very large models across nodes.",
   "boxes": [
    [
     384,
     14,
     564,
     142
    ]
   ]
  },
  {
   "say": "Multiplexing (AlpaServe): several models share the same GPUs, packing M1, M2, M3 and M4 onto shared hardware so SLOs are met with fewer GPUs.",
   "boxes": [
    [
     574,
     14,
     752,
     142
    ]
   ]
  },
  {
   "say": "The governing rule: decode is memory-bandwidth bound, so sharding weights across GPUs helps; prefill is compute-bound, so sharding activations or long-context KV spreads the work.",
   "boxes": [
    [
     12,
     160,
     755,
     216
    ]
   ]
  },
  {
   "say": "Tensor parallelism pays an all-reduce every layer, fine within a node on NVLink, while pipeline parallelism pays bubbles instead. When a model fits on one GPU, replicas are simplest.",
   "boxes": [
    [
     12,
     216,
     755,
     278
    ]
   ]
  }
 ],
 "17": [
  {
   "say": "FlexGen starts from the memory hierarchy: fast GPU VRAM, larger CPU DRAM holding weights and KV, and SSD for cold tensors that must be streamed in.",
   "boxes": [
    [
     12,
     20,
     255,
     163
    ]
   ]
  },
  {
   "say": "Its linear-programming scheduler picks, per step, which tiles live where and what to prefetch. It trades latency for throughput, letting a large model run on one GPU [35].",
   "boxes": [
    [
     12,
     166,
     255,
     285
    ]
   ]
  },
  {
   "say": "PowerInfer exploits activation sparsity: hot neurons, always active, live on the GPU, while cold, rarely active neurons live on the CPU.",
   "boxes": [
    [
     262,
     20,
     505,
     141
    ]
   ]
  },
  {
   "say": "A predictor reads layer L-1's output and guesses which cold neurons layer L needs, so about only the active slice is fetched. Reported ~11x over llama.cpp on a consumer GPU plus CPU [41].",
   "boxes": [
    [
     262,
     138,
     505,
     285
    ]
   ]
  },
  {
   "say": "LLM in a flash keeps the full model in flash storage, too slow to read whole per token. Windowed loading retains a window of recently needed rows, and selective loading predicts the next layer's active rows.",
   "boxes": [
    [
     510,
     20,
     755,
     238
    ]
   ]
  },
  {
   "say": "Only the rows that fire are fetched from flash [39]. All three approaches turn the memory hierarchy into the scheduler.",
   "boxes": [
    [
     510,
     238,
     755,
     285
    ]
   ]
  }
 ],
 "18": [
  {
   "say": "Layer 1: chat completions, batch and agent workloads arrive, each carrying constraints on TTFT, TPOT and goodput.",
   "boxes": [
    [
     12,
     8,
     755,
     88
    ]
   ]
  },
  {
   "say": "Layer 2 is the cluster scheduler, deciding where each request runs: SLO-aware routing (DistServe), KV pool and prefix hits (Mooncake), live migration (Llumnix), and separate prefill and decode pools.",
   "boxes": [
    [
     12,
     90,
     755,
     203
    ]
   ]
  },
  {
   "say": "Layer 3 is the per-instance engine (vLLM, SGLang, TensorRT-LLM): the layer that decides what runs on each step.",
   "boxes": [
    [
     12,
     204,
     755,
     255
    ]
   ]
  },
  {
   "say": "The engine composes continuous batching (Orca, §9), chunked prefill (Sarathi, FastGen, §11), paged KV with prefix cache (vLLM, SGLang, §10/§12), multi-LoRA (Punica, §15) and speculation (EAGLE-2, §8).",
   "boxes": [
    [
     12,
     258,
     755,
     340
    ]
   ]
  },
  {
   "say": "Layer 4: each step compiles to kernels and numerics, FlashAttention-3 and FlashInfer (§5), quantized matmuls from AWQ, GPTQ and SmoothQuant (§7), and RoPE (§6), which is what makes mixed batches fast.",
   "boxes": [
    [
     12,
     342,
     755,
     440
    ]
   ]
  },
  {
   "say": "Layer 5: everything is a bytes-moved problem. The hardware hierarchy is the ultimate constraint: GPU HBM ~3.35 TB/s and 80 GB, SM SRAM ~19 TB/s and 228 KB, RDMA between pools, CPU DRAM or SSD offload (§17).",
   "boxes": [
    [
     12,
     442,
     755,
     522
    ]
   ]
  }
 ]
};
