// Walkthrough scripts for the 24 step diagrams.
// Each figure maps to an array of steps: { title, say }.
// The SVG groups in index.html reference steps by number via data-step / data-only.
window.DIAGRAM_GUIDES = {
  "1": [
    { "title": "Security: poisoning", "say": "A near-constant ~250 poisoned documents in the pretraining corpus are enough to backdoor any model size, from 600M to 13B parameters [34]." },
    { "title": "Reinforcement learning: ScaleRL", "say": "ScaleRL asks how to spend a fixed RL compute budget (here split between rollout generation, which is inference, and gradient updates), giving scaling laws for RL compute on LLMs [30]." },
    { "title": "Recursion: TRM", "say": "TRM is a 7M-parameter network that improves its answer by applying the same block recursively to a latent state, reporting better generalization than larger models on some reasoning tasks [35]." },
    { "title": "Diffusion: LLaDA", "say": "LLaDA replaces the serial token loop with parallel denoising over the whole sequence, so the decode-bound argument of §7 no longer applies unchanged [36]." },
    { "title": "Four levers on the model", "say": "Data integrity, training compute, recursion and generation order each change an assumption Chapter 04 makes about the model itself." }
  ],
  "2": [
    { "title": "Labeled plus unlabeled data", "say": "SSME starts from the usual problem: labeled data is small and expensive, while unlabeled data is plentiful." },
    { "title": "Semi-supervised estimator", "say": "The estimator uses both, and reports over 5.1× lower estimation error than using labeled data alone [1]." },
    { "title": "Training data", "say": "The datasets survey catalogues the corpora (web, code, books, papers, multilingual, dialogue) that go into LLM pretraining [2]." },
    { "title": "Estimates on top of data", "say": "Every quality claim is an estimate, and the weights it evaluates rest on these datasets." }
  ],
  "3": [
    { "title": "Tokenise and embed", "say": "Text is split into tokens; an embedding lookup turns each into a vector, and RoPE injects its position (see §11)." },
    { "title": "L identical blocks", "say": "Each of the L identical blocks runs self-attention (Q·Kᵀ, softmax, ·V), then an MLP with residuals and LayerNorm." },
    { "title": "Logits and sampling", "say": "The final vector becomes one logit per vocabulary item; a sampler (greedy, top-p or temperature) picks the next token." },
    { "title": "The decode loop", "say": "The sampled token is appended to the input and the same pass runs again. This looping is the decode phase." },
    { "title": "What one pass costs", "say": "Every pass reads the whole model from memory: 2 bytes per parameter at fp16, about 16 GB for the 8B running example." }
  ],
  "4": [
    { "title": "Prefill: all at once", "say": "Prefill handles all N prompt tokens in one parallel pass. Q·Kᵀ is a single big N×N GEMM, so it is compute-bound: 4k tokens ≈ 64 TFLOPs, roughly 65 ms at peak." },
    { "title": "Decode: one at a time", "say": "Decode emits one token per pass along a serial chain: 512 output tokens mean 512 steps, and no step can start before the last one ends." },
    { "title": "What each decode step reads", "say": "Each step does tiny maths but re-reads about 16 GB of weights plus the whole KV cache: little compute, huge memory traffic." },
    { "title": "The bandwidth ceiling", "say": "So step time is bytes moved divided by bandwidth: 16 GB ÷ 3.35 TB/s ≈ 4.8 ms: a single-stream ceiling near 210 tokens/s." }
  ],
  "5": [
    { "title": "One request's cache", "say": "The KV cache keeps a Key and a Value per token, per layer, per KV head: 2·L·H_kv·d_head·2 B = 128 KiB per token. One 8B request at 4k context is only 0.5 GiB." },
    { "title": "Context and model size scale it", "say": "8B at 32k needs 4 GiB, 70B at 4k needs 1.25 GiB, and 70B at 8k needs 2.5 GiB. Context scales it linearly; model size multiplies it." },
    { "title": "Small next to the model", "say": "For contrast, the 8B weights take 16 GB: one request's cache is tiny next to the model itself." },
    { "title": "How many requests fit?", "say": "On an 80 GB GPU with 16 GB of weights, about 60 GiB is left for KV: roughly 120 concurrent 4k-token requests at 0.5 GiB each." },
    { "title": "Only if memory is packed", "say": "That only works if memory is packed: naive pre-allocation and fragmentation can waste 60–80% of the pool (§15). Many concurrent requests make KV the dominant consumer." }
  ],
  "6": [
    { "title": "Two roofs, one ridge", "say": "The roofline plots attainable speed against arithmetic intensity: the diagonal memory roof meets the flat compute roof at the ridge, 295 FLOP per byte on this H100." },
    { "title": "Batch-1 decode sits far left", "say": "At batch 1, decode sits on the memory roof with AI near 1: 16 GFLOPs for a 16 GB read is under 1% of peak compute." },
    { "title": "Batching moves right", "say": "Continuous batching reuses each weight byte across many tokens, moving the point right toward batch 32, 32× weight reuse (§14)." },
    { "title": "Quantization moves it right too", "say": "Quantization halves the bytes per weight, so the same maths lands at twice the arithmetic intensity: the batch-1 point slides right along the memory roof (§12)." },
    { "title": "Prefill sits on the compute roof", "say": "Prefill with 4k tokens sits at AI near 2000 on the flat compute roof: the whole prompt runs in parallel, so compute is the limit." }
  ],
  "7": [
    { "title": "Standard attention materialises N×N", "say": "Standard attention writes S = Q·Kᵀ and P = softmax(S) to HBM. At 8k tokens each N×N matrix is 128 MB." },
    { "title": "Round-trips are the cost", "say": "O = P·V needs S and P read back, so every intermediate round-trips between slow HBM and small SRAM. Compute is cheap; the traffic is the cost." },
    { "title": "FlashAttention tiles on chip", "say": "FlashAttention keeps tiles of Q, K, V in SRAM and never materialises N×N: only a small S block, a running online softmax (m, l) and an O accumulator live on chip." },
    { "title": "Only inputs and outputs move", "say": "Each tile streams in from HBM and is reused while it sits in SRAM, so only the block inputs and the output are moved." },
    { "title": "Same result, O(N) traffic", "say": "HBM holds just Q, K, V and O (O(N·d) bytes each) read once and O written once: same exact result, reported 2–4× faster." }
  ],
  "8": [
    { "title": "Pair 0 at position 0", "say": "RoPE groups head dimensions into pairs and rotates each pair by m·θᵢ, where m is the token position. At position 0 the vector is the unrotated baseline." },
    { "title": "Position becomes an angle", "say": "Each later position rotates the vector further, so absolute position becomes an angle, and rotation leaves the vector's length unchanged." },
    { "title": "Only the difference matters", "say": "Because the angle grows with position, the dot product of a rotated query and key depends only on their difference m − n." },
    { "title": "The frequency ladder", "say": "Across pairs, θᵢ = 10000^(−2i/d) falls geometrically: pair 0 spins fast and captures local order; the last pair turns slowly and carries long-range order." },
    { "title": "Rotate once in serving", "say": "In serving, q and k are rotated once when the token arrives: the KV cache stores already-positioned vectors, so positions stay consistent as the sequence grows." }
  ],
  "9": [
    { "title": "Start with fp16", "say": "At fp16 a weight costs 2 bytes, so the weights read on every decode step total 16 GB for an 8B model." },
    { "title": "int8 and int4 cut the traffic", "say": "Rounding to int8 halves the bytes read to 8 GB; int4 cuts them to 4 GB. Fewer bytes per weight means fewer bytes read per token." },
    { "title": "Fewer bytes, shorter steps", "say": "Decode time follows bytes read: about 4.8, 2.4 and 1.2 ms per step at H100 bandwidth, and smaller weights leave more room for KV cache and batch." },
    { "title": "SmoothQuant", "say": "SmoothQuant targets activation outliers: a per-channel scale moves them into the weights, making both weights and activations quantizable to INT8." },
    { "title": "GPTQ", "say": "GPTQ quantizes one column at a time, then uses second-order (Hessian) information to update the remaining weights so later errors are compensated." },
    { "title": "AWQ and the whole picture", "say": "AWQ protects the ~1% salient weights with per-channel scaling, staying weight-only at 4 bits. The methods are complementary: AWQ and GPTQ keep activations in fp16; SmoothQuant also handles INT8 activations." }
  ],
  "10": [
    { "title": "Draft proposes", "say": "A cheap draft model proposes γ = 4 tokens, x₁ through x₄, one at a time." },
    { "title": "Target verifies in one pass", "say": "The target model runs ONE forward pass over all 4 candidates, comparing target distribution p and draft distribution q to accept or reject each token." },
    { "title": "Accept, correct, keep exact", "say": "Here x₁ to x₃ are accepted and x₄ is corrected by resampling from max(0, p − q), yielding 4 tokens for the price of one target pass. Acceptance sampling keeps the output distribution exactly right." },
    { "title": "Tree attention", "say": "Drafts can branch into a tree of candidate continuations; one attention mask verifies them together: tree attention." },
    { "title": "Draft sources", "say": "Draft sources range from a separate small model (Leviathan / Chen) to extra decoding heads (Medusa) and feature-level heads with a dynamic tree (EAGLE / EAGLE-2)." }
  ],
  "11": [
    { "title": "Requests queue for a full group", "say": "Request-level batching queues new requests until the whole group starts together, then runs the group to completion." },
    { "title": "Each request has its own length", "say": "Useful work runs until each request finishes: req 1 ends at step 7, req 2 at step 9 and req 4 at step 10, while the longest, req 3, runs to step 11." },
    { "title": "Finished slots are padded", "say": "After a request finishes its slot is padded, not reused. Those warm blocks are wasted compute, because the batch must wait for req 3 to finish." },
    { "title": "Continuous batching schedules every step", "say": "Continuous batching schedules every single step: finished sequences leave, waiting ones join, and lengths no longer have to match." },
    { "title": "Leave as soon as you are done", "say": "Req 1 finishes at step 3, req 2 at step 5, req 3 at step 7 and req 4 at step 9; each one leaves as soon as it is done and its slot returns to the batch." },
    { "title": "No padding, big throughput", "say": "No padding is left and the batch grows and shrinks every step to fit whoever is live. Orca reported up to ~37× throughput over request-level baselines on GPT-3-175B [91]." }
  ],
  "12": [
    { "title": "Reserve the maximum up front", "say": "Contiguous allocation reserves a fixed maximum length for every request (here 16 blocks) before its real length is known." },
    { "title": "Most of it is unused", "say": "Requests use only the blue prefix of their reservation, so the warm reserved tails sit unused and the pool fragments." },
    { "title": "Utilisation collapses", "say": "In this picture only 19 of 48 reserved blocks hold actual tokens (39%). The vLLM paper measured roughly 20–38% pool utilisation in naive systems (vLLM [100], §4.1)." },
    { "title": "Page the KV cache", "say": "PagedAttention cuts the KV cache into fixed 16-token blocks and allocates them on demand; each sequence keeps a block table mapping logical blocks to physical ones." },
    { "title": "Block tables and sharing", "say": "Seq A maps its blocks to 7, 2, 9 and 11; seq B maps to 7 and 4. Block 7 is shared by A and B with refcount 2 and copy-on-write." },
    { "title": "Near-zero waste", "say": "Free blocks stay unallocated, waste is at most one partly-filled block per sequence, and vLLM reports near-zero fragmentation and 2–4× throughput at equal latency versus contiguous allocators [100]." }
  ],
  "13": [
    { "title": "The stall", "say": "Without chunking, a single 4,000-token prefill takes one entire iteration, so every decode in flight waits, TPOT spikes and SLOs are violated." },
    { "title": "A fixed budget every iteration", "say": "Chunked prefill splits long prompts into chunks and packs them with decode tokens under a fixed token budget: here 6 tokens per iteration." },
    { "title": "Same shape, streamed", "say": "Every later iteration repeats the same shape and amount of work, streaming the rest of the prompt over a few ticks while decodes keep running." },
    { "title": "Flat iteration time", "say": "Iteration time stays flat, so there is no decode stall and TPOT becomes predictable. P is a prefill chunk; D is one decode token." },
    { "title": "Who does this", "say": "Prefill chunks piggyback on the decode batch instead of monopolizing it. Sarathi-Serve packs chunks and decodes into this budget; DeepSpeed-FastGen's Dynamic SplitFuse does the same with a different scheduling rule." }
  ],
  "14": [
    { "title": "The shared root", "say": "The KV cache is stored as a radix tree over token sequences. The BOS token and an 800-token system prompt sit at the root, computed once and shared by every request." },
    { "title": "Each request prefills only its suffix", "say": "Requests with the same system prompt hit the same green root: each only prefills its own new blue suffix: for example Summarise or Translate." },
    { "title": "Multi-turn reuses too", "say": "Multi-turn conversations extend a branch: turn 2 attaches to turn 1's cached green node and reuses it, so only the new turn is prefilled." },
    { "title": "LRU eviction", "say": "When the pool is full, unused leaves are evicted least-recently-used: here the Translate leaf; reference counts keep in-flight requests safe." },
    { "title": "The three patterns", "say": "Request 1 reuses 800 tokens and prefills its 40-token suffix, request 2 hits the same green node, and a later turn finds the previous turn cached." },
    { "title": "The reported gain", "say": "SGLang pairs RadixAttention with cache-aware scheduling and compressed finite-state machines for up to ~6× throughput on typical LM programs [103]." }
  ],
  "15": [
    { "title": "Colocated by default", "say": "Left: by default each GPU runs both phases. Prefill (P) is compute-bound, decode (D) is memory-bound, and here all three GPUs do both at once." },
    { "title": "The coupling is the problem", "say": "A prefill burst delays the decodes beside it (TPOT spikes), one layout cannot optimise both phases, and goodput is left on the table." },
    { "title": "Give each phase its own pool", "say": "Disaggregation gives each phase its own pool: prefill is sized for compute with parallelism and replication, instead of sharing chips with decodes." },
    { "title": "KV crosses the network", "say": "The KV cache then crosses the network: 128 KiB per token, so 512 MiB for 4k tokens over RDMA. It must be fast and overlapped with compute, landing in a decode pool sized for memory and large batches." },
    { "title": "SLO-aware routing", "say": "A scheduler routes each request to the cheapest prefill plus decode pair under its SLO. DistServe reported up to ~7× more requests meeting SLO; Mooncake pools KV across HBM, DRAM and SSD." }
  ],
  "16": [
    { "title": "Instance A is overloaded", "say": "Instance A is overloaded: a long 64k-context request, a queue of 8 waiting, and a KV pool nearly full, so preemption risk and p99 both rise." },
    { "title": "Fixed placement gets stuck", "say": "Fixed placement leaves that queue stuck: the GPU is busy, but badly, and tail latency grows for every arriving request." },
    { "title": "Instance B is idle", "say": "Instance B meanwhile is idle: an empty queue and roughly 60 GiB of free KV capacity, unused." },
    { "title": "The scheduler decides", "say": "The scheduler sees the imbalance. Should the live request move from A to B? Yes, B is where the free capacity is." },
    { "title": "Live migration", "say": "Llumnix migrates the request and its KV blocks page by page while it is still running. Reported gains include higher throughput at equal latency and large reductions in p99." }
  ],
  "17": [
    { "title": "A mixed batch", "say": "One batch arrives from three LoRA adapters in mixed order: A, B, A, C, B, A, C. Serving it together needs the right adapter applied to each token." },
    { "title": "Gather by adapter", "say": "SGMV first gathers the tokens by adapter, forming segments of unequal length: three A tokens, two B, two C." },
    { "title": "One batched kernel", "say": "Then one kernel launches over all segments. Per adapter r it computes y = x·W0 + (x·Aᵣ)·Bᵣ: the base weight W0 is shared, only the tiny Aᵣ, Bᵣ differ per segment." },
    { "title": "Scatter back", "say": "The results are scattered back to the original batch order, so every token gets its own adapter's update without splitting the batch." },
    { "title": "Why it matters", "say": "That means one kernel per batch, not per adapter, with base weights shared in memory and adapters cheap to swap. Reported up to ~12× throughput over per-adapter serving; now standard in vLLM, SGLang and TGI." }
  ],
  "18": [
    { "title": "Data parallel", "say": "Data parallel: three GPU replicas, each holding the full model and serving different requests. The simplest option when the model already fits on one GPU." },
    { "title": "Tensor parallel", "say": "Tensor parallel: every layer's weights are split across the GPUs (W/4 each) and combined with an all-reduce. Since decode is memory-bandwidth bound, splitting weights divides the bytes each chip reads." },
    { "title": "Pipeline parallel", "say": "Pipeline parallel: layers are split by stage (L1–10, L11–21, L22–32) passing activations point to point. It pays bubbles but little bandwidth, so it suits very large models across nodes." },
    { "title": "Multiplexing", "say": "Multiplexing (AlpaServe): several models share the same GPUs, packing M1–M4 onto shared hardware so SLOs are met with fewer GPUs." },
    { "title": "The governing rule", "say": "Decode is memory-bandwidth bound, so sharding weights across GPUs helps; prefill is compute-bound, so sharding activations or long-context KV spreads the work." },
    { "title": "The trade-off", "say": "Tensor parallelism pays an all-reduce every layer, fine within a node on NVLink, while pipeline parallelism pays bubbles instead. When a model fits on one GPU, replicas are simplest." }
  ],
  "19": [
    { "title": "The hierarchy", "say": "FlexGen starts from the memory hierarchy: fast GPU VRAM, larger CPU DRAM holding weights and KV, and SSD for cold tensors that must be streamed in." },
    { "title": "LP scheduling", "say": "Its linear-programming scheduler picks, per step, which tiles live where and what to prefetch. It trades latency for throughput, letting a large model run on one GPU [98]." },
    { "title": "Hot and cold neurons", "say": "PowerInfer exploits activation sparsity: hot neurons, always active, live on the GPU, while cold, rarely active neurons live on the CPU." },
    { "title": "The predictor", "say": "A predictor reads layer L−1's output and guesses which cold neurons layer L needs, so only the active slice is fetched. Reported ~11× over llama.cpp on a consumer GPU plus CPU [104]." },
    { "title": "Row streaming from flash", "say": "LLM in a flash keeps the full model in flash storage, too slow to read whole per token. Windowed loading retains a recent window of rows, and selective loading predicts the next layer's active rows." },
    { "title": "Hierarchy becomes the scheduler", "say": "Only the rows that fire are fetched from flash [102]. All three approaches turn the memory hierarchy into the scheduler." }
  ],
  "20": [
    { "title": "Layer 1 · requests and SLOs", "say": "Chat completions, batch and agent workloads arrive, each carrying constraints on TTFT, TPOT and goodput." },
    { "title": "Layer 2 · cluster scheduler", "say": "The cluster scheduler decides where each request runs: SLO-aware routing (DistServe), KV pool and prefix hits (Mooncake), live migration (Llumnix), and separate prefill and decode pools." },
    { "title": "Layer 3 · per-instance engine", "say": "The per-instance engine (vLLM, SGLang, TensorRT-LLM) decides what runs on each step: continuous batching (Orca, §14), chunked prefill (Sarathi, FastGen, §16), paged KV with prefix cache (vLLM, SGLang, §15/§17), multi-LoRA (Punica, §20) and speculation (EAGLE-2, §13)." },
    { "title": "Layer 4 · kernels and numerics", "say": "Each step compiles to kernels and numerics: FlashAttention-3 and FlashInfer (§10), quantized matmuls from AWQ, GPTQ and SmoothQuant (§12), and RoPE (§11): what makes mixed batches fast." },
    { "title": "Layer 5 · hardware", "say": "Everything is a bytes-moved problem. The hardware hierarchy is the ultimate constraint: GPU HBM ~3.35 TB/s and 80 GB, SM SRAM ~19 TB/s and 228 KB, RDMA between pools, CPU DRAM or SSD offload (§22)." },
    { "title": "The whole stack in one line", "say": "Every layer is answering the same question: how do we move fewer bytes, or do more useful work per byte moved?" }
  ],
  "21": [
    { "title": "Mode collapse", "say": "With an ordinary prompt, samples collapse onto the top mode: the same answer over and over." },
    { "title": "Verbalized sampling", "say": "Verbalized Sampling asks the model to write out a distribution over candidate answers and samples from it, spreading mass across modes without retraining [77]." },
    { "title": "Two places to act", "say": "Model-and-decoding methods reduce passes and bytes (FlashAttention §10, speculative decoding §13); prompt-and-sampling methods change the distribution you sample from." },
    { "title": "Two independent dials", "say": "Decoding changes the cost per step; Verbalized Sampling changes what you sample." }
  ],
  "22": [
    { "title": "OCR with a compact VLM", "say": "PaddleOCR-VL uses a 0.9B vision-language model for multilingual document parsing [57]; PaddleOCR 3.0 is the surrounding toolkit report [58]." },
    { "title": "Super-resolution timeline", "say": "SRCNN starts with a 3-layer CNN [67]; FSRCNN adds a deconvolutional end and reports ~40× faster [66]; SRGAN adds perceptual and adversarial losses [65]; TTSR brings a texture transformer [64]; SwinIR uses a Swin Transformer for restoration [62]. Surveys cover SR [63] and low-light enhancement [61]." },
    { "title": "Diffusion generation", "say": "DALL·E 2 runs text → prior → CLIP image latent → decoder [72]. DiT puts a Transformer backbone on latent patches [70], and ControlNet adds conditioning to a frozen model [71]." },
    { "title": "Same blocks", "say": "Diffusion generation is a transformer workload: the same attention blocks and GEMMs as Chapter 04, run many times per sample." }
  ],
  "23": [
    { "title": "Encode the audio", "say": "Speech-to-text first encodes the waveform once with a Conformer plus attention [42, 39]." },
    { "title": "CTC, attention, or both", "say": "CTC emits alignment-friendly frames and conditioning it on intermediate predictions relaxes its independence assumption [38]. Attention decoders learn context, a hybrid architecture uses both [39], and [37] adds audio-textual context through a conditional VAE." },
    { "title": "Autoregressive TTS", "say": "Autoregressive speech synthesis produces one frame at a time: serial and slow." },
    { "title": "FastSpeech 2 in parallel", "say": "FastSpeech 2 predicts all frames in one parallel pass, non-autoregressively, fast and high quality [45]; the survey [44] maps the wider landscape." },
    { "title": "Same trade-off as text", "say": "Speech asks the decoding question twice: align frames to text, then produce frames without the serial loop (§7, §4)." }
  ],
  "24": [
    { "title": "The feature checklist", "say": "The inference-engine survey [115] lists the serving techniques of this book as engine features: paged KV, continuous batching, chunked prefill, quantization, speculation, disaggregation." },
    { "title": "Map back to Chapter 04", "say": "Read the feature list as a checklist over Chapter 04; §23 assembles the same pieces into one stack." },
    { "title": "Above the engine", "say": "Looper [124] sits one layer higher: model metrics feed evaluation, which feeds product decisions and deployment." },
    { "title": "Feedback", "say": "Serving data returns to evaluation and closes the loop between the model and the decision." },
    { "title": "Metric to decision", "say": "Metrics become product decisions, and engines are chosen against them." }
  ]
};
