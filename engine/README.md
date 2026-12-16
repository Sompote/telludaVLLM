# vLLM engine for macOS on Telluda: development notes

The [main README](../README.md) describes the current architecture and results. This file keeps the measurements in the order they were taken, so its earlier sections describe kernels and settings that later sections replace.

This folder replaces the llama.cpp server with vLLM. vLLM 0.35.0 does not install on an Intel Mac, because its engine needs PyTorch 2.14 with CUDA and the last PyTorch wheel for Intel macOS is 2.2.2. Its serving half is a separate Rust program, `vllm-rs`, which talks to the engine over ZeroMQ, so only the engine had to be rewritten. The engine here is new Rust code that speaks vLLM's engine-core protocol, runs Qwen4-35B-A3B from the existing GGUF file, and launches its CUDA kernels through Telluda. It contains no llama.cpp code and links no llama.cpp library.

```text
client ── OpenAI API ──> vllm-rs (vLLM 0.35.0, unmodified Rust frontend: HTTP, chat template, tokenizer)
                            │ ZeroMQ + MessagePack, vLLM engine-core protocol
                            v
                         vllm-telluda-engine (engine/core: scheduler, continuous batching, sampler)
                            │
                            v
                         telluda-qwen4 (engine/qwen4: GGUF reader, weight decoders, Qwen4 forward pass)
                            │ CUDA driver API, PTX kernels (optional)
                            v
                         Telluda ──> Metal ──> Radeon Pro 5500M
```

## What was checked

The executor reproduces the saved CPU reference for the first 18 greedy tokens. The test feeds the 25 prompt tokens of `bench/mtp/ask.py` and compares the output with [`bench/checked/quant3/cpu-8-10-0.txt`](../bench/checked/quant3/cpu-8-10-0.txt), tokenized with the model's own tokenizer. The first output is the special token 248068, which the saved text does not show, and the next 17 tokens match the reference text. At step 18 the engine picks token 9826 over token 57616 with a logit margin of 0.248, whereas the reference picked 57616, and both runs then continue with the same words. The margins at the three steps before were 3.9 to 13.5, so this is a near-tie and not a structural error. A likely cause is that llama.cpp's CPU kernels quantize activations to 8 bits before each product while this engine keeps them in single precision, but that explanation was not tested.

The full vLLM path works on this Mac. `vllm-rs` built from the vLLM 0.35.0 source release in 21 minutes, registered the engine, and reported `max_model_len` 2048 from the engine's handshake. A greedy `/v1/completions` request with the benchmark prompt returned 32 tokens whose text matches the direct run, and `/v1/chat/completions` rendered the model's chat template and streamed tokens. Two requests sent together returned the same text as the same requests sent alone, which checks that batching does not change results.

Telluda runs the engine's kernels with matching tokens. `kernels/qwen4.cu` holds two CUDA kernels, for Q8_0 and Q6_K weights, compiled to PTX by Telluda's clang and loaded with `cuModuleLoad`. On start the engine multiplies up to 4,096 rows of each weight shape on both devices and stops if they differ by more than 1e-3 relative. The largest deviation was 2.1e-7 for the output projection and 5.9e-7 across all dense projections, and both GPU plans produced the same 12 tokens as the CPU.

## Speed

Every timing below was taken while macOS limited the CPU to between 20% and 47% of its speed (`pmset -g therm`), so these numbers cannot be compared with the 100% runs in the main README. They show ratios inside one session only.

| Run | Result | Basis |
|---|---|---|
| CPU executor, decode | 1.25 to 1.93 tokens/s | `tv-run`, 8 threads, 19 and 31 greedy steps |
| CPU executor, decode at a 20% limit | 0.67 tokens/s | `tv-run`, 11 steps |
| One request through vLLM | 57 tokens in 68.6 s | 25 prompt and 32 output tokens |
| Two requests through vLLM together | 110 tokens in 76.3 s | 57 and 53 tokens, one batched engine |
| Output projection on Telluda (`--gpu head`) | 0.22 s per step | against 0.10 s on the CPU in the next run |
| All dense projections on Telluda (`--gpu dense`) | 0.16 tokens/s | against 0.67 tokens/s on the CPU in the next run |

The CPU executor is slower than llama.cpp's 7.72 tokens/s. The routed experts take about two thirds of a decode step (16.3 of 24.9 s over 31 steps). The decoders for IQ3_XXS, IQ3_S, Q8_0 and Q6_K now use AVX2 (`qwen4/src/simd.rs`) and give the same bits as the scalar code, but no run at a 100% CPU speed limit exists yet, so their effect on tokens/s is unmeasured.

The two GPU rows of this table used the first kernels, which read weights byte by byte with one thread per row. They were replaced, and the section on the GPU split below gives the current figures.

Batching already pays on the CPU. Each weight row is decoded once per step and reused for every sequence, and tokens that route to the same expert share one decode, so the second request added 53 tokens for 7.7 s of extra wall time.

## GPU split and batched throughput

The Radeon and the CPU now share the work of every step. `GPU=experts:N+dense` places the N most selected routed experts of each layer on the Radeon, together with the large dense projections (delta-net input and output, attention query and output, output head). In each layer the expert jobs are divided between the devices by a running cost estimate and run at the same time, and each large dense product is shared by rows in the ratio of the measured speeds. The experts are chosen from router counts over a 556-token calibration text that does not contain the benchmark prompt (`expert_usage_iq3.txt`). On that text the 76 most selected experts of a layer take 77% of the selections on average, against 28% for the first 76 by index.

Every configuration below gives the same 18 reference tokens, and the start-up check found a largest GPU to CPU deviation of 3.9e-7 relative. All runs decode 8 sequences of the benchmark prompt, start at a CPU speed limit of 100 and report total output tokens per second.

| Run | Length | Tokens/s in total | CPU limit at end |
|---|---|---:|---:|
| CPU only | 120 tokens, 20.3 s | 5.91 | 37 |
| 76 experts per layer on the Radeon, first kernels | 120 tokens, 17.6 s | 6.83 | 41 |
| 32 experts per layer and dense on the Radeon | 88 tokens, 10.0 s | 8.78 | 62 |
| same, 8 threads, no row sharing | 184 tokens, 34.8 s | 5.29 | 39 |
| same, 5 threads, row sharing | 184 tokens, 30.6 s | 6.01 | 45 |
| same, through vLLM, 8 requests of 32 tokens | 256 tokens, 70.5 s | 3.63 | 29 |

The 12 tokens/s target was not reached. The best short run gave 8.78 tokens/s, and runs longer than 30 s settle near 6 tokens/s because macOS cuts the CPU speed limit to between 29% and 45% once the machine is hot. The vLLM figure is lower still because it is end to end, with eight 25-token prompts included, over the longest and hottest run. A single sequence decodes at 4.2 to 5.2 tokens/s from a cool start.

Three facts shaped the kernels. The Radeon runs short per-thread loops far faster than long ones: a matrix-vector kernel reached 50 G weights/s with 256 threads per row and a shared-memory reduction, against 1.5 to 3 G weights/s with one thread per row, so every kernel now uses one block per output row. The GPU cost of an activation column equals the cost of the weights, so batching does not make the dense products cheaper on the GPU. Only 24 of the 40 layers store their experts as IQ3_XXS and IQ3_S, which is the layout the expert kernels cover, and the other 16 layers keep their experts on the CPU.

The single 3.5 GB heap limits the GPU share. A second Telluda pool (`TELLUDA_POOLS`) copies data correctly but returned zeros from kernels in a minimal test, so it is not used, and the 3,354 MiB plan above fills the one heap.

## Profile of a batched step and what was fixed

A decode-only profile of eight sequences (`TELLUDA_PROFILE=1`, nine steps from a cool start) showed that the GPU dense calls took 51% of the step and that each call was about three times slower inside the engine than the same kernel launched in a loop. The cause is the Radeon's idle clock state. The largest dense product for eight sequences takes 2.3 ms when launched back to back, 5.5 ms after a 2 ms pause and 15.3 ms after a 10 ms pause (mean of 30 launches each), and the engine always pauses between GPU calls while the CPU works. Telluda's keep-alive kernel (`TELLUDA_KEEPALIVE=20000`, now the default in `serve.sh`) brings the paused cases to 2.8 and 3.7 ms.

| Part of nine decode steps, 8 sequences | Before | After |
|---|---:|---:|
| GPU dense products | 4.87 s | 2.36 s |
| Delta-net convolution and recurrence | 1.93 s (prompt included) | 0.35 s |
| Routed experts, all layers | 2.77 s | 3.71 s |
| Small CPU products | 0.98 s | 1.18 s |
| Decode rate, total | 7.51 tokens/s | 8.60 tokens/s |

Three changes produced the "after" column: the keep-alive, sequences advancing in parallel through the recurrence, and CPU experts running one per core in layers with many jobs. Large dense products also run on the Radeon alone now, since it finishes them in under 4 ms and the CPU stays cooler. The expert and small-product rows rose because the CPU speed limit ended lower in the second run (41 against 58), which is the limit described next.

The machine cannot hold these rates. Over 24 decode steps the CPU speed limit fell from 100 to 20, and the totals were 4.74 tokens/s for 8 sequences (184 tokens in 38.8 s) and 3.53 tokens/s for 16 sequences (368 tokens in 104.3 s). A single sequence decodes at 4.65 tokens/s over 17 steps. A fully clocked Radeon adds heat to the same chassis, so the keep-alive raises short-run speed and lowers sustained speed. A target of 20 tokens/s would need a step for 8 sequences in 0.4 s. The routed experts alone take 0.41 s of the present 0.93 s step, and they cannot all move to the Radeon, because they need 12.8 GB against one 3.5 GB heap.

## Evaluation through vLLM

`engine/bench.py` measured the full path (vLLM frontend, engine core, 32 output tokens per request, greedy) after all the changes above. Each run started at a CPU speed limit of 100, and every request in a run returned the same text. The results are in [`bench/vllm/eval`](../bench/vllm/eval).

| Configuration | Requests | First token | Decode, total | End to end, total | CPU limit at end |
|---|---:|---:|---:|---:|---:|
| CPU only | 1 | 1.92 s | 4.59 tokens/s | 3.78 tokens/s | 100 |
| CPU only | 8 | 12.05 s | 9.42 tokens/s | 6.67 tokens/s | 64 |
| 80 experts per layer and device chain, two streams | 1 | 4.54 s | 3.20 tokens/s | 2.30 tokens/s | 100 |
| same | 4 | 10.41 s | 7.55 tokens/s | 4.79 tokens/s | 100 |
| same | 8 | 16.63 s | 9.98 tokens/s | 6.10 tokens/s | 100 |

The decode column is the mean rate per request times the number of requests. The end-to-end column divides all output tokens by the wall time, so it includes the 25-token prompts.

The Radeon does not pay for itself in this evaluation. With eight requests it decodes 6% faster than the CPU alone (9.98 against 9.42 tokens/s) and is 9% slower end to end, because prompts with more than eight columns bypass the device chain and take 4.6 s longer to reach the first token. With one request the CPU alone is faster on every measure. The GPU configuration left the CPU speed limit at 100, whereas the CPU-only run ended at 64, so the GPU path may hold its rate better over long runs, but that was not measured here. The CPU-only figures are also far above the 5.91 tokens/s of the first batched run, because the CPU fixes made along the way (AVX2 decoders, one expert per core, sequences in parallel through the recurrence) apply to both configurations.

## What limits the speed

Three measurements bound what this machine can reach, and they were taken to judge a 12 tokens/s target. A Telluda round trip costs 0.33 ms (upload 8 KB, a small kernel, synchronise, read 8 KB, mean of 300), and twelve launches before one synchronisation cost 0.69 ms. The first GPU kernels reach 3.3 G weights/s on the Radeon (Q8_0, 8,192 by 8,192, mean of 20 launches). The CPU kernels, now AVX2 and bit-identical to the scalar decoders, reach 2.2 G weights/s on IQ3 experts and 8.0 G weights/s on Q6_K with 8 threads (`tv-kbench`), but these two figures were taken at a 20% CPU speed limit.

One token reads about 3.3 G weights: 1.0 G in routed experts, 1.8 G in dense projections and 0.5 G in the output projection. A rate of 12 tokens/s therefore needs about 40 G weights/s sustained through a chain of layers that cannot overlap, because each layer waits for the one before it. The tuned llama.cpp build reaches about 25 G weights/s on the CPU (7.72 tokens/s) and 9.4 tokens/s with 11 blocks on the Radeon. The GPU cannot hold the whole model, since the IQ3 experts alone take 12.8 GB against 8 GB of VRAM, so the CPU always carries part of every token. On this evidence a single request above 12 tokens/s is not reachable on this Mac with this engine, and the realistic range after kernel work is 6 to 9 tokens/s.

## Use

```sh
engine/setup.sh                      # fetch vLLM 0.35.0, build vllm-rs, the engine and the PTX kernels
PORT=8000 engine/serve.sh            # CPU only
GPU=experts:32+dense T=5 SEQS=8 engine/serve.sh   # experts and dense projections shared with the Radeon

curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Define effective stress in one sentence."}],
  "max_tokens": 64}'
```

The frontend needs the tokenizer files, which the GGUF repository does not carry. Download `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from the `tokenizer-compat` folder of `Qwen/Qwen4-35B-A3B` on Hugging Face, together with `config.json` and `generation_config.json` from its root, into `~/models/qwen4-35b/tokenizer`, or point `QWEN_TOKENIZER` at another folder.

The executor can be tested without the frontend. `--expect` makes the run fail on the first token that differs.

```sh
engine/qwen4/target/release/tv-run "$QWEN_MODEL" --threads 8 --n 12 \
  --tokens 248045,846,198,814,20139,16665,57616,321,9827,89480,5834,579,799,31350,9826,364,449,14246,5286,13,248046,198,248045,74455,198 \
  --expect 248068,760,1156,369,9859,364,449,15673,314,16665,57616,321
```

## Layout

| Path | Content |
|---|---|
| `qwen4/src/gguf.rs` | GGUF v3 reader with memory-mapped split files |
| `qwen4/src/quant.rs` | decoders for F32, F16, BF16, Q8_0, Q4_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS, and the row-parallel product |
| `qwen4/src/tables.rs` | IQ3 and IQ4 codebooks, generated from ggml's header by `qwen4/tools/gen_tables.py` because they define the file format |
| `qwen4/src/model.rs` | Qwen4 forward pass: hyper-connection mixers, gated delta-net layers, gated full attention, routed experts, n-gram per-layer embeddings |
| `qwen4/src/gpu.rs`, `qwen4/kernels/` | Telluda backend through the CUDA driver API, and the CUDA kernels |
| `core/src/engine.rs` | request queue, admission, continuous batching, stop rules, logprobs |
| `core/src/sampler.rs` | temperature, top-k, top-p, min-p, penalties, logit bias, allowed and bad tokens, seeds |
| `core/src/io.rs` | ZeroMQ loop, adapted from vLLM's `mock-engine` (Apache-2.0) |
| `vendor/` | vLLM 0.35.0 source, fetched by `setup.sh` and not committed |

## Limits

- **Context of 2,048 tokens.** The full-attention layers attend densely. The reference selects at most `indexer.top_k` = 2,048 cached cells per query, which is every cell up to that length, so the sparse indexer is not implemented and longer requests are rejected.
- **One model file tested.** Only the UD-IQ3_XXS file was run. The IQ2 file needs an IQ2_XXS decoder, and loading it fails with a clear error until that exists.
- **Text only, no MTP.** The prediction block `blk.40` is not loaded, so there is no speculative decoding, and image inputs are not supported.
- **Engine features not implemented.** Structured outputs are ignored, and prompt logprobs, prefix caching and LoRA are not available. Stop strings work because the frontend applies them.
- **Correctness evidence is one prompt.** The check covers 32 greedy tokens of a single prompt and four short requests through the server. It does not establish general model quality.

## Integer kernels and the 4-bit expert cache

A single-thread benchmark (`tv-kbench`) showed that the IQ3 expert decode ran at 2.4 G weights/s per core against 8.0 for Q6_K, because each group of values needs a table gather. Two changes followed. Products now use signed-byte weights and activations quantized to 8 bits per block of 32, which adds 20 to 40% on large dense products (115 against 82 G MAC/s on the delta-net input with eight columns) and deviates from the exact product by 3 to 6 parts per thousand. Each IQ3 expert is repacked exactly to 4-bit codes on first use and decoded with a byte shuffle, which runs at 17 to 20 G weights/s per core. Direct decode of eight sequences on the CPU then gave 10.9 to 12.7 tokens/s, the vLLM path gave 10.6 to 10.9, and dense projections on the Radeon in two streams gave 8.38. The main README carries the tables.

## Night of 16 to 17 December: from 10.8 to about 20 tokens/s decode

The measurements in this section were taken by alternating builds in short runs after a cooldown, or by cycle counts from `/usr/bin/time -l`, because single wall-clock runs on this machine differed by a third from one run to the next.

A sample profile showed that kernels were only part of the cost. The changes that followed, in order: Q8_0, IQ4_XS and Q4_K rows multiplied straight from the file bytes, product results written directly from the parallel region, F16C for block scales, the dense Q6_K and Q8_0 weights held as bytes with integer block scales and sums kept in 32-bit integers over 256 values, column chunks of 32 for wide products, and expert block scales stored as a 4-bit code per 32 values. The first three together cut cycles by about 6% (514 against 547 G for the same run). The integer block scales raised the output head from 121 to 167 G multiply-adds/s with eight columns.

Rejected after measurement: fusing products that share an input (13.2 against 13.5 tokens/s), a direct IQ3 kernel without the cache (2.15 against 12.5 G weights/s per core, with gather or with ordinary loads), 4, 6, 12 and 16 threads, two and four CPU streams (14.5, 14.5 and 10.1 tokens/s for one, two and four), caching IQ4_XS experts, and the device chain on the Radeon with all experts on the CPU (1.0 s per step rising to 16 s).

The rested vLLM rounds ended at 19.2 to 20.7 tokens/s decode in total and 14.0 to 14.6 end to end for eight requests, and 6.6 tokens/s decode for one request. The main README carries the tables.

