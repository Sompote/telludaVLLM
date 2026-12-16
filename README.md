# TelludaLLM on vLLM

This repository serves **Qwen4-35B-A3B** with **vLLM** on a 2019 Intel MacBook Pro (32 GB of RAM, 8 GB AMD Radeon Pro 5500M). vLLM 0.35.0 does not install on an Intel Mac, because its engine needs PyTorch 2.14 with CUDA and the last PyTorch wheel for Intel macOS is 2.2.2. Its serving half is a separate Rust program, `vllm-rs`, which talks to the engine over ZeroMQ, so only the engine had to be replaced. The engine here is new Rust code that speaks vLLM's engine-core protocol, runs the model from its GGUF file, and launches CUDA kernels on the Radeon through [Telluda](https://github.com/Sompote/Telluda), which translates PTX to Metal. It contains no llama.cpp code and links no llama.cpp library.

[Architecture](#architecture) · [Results](#results) · [Quick start](#quick-start) · [Options](#options) · [Layout](#repository-layout) · [Limits](#limits) · [Earlier llama.cpp build](#earlier-llamacpp-build)

## Status

The engine reproduces the saved CPU reference for the first 18 greedy tokens and serves `/v1/completions` and `/v1/chat/completions` through the unmodified vLLM frontend. On the CPU alone, eight concurrent requests decode at 19 to 21 tokens/s in total through vLLM, and 14.0 to 14.6 tokens/s end to end when the time for their prompts is counted. A single request decodes at 6.6 tokens/s. These are rested figures: each round starts after the machine has cooled, and a run on a warm machine is slower. The CPU-only configuration is the one to use, because the Radeon makes this engine slower in every arrangement tested. The [results](#results) give every number with its basis.

## Architecture

The system is two programs joined by vLLM's own engine protocol. `vllm-rs` owns everything a client sees, and the engine owns everything that touches weights. The engine runs on the CPU. A Telluda path to the Radeon exists and is correct, but it is slower on this machine and is described last.

### Components

```mermaid
flowchart TB
    client["Client<br/>OpenAI-compatible HTTP"]

    subgraph frontend["vllm-rs: vLLM 0.35.0 Rust frontend, unmodified"]
        http["HTTP server<br/>/v1/completions, /v1/chat/completions"]
        chat["Chat template and tokenizer<br/>stop strings, streaming, detokenizer"]
    end

    subgraph core["vllm-telluda-engine: engine/core"]
        io["ZeroMQ loop<br/>requests, aborts, utility calls"]
        sched["Scheduler<br/>admission, continuous batching, stop rules"]
        sampler["Sampler<br/>temperature, top-k, top-p, penalties, logprobs"]
    end

    subgraph exec["telluda-qwen4: engine/qwen4"]
        fwd["Qwen4 forward pass<br/>one batch of columns per step"]
        state["Per-sequence state<br/>recurrence, attention cache, token history"]
        dense["Dense kernel<br/>bytes with integer block scales"]
        experts["Expert kernels<br/>4-bit cache and file bytes"]
    end

    subgraph mem["Memory"]
        gguf["GGUF file, memory-mapped<br/>28.7 GB on disk"]
        dcache["Dense byte cache<br/>about 2.6 GB"]
        ecache["Expert 4-bit cache<br/>up to 12 GB"]
    end

    gpu["Optional: Telluda backend<br/>PTX kernels on the Radeon"]

    client --> http --> chat
    chat -- "token ids, sampling parameters<br/>ZeroMQ + MessagePack" --> io
    io --> sched --> fwd
    fwd --> sampler --> io
    io -- "new token ids, finish reason" --> chat
    fwd <--> state
    fwd --> dense --> dcache
    fwd --> experts --> ecache
    experts --> gguf
    gguf -. "decoded once" .-> dcache
    gguf -. "repacked on first use" .-> ecache
    fwd -.-> gpu
```

The boundary between the two programs carries token ids in and token ids out. The frontend therefore needs only the tokenizer files, and the engine never sees text. The engine registers with the frontend through the same handshake that vLLM's Python engine uses and reports its context length and batch limits there.

### A request through the system

The scheduler works in steps, as vLLM's does. Each step it admits waiting requests into free slots, gives every decoding request one column, fills the rest of a 256-token budget with prompt tokens, and runs one forward pass over all columns. With eight slots (`SEQS=8`) and eight requests of 25 prompt tokens, the first step therefore carries 200 prompt columns, and every later step carries eight.

```mermaid
sequenceDiagram
    participant C as Clients
    participant F as vllm-rs
    participant S as Scheduler
    participant M as Forward pass

    C->>F: 8 chat requests
    F->>S: 8 requests as token ids
    Note over S,M: Prompt step
    S->>M: 200 prompt columns
    M-->>S: logits of the last token of each request
    S-->>F: first token of each request
    loop one step per output token
        Note over S,M: Decode step
        S->>M: 8 columns, one per request
        M-->>S: 8 logit vectors
        S->>S: sample, apply stop rules
        S-->>F: 8 new token ids
        F-->>C: streamed text
    end
    S-->>F: finish reasons
```

A weight row costs the same to read whether it multiplies one column or eight, which is why batching pays: eight requests decode at about 20 tokens/s in total, against 6.6 for one.

### The model

Qwen4-35B-A3B has 40 layers and a hidden size of 2,048. Each layer keeps four parallel residual streams, which a hyper-connection mixer combines before each block and updates after it. Thirty layers mix tokens with a gated delta-net recurrence, and every fourth layer uses gated full attention. Every layer then routes each token to 8 of 256 experts and adds one shared expert. Layer 1 also injects n-gram embeddings from a table of 160 million rows.

```mermaid
flowchart LR
    tok["Token ids"] --> emb["Embedding<br/>4 residual streams"]
    emb --> L

    subgraph L["One of 40 layers"]
        direction LR
        m1["Mixer<br/>norm, down, SiLU, up, gated mean"] --> mix{"Layer type"}
        mix -- "30 layers" --> gdn["Gated delta-net<br/>projections, convolution, recurrence"]
        mix -- "10 layers" --> att["Gated attention<br/>q, k, v, RoPE, cache"]
        gdn --> c1["Combine into streams"]
        att --> c1
        c1 --> m2["Mixer"] --> ffn["Router: 8 of 256 experts<br/>plus shared expert"] --> c2["Combine into streams"]
    end

    L --> head["Final mixer<br/>output projection, 248,320 logits"]
```

One token reads about 3.3 billion weights: 1.0 billion in routed experts, 1.8 billion in dense projections and 0.5 billion in the output projection. This count, and not the parameter total, sets the speed.

### One layer on the CPU

Every stage of a layer is a product with one of two kernels, or a short element-wise step. The dense stages share one read of each weight row across all columns of the batch. The experts differ per token, so tokens that route to the same expert share its rows and each expert runs as one task on one core.

```mermaid
flowchart TB
    res["Residual streams<br/>4 x 2,048 per column"]

    subgraph mixer1["Mixer"]
        n1["Norm per stream"] --> d1["Down 8,192 to 260<br/>dense kernel"] --> u1["Up 256 to 8,192<br/>dense kernel"] --> g1["Gated mean of streams"]
    end

    subgraph tok["Token mixer"]
        proj["Projections<br/>dense kernel"] --> seq["Recurrence or attention<br/>per sequence, on its state"] --> outp["Output projection<br/>dense kernel"]
    end

    subgraph mixer2["Mixer"]
        m2["Norm, down, up, gated mean<br/>dense kernel"]
    end

    subgraph ffn["Feed-forward"]
        router["Router<br/>softmax, top 8 of 256"]
        shared["Shared expert<br/>dense kernel"]
        routed["Routed experts, one task per expert<br/>4-bit cache or file bytes"]
        router --> routed
    end

    res --> n1
    g1 --> proj
    outp --> c1["Combine into streams"]
    c1 --> m2
    m2 --> router
    m2 --> shared
    routed --> c2["Combine into streams"]
    shared --> c2
    c2 --> nxt["Next layer"]
```

The state of a sequence stays with the engine between steps: the token history, the convolution and recurrence state of the 30 delta-net layers, and the key and value cache of the 10 attention layers. The recurrence state is the larger part, about 66 MB per sequence (30 layers of 32 heads of 128 by 128 floats plus the convolution history).

### CPU kernels

The CPU path multiplies packed weight codes directly and never expands a row to floats. Four kernels cover the model, and each was added because a profile showed the step it replaces.

| Weights | Kernel | Rate |
|---|---|---|
| Dense Q6_K and Q8_0 (mixers, delta-net and attention projections, output head) | signed bytes held in memory with integer block scales, sums kept in 32-bit integers over 256 values, one float conversion per block | 165 G multiply-adds/s on the output head with 8 columns, against 121 for the float-scale form |
| IQ3_XXS and IQ3_S experts | repacked once to 4-bit codes and decoded with a byte shuffle | 12 to 20 G weights/s per core, against 2 for the file format |
| IQ4_XS and Q4_K experts | 4-bit codes read straight from the file bytes | no decode step |
| Other formats | AVX2 decode to floats | fallback |

Activations are quantized to signed bytes, with one scale per 256 values for the dense kernel and one per 32 for the experts. This is the scheme of llama.cpp's CPU kernels, and it deviates from the exact single-precision product by 3 to 8 parts per thousand.

The IQ3 repack exists because of one instruction. IQ3 decodes through a table lookup per four values, and AVX2 gather is very slow on this CPU, which carries the Gather Data Sampling mitigation. A direct IQ3 kernel reached only 2 G weights/s per core with gather or with ordinary loads. IQ3 values are one of eight magnitudes with a sign, so each expert is repacked exactly to 4-bit codes on its first use. Block scales stay as the file's 4-bit code per 32 values and one float per 256, because the expert stage is limited by the bytes it reads: each layer reads about 75 MB for eight sequences in about 3.9 ms, close to what the memory can deliver. The cache holds up to 12 GB (`TELLUDA_EXPERT_CACHE_GB`), and the decoded dense weights take about 2.6 GB.

Two smaller changes removed waiting. Product results are written to their final place from the parallel region, where an earlier version allocated, zeroed and transposed a temporary on one thread while seven waited. Wide products, as in a prompt step with hundreds of columns, run in column chunks of 32 so the activations stay in cache.

### Memory

| What | Size | Kind |
|---|---:|---|
| GGUF file | 28.7 GB on disk | memory-mapped, only touched pages are resident |
| of which the n-gram table and token embedding | about 11.8 GB | a few rows per token |
| of which IQ4_XS and Q4_K experts, read directly | about 4.4 GB | resident as they are used |
| Dense byte cache | about 2.6 GB | allocated, built on first use of each weight |
| Expert 4-bit cache | up to 12 GB, 4.6 GB after one 32-token request | allocated, built on first use of each expert |
| Per-sequence state | about 66 MB per sequence, plus 41 KB per cached token | allocated per request |

Once an IQ3 expert is in the 4-bit cache, its pages in the file are no longer read. On this 32 GB machine the two caches pushed other applications into swap during the tests, so the cache budget is the setting to lower first.

### Optional GPU path through Telluda

The engine can also run kernels on the Radeon Pro 5500M. Telluda exports the CUDA driver API and translates the PTX of `engine/qwen4/kernels/qwen4.cu` to Metal. Three plans exist: the large dense products, a share of each layer's experts chosen from router counts, and a device chain that keeps a layer's dense products and the element-wise steps between them on the Radeon. Every plan gives the same tokens as the CPU, and the start-up check compares each kernel with an exact reference. None is faster than the CPU kernels on this machine, so `GPU=none` is the default.

```mermaid
sequenceDiagram
    participant H as Host CPU
    participant G as Radeon via Telluda

    Note over H,G: One layer, one stream of up to 8 sequences
    H->>G: launch mixer chain and mixer projections
    G-->>H: read projections
    H->>H: delta-net recurrence or attention on per-sequence state
    H->>G: upload result, launch output projection, combine, second mixer chain, shared expert
    G-->>H: read mixed stream
    H->>H: router picks 8 experts per token
    par experts with a device copy
        H->>G: launch expert kernels
        G-->>H: read expert outputs
    and experts on the CPU
        H->>H: AVX2 expert products, one expert per core
    end
    H->>G: upload routed sum, launch combine
```


The 5500M allows Metal buffers of at most 3.5 GB, so a plan with experts and dense weights uses two Telluda heaps. The experts cannot all move to the Radeon, because they take 12.8 GB in the file.

| Weights | Size on device | Placement with `GPU=experts:80+chain` |
|---|---:|---|
| Dense projections of all layers and the output head | about 2.75 GB | second heap, repacked to signed bytes with a scale per 16 values |
| 80 most selected experts of each of 24 layers | 3.26 GB | first heap, repacked to 32-bit words |
| Other experts of those layers, and all experts of 16 layers | about 10.4 GB in the file | CPU, read from the memory-mapped GGUF |
| Token embedding and n-gram table | about 11.8 GB in the file | CPU, a few rows per token |


The sequence state stays on the host in every plan, so the CPU path and the device chain interoperate, and a prompt wider than eight columns runs on the host before decoding continues on the chain.

## Results

### Correctness

The executor reproduces the saved CPU reference for the first 18 greedy tokens. The test feeds the 25 prompt tokens of `bench/mtp/ask.py` and compares the output with [`bench/checked/quant3/cpu-8-10-0.txt`](bench/checked/quant3/cpu-8-10-0.txt), tokenized with the model's own tokenizer. At step 18 the engine picks token 9826 over token 57616 with a logit margin of 0.248, whereas the reference picked 57616, and both runs then continue with the same words. The margins at the three steps before were 3.9 to 13.5, so this is a near-tie and not a structural error. A likely cause is that llama.cpp's CPU kernels quantize activations to 8 bits while this engine keeps them in single precision, but that explanation was not tested.

Every GPU configuration gives the same 18 tokens. On start the engine compares each kernel with the CPU on real weights and stops above a relative deviation of 1e-3, and the largest deviation seen was 3.9e-7. The device chain also returned the same tokens as the CPU path for all eight sequences of a batched run, and the AVX2 decoders give the same bits as the scalar decoders.

### Throughput through vLLM

`engine/bench.py` measured the full path with 32 output tokens per request and greedy decoding, on the CPU alone. Each round started 150 to 180 s after the macOS CPU speed limit returned to 100, one untimed round ran first so the expert cache was filled, and every request in a round returned the same text. The raw rows are in [`bench/vllm`](bench/vllm), in `eval7` and `eval9` for the first two rows.

| Build | Requests | First token | Decode, total | End to end, total | CPU limit at end |
|---|---:|---:|---:|---:|---:|
| Integer block scales (`eval7`), three rounds | 8 | 5.95 to 6.02 s | 20.5 to 20.7 tokens/s | 14.46 to 14.54 tokens/s | 87 to 100 |
| Same with compact expert scales (`eval9`), three rounds | 8 | 5.46 to 6.45 s | 19.2 to 20.4 tokens/s | 14.02 to 14.62 tokens/s | 85 to 100 |
| Same | 1 | 1.04 s | 6.59 tokens/s | 5.72 tokens/s | 100 |
| Earlier: 4-bit expert cache with float block scales (`eval5`) | 8 | 6.61 to 6.68 s | 18.2 to 18.7 tokens/s | 12.8 to 13.1 tokens/s | 52 to 64 |
| Earlier: first integer kernels (`eval2`), not rested | 8 | 7.60 to 7.96 s | 10.6 to 10.9 tokens/s | 8.2 to 8.4 tokens/s | 33 to 35 |
| Earlier: float kernels (`eval`), not rested | 8 | 12.05 s | 9.42 tokens/s | 6.67 tokens/s | 64 |

The decode column is the mean rate per request times the number of requests. The end-to-end column divides all output tokens by the wall time, so it includes the 25-token prompts, which are 44% of the tokens processed in this test.

Decode throughput for eight requests is about 20 tokens/s, and the end-to-end rate is 14.0 to 14.6. The two `eval7` and `eval9` builds are not distinguishable, since their ranges overlap. The current build also runs cooler: the CPU limit stayed between 85 and 100 through each round, whereas earlier builds ended between 33 and 64.

Rest matters as much as the build. The same benchmark started the moment the limit read 100, without the extra rest, gave 13.1 to 14.7 tokens/s decode (`eval4`), and direct runs on a warm machine fell to 10.6. The table therefore describes a rested machine, and a server under continuous load will run slower.

### Direct decode runs

`tv-run --batch 8` decodes eight sequences in lockstep after the prompt, with no frontend. From a rested start these runs gave 17.26 and 17.49 tokens/s in total (248 tokens in 14.4 and 14.2 s) with the 4-bit expert cache and float block scales, before the integer block scales were added. Earlier builds ranged from 10.9 to 14.7.

Three alternatives were measured and rejected. Fewer or more threads than eight are slower (4, 6, 12 and 16 were tried). Two concurrent streams give the same rate as one on the CPU, and four are slower. Fusing products that share an input into one parallel region gave no gain.

The Radeon makes the engine slower. With the faster CPU kernels, dense projections on the Radeon in two streams gave 8.38 tokens/s, and the device chain with all experts on the CPU started at 1.0 s per step, twice the CPU-only step, and then slowed to between 7 and 16 s per step as both devices throttled. That run also left the CPU speed limit at 20 for more than an hour.

### What limits the speed

Heat limits sustained speed. macOS cuts the CPU speed limit to between 20 and 64 under continued full load, and the rates follow it. The current kernels do less work per token, so a 20 s round now ends with the limit at 85 to 100, but a machine that is already warm starts lower and stays lower.

The work per token sets the ceiling. One token needs about 3.3 billion multiply-adds, the dense kernel reaches about 165 billion per second on eight cores, and the experts are limited by memory bandwidth. The prompt phase already runs at that rate, which is why the end-to-end figure trails the decode figure: 200 prompt tokens take about 6 s whatever else improves. The decode phase runs at about two thirds of it, because a step is several hundred short parallel regions and a profile showed the threads busy about 73% of the time.

Three measurements shaped the kernels and may help other Telluda users:

| Finding | Measurement |
|---|---|
| Short per-thread loops are far faster than long ones | 50 G weights/s with 256 threads per row and a shared-memory reduction, against 1.5 to 3 with one thread per row |
| The Radeon drops into an idle clock state within milliseconds | the same kernel takes 2.3 ms back to back, 5.5 ms after a 2 ms pause and 15.3 ms after a 10 ms pause |
| `cuModuleLoad` binds every kernel to the first heap | kernels on a second heap returned zeros until the module was loaded with `telludaLazyModuleLoad` |

`TELLUDA_KEEPALIVE=20000` removes most of the idle-clock penalty and helps a single stream. It is off by default, because two streams keep the Radeon busy and the keep-alive's heat then costs more than it gains (6.66 against 9.42 tokens/s in two otherwise equal runs).

## Quick start

```sh
engine/setup.sh                      # fetch vLLM 0.35.0, build vllm-rs, the engine and the PTX kernels
PORT=8000 engine/serve.sh            # CPU only, the recommended default

curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Define effective stress in one sentence."}],
  "max_tokens": 64}'
```

The first build of `vllm-rs` takes about 20 minutes. The frontend needs the tokenizer files, which the GGUF repository does not carry. Download `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from the `tokenizer-compat` folder of `Qwen/Qwen4-35B-A3B` on Hugging Face, together with `config.json` and `generation_config.json` from its root, into `~/models/qwen4-35b/tokenizer`, or point `QWEN_TOKENIZER` at another folder.

The GPU configuration needs a Telluda checkout with its clang toolchain (`TELLUDA_DIR`, default `~/ENV5/telluda`).

```sh
GPU=experts:80+chain SEQS=8 engine/serve.sh                 # experts and the device chain on the Radeon
python3 engine/bench.py bench/vllm/new --gpu experts:80+chain --parallel 1 4 8
```

The executor can be tested without the frontend. `--expect` makes the run fail on the first token that differs.

```sh
engine/qwen4/target/release/tv-run "$QWEN_MODEL" --threads 8 --n 18 \
  --tokens 248045,846,198,814,20139,16665,57616,321,9827,89480,5834,579,799,31350,9826,364,449,14246,5286,13,248046,198,248045,74455,198 \
  --expect 248068,760,1156,369,9859,364,449,15673,314,16665,57616,321,9827,89480,5834,579,799,31350
```

## Options

`engine/serve.sh` reads these variables and passes extra arguments to the engine.

| Variable | Default | Meaning |
|---|---|---|
| `QWEN_MODEL` | the UD-IQ3_XXS file under `~/models/qwen4-35b` | first GGUF shard |
| `QWEN_TOKENIZER` | `~/models/qwen4-35b/tokenizer` | folder with the tokenizer files |
| `PORT`, `BIND` | 8000, 127.0.0.1 | address of the OpenAI-compatible server |
| `T` | 8 | CPU threads |
| `SEQS`, `STREAMS` | 4, 2 | sequences per step and concurrent streams |
| `GPU` | `none` | `dense`, `chain`, `experts:N`, `experts:N+dense` or `experts:N+chain` |
| `EXPERT_USAGE` | `engine/expert_usage_iq3.txt` | router counts that choose the experts for the Radeon |
| `TELLUDA_KEEPALIVE` | unset | iterations of Telluda's keep-alive kernel |
| `TELLUDA_EXPERT_CACHE_GB` | 12 | RAM for experts repacked to 4-bit codes, 0 to disable |
| `TELLUDA_DENSE_CACHE` | on | set to 0 to stop holding the dense weights as bytes with integer scales |
| `TELLUDA_COL_CHUNK` | 32 | columns per pass of a wide product |
| `TELLUDA_F32` | unset | set to 1 for exact single-precision products instead of the integer kernels |

`tv-run` accepts the same GPU plans and adds `--batch`, `--streams`, `--prompt-only --usage-out FILE` for a calibration run, and `TELLUDA_PROFILE=1` for a per-part profile. `tv-kbench` times the CPU kernel of each weight format.

## Repository layout

| Path | Content |
|---|---|
| `engine/qwen4/src/gguf.rs` | GGUF v3 reader with memory-mapped split files |
| `engine/qwen4/src/quant.rs`, `simd.rs` | decoders for F32, F16, BF16, Q8_0, Q4_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS, the row-parallel product, the integer kernels, the dense byte cache and the 4-bit expert repack |
| `engine/qwen4/src/tables.rs` | IQ3 and IQ4 codebooks, generated from ggml's header by `tools/gen_tables.py` because they define the file format |
| `engine/qwen4/src/model.rs` | Qwen4 forward pass: host path, device chain, streams, expert placement and balancing |
| `engine/qwen4/src/gpu.rs`, `kernels/qwen4.cu` | Telluda backend through the CUDA driver API, and nine CUDA kernels |
| `engine/core/src/engine.rs`, `sampler.rs` | request queue, continuous batching, stop rules, logprobs and sampling |
| `engine/core/src/io.rs` | ZeroMQ loop, adapted from vLLM's `mock-engine` (Apache-2.0) |
| `engine/setup.sh`, `serve.sh`, `bench.py` | build, launch and benchmark scripts |
| `engine/README.md` | development notes with the measurements in the order they were taken |
| `engine/vendor/` | vLLM 0.35.0 source, fetched by `setup.sh` and not committed |
| `bench/`, `llm/`, `assets/` | the earlier llama.cpp build and its benchmarks |

## Limits

- **Context of 2,048 tokens.** The full-attention layers attend densely. The reference selects at most `indexer.top_k` = 2,048 cached cells per query, which is every cell up to that length, so the sparse indexer is not implemented and longer requests are rejected.
- **One model file tested.** Only the UD-IQ3_XXS file was run. The IQ2 file needs an IQ2_XXS decoder, and loading it fails with a clear error until that exists.
- **Text only, no MTP.** The prediction block `blk.40` is not loaded, so there is no speculative decoding, and image inputs are not supported.
- **Engine features not implemented.** Structured outputs are ignored, and prompt logprobs, prefix caching and LoRA are not available. Stop strings work because the frontend applies them.
- **Prompts on the GPU path.** A prompt wider than eight columns runs on the host path, which is why the first token is slower with the device chain.
- **Approximate products by default.** The integer kernels deviate from the exact product by 3 to 8 parts per thousand. The 32 tokens of the test prompt did not change, but other prompts may differ at near-ties, and `TELLUDA_F32=1` restores the exact path.
- **Memory.** The expert cache takes up to 12 GB of RAM and the dense cache about 2.6 GB, beside the memory-mapped model file. On this 32 GB machine that pushed other applications into swap during the tests.
- **Rested figures.** The throughput tables describe rounds that start on a cooled machine. Continuous load is slower, and no long steady-state run was measured with the current build.
- **Evidence is narrow.** Correctness rests on 32 greedy tokens of one prompt and identical text across batched requests. The throughput table has one run per row and no repeat, on a machine whose speed changes with temperature.

## Earlier llama.cpp build

Before this engine the repository ran the same model with llama.cpp's `ggml-cuda` backend compiled to PTX and translated by Telluda. That build reached 7.72 decode tokens/s on the CPU and about 9.4 with 11 blocks on the Radeon for a single request, which is still faster than this engine's 6.6 tokens/s for one request. Its scripts and measurements remain in [`bench/`](bench/) and [`llm/`](llm/), with the comparison in [`bench/COMPARISON.md`](bench/COMPARISON.md) and [`bench/RESULTS.md`](bench/RESULTS.md), and its README is in the git history at commit `645c04b`.

## Acknowledgements

The serving frontend and the engine-core protocol are [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0), and the Qwen4 graph follows vLLM's `vllm/models/qwen4_exp`. The GGUF format and its quantization codebooks come from [ggml](https://github.com/ggml-org/ggml) (MIT), and llama.cpp's Qwen4 source served as the description of the GGUF tensor layout. [Telluda](https://github.com/Sompote/Telluda) runs the CUDA kernels on Metal.
