# TelludaLLM on vLLM

This repository serves **Qwen4-35B-A3B** with **vLLM** on a 2019 Intel MacBook Pro (32 GB of RAM, 8 GB AMD Radeon Pro 5500M). vLLM 0.35.0 does not install on an Intel Mac, because its engine needs PyTorch 2.14 with CUDA and the last PyTorch wheel for Intel macOS is 2.2.2. Its serving half is a separate Rust program, `vllm-rs`, which talks to the engine over ZeroMQ, so only the engine had to be replaced. The engine here is new Rust code that speaks vLLM's engine-core protocol, runs the model from its GGUF file, and launches CUDA kernels on the Radeon through [Telluda](https://github.com/Sompote/Telluda), which translates PTX to Metal. It contains no llama.cpp code and links no llama.cpp library.

[Architecture](#architecture) · [Results](#results) · [Quick start](#quick-start) · [Options](#options) · [Layout](#repository-layout) · [Limits](#limits) · [Earlier llama.cpp build](#earlier-llamacpp-build)

## Status

The engine reproduces the saved CPU reference for the first 18 greedy tokens and serves `/v1/completions` and `/v1/chat/completions` through the unmodified vLLM frontend. Eight concurrent requests decode at 9.4 tokens/s in total on the CPU alone and at 10.0 tokens/s with the Radeon, so a target of 12 tokens/s was not reached. The CPU-only configuration is the better default on this machine, because the Radeon adds 6% to batched decode and makes a single request slower. The [results](#results) give every number with its basis.

## Architecture

### Components

The system is two programs. `vllm-rs` owns everything a client sees, and the engine owns everything that touches weights.

```mermaid
flowchart TB
    client["Client<br/>OpenAI-compatible HTTP"]

    subgraph frontend["vllm-rs: vLLM 0.35.0 Rust frontend, unmodified"]
        http["HTTP server<br/>/v1/completions, /v1/chat/completions"]
        chat["Chat template and tokenizer<br/>stop strings, streaming, detokenizer"]
    end

    subgraph engine["vllm-telluda-engine: engine/core"]
        io["ZeroMQ loop<br/>requests, aborts, utility calls"]
        sched["Scheduler<br/>admission, continuous batching, stop rules"]
        sampler["Sampler<br/>temperature, top-k, top-p, penalties, logprobs"]
    end

    subgraph exec["telluda-qwen4: engine/qwen4"]
        gguf["GGUF reader<br/>memory-mapped split files"]
        fwd["Qwen4 forward pass<br/>batched over sequences, two concurrent streams"]
        cpu["CPU kernels<br/>AVX2 decoders for IQ3, Q8_0, Q6_K"]
        gpu["Telluda backend<br/>CUDA driver API, PTX kernels"]
    end

    telluda["Telluda<br/>PTX to Metal"]
    radeon["Radeon Pro 5500M<br/>two 3.5 GB heaps"]

    client --> http --> chat
    chat -- "token ids, sampling parameters<br/>ZeroMQ + MessagePack" --> io
    io --> sched --> fwd
    fwd --> sampler --> io
    io -- "new token ids, finish reason" --> chat
    gguf --> fwd
    fwd --> cpu
    fwd --> gpu --> telluda --> radeon
```

The boundary between the two programs is vLLM's own engine-core protocol, which carries token ids in and token ids out. The frontend therefore needs only the tokenizer files, and the engine never sees text. The engine registers with the frontend through the same handshake that vLLM's Python engine uses and reports its context length and batch limits there.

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

### One decode step

A layer alternates between dense work, which suits the Radeon, and expert work, which is split between the devices. With the device chain enabled, the dense products of a layer and the element-wise steps between them stay on the Radeon, and the host reads back only two small vectors per layer. Two streams run this sequence at the same time on half of the batch each, so that one uses the CPU while the other waits for the Radeon.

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

The sequence state stays on the host in every configuration: the token history, the convolution and recurrence state of the delta-net layers, and the key and value cache of the attention layers. The CPU-only path and the device chain therefore interoperate, and a prompt wider than eight columns runs on the host path before decoding continues on the chain.

### Where the weights live

The 5500M allows Metal buffers of at most 3.5 GB, so the GPU plan uses two Telluda heaps. The experts cannot all move to the Radeon, because they take 12.8 GB.

| Weights | Size on device | Placement with `GPU=experts:80+chain` |
|---|---:|---|
| Dense projections of all layers and the output head | about 2.75 GB | second heap, repacked to signed bytes with a scale per 16 values |
| 80 most selected experts of each of 24 layers | 3.26 GB | first heap, repacked to 32-bit words |
| Other experts of those layers, and all experts of 16 layers | about 10.4 GB in the file | CPU, read from the memory-mapped GGUF |
| Token embedding and n-gram table | about 11.8 GB in the file | CPU, a few rows per token |

The experts on the Radeon are chosen from router counts over a 556-token calibration text that does not contain the benchmark prompt. On that text the 76 most selected experts of a layer take 77% of the selections on average, against 28% for the first 76 by index. A running cost estimate then divides each layer's expert jobs between the devices. The 16 layers without GPU experts store them as IQ4_XS, Q4_K or IQ3_S in the gate and up projections, and the expert kernels cover only the IQ3_XXS and IQ3_S layout of the other 24.

## Results

### Correctness

The executor reproduces the saved CPU reference for the first 18 greedy tokens. The test feeds the 25 prompt tokens of `bench/mtp/ask.py` and compares the output with [`bench/checked/quant3/cpu-8-10-0.txt`](bench/checked/quant3/cpu-8-10-0.txt), tokenized with the model's own tokenizer. At step 18 the engine picks token 9826 over token 57616 with a logit margin of 0.248, whereas the reference picked 57616, and both runs then continue with the same words. The margins at the three steps before were 3.9 to 13.5, so this is a near-tie and not a structural error. A likely cause is that llama.cpp's CPU kernels quantize activations to 8 bits while this engine keeps them in single precision, but that explanation was not tested.

Every GPU configuration gives the same 18 tokens. On start the engine compares each kernel with the CPU on real weights and stops above a relative deviation of 1e-3, and the largest deviation seen was 3.9e-7. The device chain also returned the same tokens as the CPU path for all eight sequences of a batched run, and the AVX2 decoders give the same bits as the scalar decoders.

### Throughput through vLLM

`engine/bench.py` measured the full path with 32 output tokens per request and greedy decoding. Each run started at a macOS CPU speed limit of 100, and every request in a run returned the same text. The raw rows are in [`bench/vllm/eval`](bench/vllm/eval).

| Configuration | Requests | First token | Decode, total | End to end, total | CPU limit at end |
|---|---:|---:|---:|---:|---:|
| CPU only | 1 | 1.92 s | 4.59 tokens/s | 3.78 tokens/s | 100 |
| CPU only | 8 | 12.05 s | 9.42 tokens/s | 6.67 tokens/s | 64 |
| 80 experts per layer and device chain, two streams | 1 | 4.54 s | 3.20 tokens/s | 2.30 tokens/s | 100 |
| same | 4 | 10.41 s | 7.55 tokens/s | 4.79 tokens/s | 100 |
| same | 8 | 16.63 s | 9.98 tokens/s | 6.10 tokens/s | 100 |

The decode column is the mean rate per request times the number of requests. The end-to-end column divides all output tokens by the wall time, so it includes the 25-token prompts.

The Radeon does not pay for itself in this evaluation. With eight requests it decodes 6% faster than the CPU alone and is 9% slower end to end, because prompts wider than eight columns bypass the device chain and take 4.6 s longer to reach the first token. With one request the CPU alone is faster on every measure, since the chain issues many small GPU calls and with one column they are mostly overhead. The GPU runs left the CPU speed limit at 100 whereas the CPU-only run ended at 64, so the GPU path may hold its rate better over long runs, but that was not measured.

### What limits the speed

Heat limits sustained speed. In direct decode runs of eight sequences the CPU speed limit fell from 100 to between 20 and 45 within 30 s, and the totals dropped from 8.6 to 9.4 tokens/s in runs of 8 to 10 s to between 4.7 and 6.3 tokens/s in runs of 31 to 39 s. The Radeon heats the same chassis, so keeping it fully clocked lowers the sustained rate.

The work per token sets the ceiling. A rate of 12 tokens/s needs about 40 billion weights per second through a chain of layers in which each waits for the one before. The Radeon reaches about 100 billion multiply-adds per second on a large product with eight columns, but Telluda's own counter showed it busy for 26.3 s in a run whose prompt and decode took 42.4 s at 6.3 tokens/s. That counter includes the weight upload, so the share is an upper estimate, and it still shows that the Radeon is not idle capacity waiting to be used.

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

`tv-run` accepts the same GPU plans and adds `--batch`, `--streams`, `--prompt-only --usage-out FILE` for a calibration run, and `TELLUDA_PROFILE=1` for a per-part profile. `tv-kbench` times the CPU kernel of each weight format.

## Repository layout

| Path | Content |
|---|---|
| `engine/qwen4/src/gguf.rs` | GGUF v3 reader with memory-mapped split files |
| `engine/qwen4/src/quant.rs`, `simd.rs` | decoders for F32, F16, BF16, Q8_0, Q4_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS, the row-parallel product, and AVX2 decoders for the hot formats |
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
- **Evidence is narrow.** Correctness rests on 32 greedy tokens of one prompt and identical text across batched requests. The throughput table has one run per row and no repeat, on a machine whose speed changes with temperature.

## Earlier llama.cpp build

Before this engine the repository ran the same model with llama.cpp's `ggml-cuda` backend compiled to PTX and translated by Telluda. That build reached 7.72 decode tokens/s on the CPU and about 9.4 with 11 blocks on the Radeon for a single request, which is still faster than this engine's 4.59 tokens/s for one request. Its scripts and measurements remain in [`bench/`](bench/) and [`llm/`](llm/), with the comparison in [`bench/COMPARISON.md`](bench/COMPARISON.md) and [`bench/RESULTS.md`](bench/RESULTS.md), and its README is in the git history at commit `645c04b`.

## Acknowledgements

The serving frontend and the engine-core protocol are [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0), and the Qwen4 graph follows vLLM's `vllm/models/qwen4_exp`. The GGUF format and its quantization codebooks come from [ggml](https://github.com/ggml-org/ggml) (MIT), and llama.cpp's Qwen4 source served as the description of the GGUF tensor layout. [Telluda](https://github.com/Sompote/Telluda) runs the CUDA kernels on Metal.
