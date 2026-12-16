"""Benchmark the vLLM engine: the executor alone, then one and several requests through vLLM.

Each run waits for the macOS CPU speed limit to reach 100 and records the limit before and
after, because a throttled CPU makes the rates meaningless. Results append to a JSON lines file.

usage: python3 engine/bench.py OUTPUT_DIR [--tokens 32] [--parallel 1 2 4] [--gpu none] [--cooldown 300]
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import urllib.request

HERE = Path(__file__).resolve().parent
MODEL = os.environ.get("QWEN_MODEL", str(Path.home() / "models/qwen4-35b/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"))
PROMPT = ("<|im_start|>user\nExplain soil consolidation and Terzaghi's one-dimensional theory "
          "for an engineering student.<|im_end|>\n<|im_start|>assistant\n")
PROMPT_IDS = "248045,846,198,814,20139,16665,57616,321,9827,89480,5834,579,799,31350,9826,364,449,14246,5286,13,248046,198,248045,74455,198"


def cpu_limit():
    out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    found = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    return int(found.group(1)) if found else None


SETTLE = 0


def cooldown(seconds):
    """Waits for CPU limit 100, then `SETTLE` more seconds: the limit recovers before the chassis has cooled."""
    deadline = time.time() + seconds
    while time.time() < deadline and (cpu_limit() or 100) < 100:
        time.sleep(5)
    time.sleep(SETTLE)
    return cpu_limit()


def executor(args):
    cmd = [str(HERE / "qwen4/target/release/tv-run"), MODEL, "--threads", str(args.threads), "--n", str(args.tokens), "--tokens", PROMPT_IDS]
    before = cooldown(args.cooldown)
    err = subprocess.run(cmd, capture_output=True, text=True).stderr
    rates = re.findall(r"^(prompt|decode): .*\(([\d.]+) tokens/s\)", err, re.M)
    return {"run": "executor", "cpu_limit": [before, cpu_limit()], **{f"{k}_tokens_per_s": float(v) for k, v in rates}}


def stream(port, tokens):
    """Returns the arrival time of every streamed token relative to the request start."""
    body = {"model": "Qwen4-35B-A3B", "prompt": PROMPT, "max_tokens": tokens, "temperature": 0, "add_special_tokens": False, "stream": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, times, text = time.time(), [], ""
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            if not line.startswith(b"data: {"):
                continue
            choice = json.loads(line[6:])["choices"][0]
            if choice.get("text"):
                times.append(time.time() - start)
                text += choice["text"]
    return times, text


def served(args, parallel):
    before = cooldown(args.cooldown)
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
        results = [f.result() for f in [pool.submit(stream, args.port, args.tokens) for _ in range(parallel)]]
    wall = time.time() - start
    first = [t[0] for t, _ in results]
    decode = [(len(t) - 1) / (t[-1] - t[0]) for t, _ in results if len(t) > 1]
    return {
        "run": "vllm", "parallel": parallel, "cpu_limit": [before, cpu_limit()],
        "first_token_s": round(sum(first) / len(first), 2),
        "decode_tokens_per_s_per_request": round(sum(decode) / len(decode), 3),
        "output_tokens_per_s_total": round(parallel * args.tokens / wall, 3),
        "same_text": len({text for _, text in results}) == 1,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--parallel", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--gpu", default="none", help="none, head, dense or experts:N")
    ap.add_argument("--cooldown", type=int, default=300, help="Maximum wait in seconds for CPU limit 100 before each run")
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--skip-executor", action="store_true")
    ap.add_argument("--settle", type=int, default=0, help="Extra seconds of rest after the CPU limit returns to 100")
    ap.add_argument("--warm-round", action="store_true", help="Run one untimed round first so the expert cache is filled")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    SETTLE = args.settle

    def record(row):
        print(json.dumps(row), flush=True)
        with (args.output / "results.jsonl").open("a") as f:
            print(json.dumps(row), file=f)

    if args.gpu == "none" and not args.skip_executor:
        record(executor(args))
    env = dict(os.environ, PORT=str(args.port), GPU=args.gpu, T=str(args.threads), SEQS=str(max(args.parallel + [1])))
    with (args.output / "serve.log").open("w") as log:
        server = subprocess.Popen([str(HERE / "serve.sh")], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        stream(args.port, 4)  # warm the page cache and the kernels
        if args.warm_round:
            # A full untimed round fills the expert cache, as a server that has been running would have.
            with concurrent.futures.ThreadPoolExecutor(max(args.parallel)) as pool:
                list(pool.map(lambda _: stream(args.port, args.tokens), range(max(args.parallel))))
        for parallel in args.parallel:
            record({"gpu": args.gpu, **served(args, parallel)})
    finally:
        os.killpg(server.pid, signal.SIGTERM)
