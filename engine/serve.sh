#!/bin/zsh
# Serve Qwen4 with vLLM on macOS: vLLM's Rust frontend plus the Telluda engine core.
#
#   QWEN_MODEL      first GGUF shard        (default: the UD-IQ3_XXS file under ~/models/qwen4-35b)
#   QWEN_TOKENIZER  folder with tokenizer.json, chat_template.jinja and config.json
#   PORT, BIND      OpenAI-compatible port and address (default 8000 on 127.0.0.1)
#   T               CPU threads             (default 8)
#   GPU             none, dense, chain, experts:N, experts:N+dense or experts:N+chain (default none)
#                   experts:N puts the N busiest experts of each layer on the Radeon, chosen from
#                   EXPERT_USAGE (default engine/expert_usage_iq3.txt)
#   SEQS, STREAMS   sequences per step and concurrent streams (default 4 and 2)
# Extra arguments go to the engine, for example --log-requests.
here=${0:A:h}
M=${QWEN_MODEL:-$HOME/models/qwen4-35b/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
TOK=${QWEN_TOKENIZER:-$HOME/models/qwen4-35b/tokenizer}
PORT=${PORT:-8000}; HS=${HANDSHAKE_PORT:-29550}
FRONT=$here/vendor/vllm-0.35.0/rust/target/release/vllm-rs
ENGINE=$here/core/target/release/vllm-telluda-engine
for f in $FRONT $ENGINE; do
  [[ -x $f ]] || { print -u2 "Missing $f: run engine/setup.sh"; exit 1 }
done
[[ -f $TOK/tokenizer.json ]] || { print -u2 "Missing $TOK/tokenizer.json: see engine/README.md"; exit 1 }

gpu=(--gpu ${GPU:-none})
if [[ ${GPU:-none} != none ]]; then
  T_DIR=${TELLUDA_DIR:-$HOME/ENV5/telluda}
  export TELLUDA_HEAP_MB=${TELLUDA_HEAP_MB:-3500} TELLUDA_DEVICE=${TELLUDA_DEVICE:-amd}
  if [[ $GPU == experts:*+* ]]; then
    # Experts and dense weights together need two heaps: experts in the first, dense in the second.
    export TELLUDA_POOLS=${TELLUDA_POOLS:-vram:3400} TELLUDA_STAGING=1 TELLUDA_HEAP=private TELLUDA_ROUTE=gpu
  fi
  # TELLUDA_KEEPALIVE=20000 keeps the Radeon out of its idle clock state. It helps a single
  # stream and costs heat, so it is off unless set: two streams keep the Radeon busy anyway.
  gpu+=(--telluda ${TELLUDA_LIB:-$T_DIR/target/release/libtelluda.dylib} --ptx ${TELLUDA_PTX:-$here/qwen4/kernels/qwen4.ptx})
  usage=${EXPERT_USAGE:-$here/expert_usage_iq3.txt}
  [[ $GPU == experts:* && -f $usage ]] && gpu+=(--expert-usage $usage)
fi

$FRONT serve $TOK --served-model-name ${MODEL_NAME:-Qwen4-35B-A3B} --host ${BIND:-127.0.0.1} --port $PORT \
  --data-parallel-size 1 --data-parallel-size-local 0 --handshake-port $HS &
front=$!
trap "kill $front 2>/dev/null" EXIT INT TERM
$ENGINE --model "$M" --handshake-address tcp://127.0.0.1:$HS --threads ${T:-8} --max-num-seqs ${SEQS:-4} --streams ${STREAMS:-2} "${gpu[@]}" "$@"
