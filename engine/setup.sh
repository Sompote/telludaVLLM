#!/bin/zsh
# Fetch vLLM 0.35.0, build its Rust frontend for macOS and build the Telluda engine core.
# usage: engine/setup.sh            (TELLUDA_DIR selects the Telluda checkout, default ~/ENV5/telluda)
set -e
here=${0:A:h}
V=$here/vendor/vllm-0.35.0
if [[ ! -f $V/rust/Cargo.toml ]]; then
  mkdir -p $here/vendor
  url=$(curl -s https://pypi.org/pypi/vllm/0.35.0/json | python3 -c "import json,sys; print([f['url'] for f in json.load(sys.stdin)['urls'] if f['filename'].endswith('.tar.gz')][0])")
  print "Downloading the vLLM 0.35.0 source release"
  curl -sL "$url" | tar xz -C $here/vendor
fi
# vLLM pins its Rust toolchain in rust-toolchain.toml. The first build takes about 20 minutes.
(cd $V/rust && cargo build --release -p vllm-cmd)
(cd $here/qwen4 && cargo build --release)
(cd $here/core && cargo build --release)
$here/qwen4/kernels/build.sh || print -u2 "PTX kernels not built: the engine still runs on the CPU"
print "Frontend: $V/rust/target/release/vllm-rs"
print "Engine:   $here/core/target/release/vllm-telluda-engine"
