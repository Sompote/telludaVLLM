//! vLLM engine core for macOS.
//!
//! The process registers with a vLLM frontend (`vllm-rs serve ... --data-parallel-size-local 0`)
//! over vLLM's ZeroMQ engine-core protocol and serves generation requests from a Qwen4 GGUF file.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use clap::Parser;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{Level, error, info};
use vllm_engine_core_client::EngineId;
use vllm_engine_core_client::mock_engine::{MockEngineConfig, MockEngineSockets, connect_to_frontend, default_ready_response};
use vllm_engine_core_client::protocol::dtype::ModelDtype;

mod engine;
mod io;
mod sampler;

#[derive(Debug, Clone, Parser)]
#[command(name = "vllm-telluda-engine", about = "vLLM engine core in Rust for Qwen4 GGUF weights on macOS")]
struct Opt {
    /// First shard of the GGUF model.
    #[arg(long, env = "QWEN_MODEL")]
    model: PathBuf,

    /// Frontend-owned ZMQ handshake address.
    #[arg(long, default_value = "tcp://127.0.0.1:29550")]
    handshake_address: String,

    /// Sequences decoded together in one step.
    #[arg(long, default_value_t = 4)]
    max_num_seqs: usize,

    /// Prompt plus output tokens per request. Defaults to the model's dense attention limit.
    #[arg(long)]
    max_model_len: Option<usize>,

    /// Tokens scheduled in one forward pass, prompt chunks included.
    #[arg(long, default_value_t = 256)]
    max_num_batched_tokens: usize,

    /// Concurrent streams per step. Two keep the GPU and the CPU busy at the same time.
    #[arg(long, default_value_t = 2)]
    streams: usize,

    /// CPU threads. Zero uses every core.
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Base seed for requests that do not set one.
    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// Seconds to wait for the frontend to accept the handshake.
    #[arg(long, default_value_t = 600)]
    connect_timeout: u64,

    /// Router counts from a calibration run (`tv-run --prompt-only --usage-out`). With
    /// `--gpu experts:N` the N most selected experts of each layer go to the GPU.
    #[arg(long, env = "EXPERT_USAGE")]
    expert_usage: Option<PathBuf>,

    /// Weights to run on the Metal GPU through Telluda: `none`, `dense`, `chain`, `experts:N`, `experts:N+dense` or `experts:N+chain`.
    #[arg(long, default_value = "none")]
    gpu: String,

    /// Telluda library, needed when `--gpu` is not `none`.
    #[arg(long, env = "TELLUDA_LIB")]
    telluda: Option<PathBuf>,

    /// PTX file built by `engine/qwen4/kernels/build.sh`.
    #[arg(long, env = "TELLUDA_PTX")]
    ptx: Option<PathBuf>,

    /// Skip repacking the experts at start. They are then repacked on first use.
    #[arg(long)]
    no_warm: bool,

    /// Log a line when a request is queued and when it finishes.
    #[arg(long)]
    log_requests: bool,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_max_level(Level::INFO).init();
    let opt = Opt::parse();
    if opt.threads > 0 {
        rayon_threads(opt.threads)?;
    }

    let started = std::time::Instant::now();
    let mut model = telluda_qwen4::Model::load(&opt.model).with_context(|| format!("loading {}", opt.model.display()))?;
    let plan = match opt.gpu.as_str() {
        "none" => None,
        text => Some(telluda_qwen4::GpuPlan::parse(text)?),
    };
    if let Some(path) = &opt.expert_usage {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        model.set_expert_usage(text.lines().map(|l| l.split_whitespace().map(|v| v.parse().unwrap_or(0)).collect()).collect())?;
    }
    if let Some(plan) = plan {
        let lib = opt.telluda.clone().ok_or_else(|| anyhow!("--gpu needs --telluda or TELLUDA_LIB"))?;
        let ptx = opt.ptx.clone().ok_or_else(|| anyhow!("--gpu needs --ptx or TELLUDA_PTX"))?;
        let gpu = telluda_qwen4::Gpu::open(&lib, &ptx)?;
        let device = gpu.device.clone();
        let (mib, deviation) = model.enable_gpu(gpu, plan)?;
        info!(device, weights_mib = format!("{mib:.0}"), max_relative_deviation = format!("{deviation:.2e}"), "Telluda kernels enabled");
    }
    if !opt.no_warm && opt.expert_usage.is_some() {
        let t = std::time::Instant::now();
        model.warm_expert_cache();
        info!(mib = format!("{:.0}", model.expert_cache_mib()), seconds = format!("{:.1}", t.elapsed().as_secs_f64()), "expert cache warmed");
    }
    let model = Arc::new(model);
    let max_model_len = opt.max_model_len.unwrap_or(model.hp.max_context).min(model.hp.max_context);
    info!(
        layers = model.hp.n_layer,
        vocabulary = model.hp.n_vocab,
        max_model_len,
        seconds = format!("{:.2}", started.elapsed().as_secs_f64()),
        "model loaded"
    );

    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().context("failed to build Tokio runtime")?;
    runtime.block_on(run(opt, model, max_model_len))
}

fn rayon_threads(n: usize) -> Result<()> {
    // The executor's thread pool is Rayon's global pool, sized through its environment variable.
    // SAFETY: no other thread exists yet.
    unsafe { std::env::set_var("RAYON_NUM_THREADS", n.to_string()) };
    Ok(())
}

async fn run(opt: Opt, model: Arc<telluda_qwen4::Model>, max_model_len: usize) -> Result<()> {
    let shutdown = CancellationToken::new();
    {
        let shutdown = shutdown.clone();
        tokio::spawn(async move {
            tokio::signal::ctrl_c().await.ok();
            info!("shutdown signal received");
            shutdown.cancel();
        });
    }

    let mut ready = default_ready_response();
    ready.max_model_len = max_model_len as u64;
    ready.max_num_seqs = opt.max_num_seqs as u64;
    ready.max_num_batched_tokens = opt.max_num_batched_tokens as u64;
    ready.dtype = ModelDtype::Float32;
    ready.vllm_version = "0.35.0".to_string();
    ready.instance_id = format!("telluda-{}", std::process::id());
    ready.supports_prompt_logprobs = false;
    let config = MockEngineConfig { ready_response: ready, connect_timeout: Duration::from_secs(opt.connect_timeout), ..Default::default() };

    let engine_id = EngineId::from_engine_index(0);
    let MockEngineSockets { data_sockets, .. } = connect_to_frontend(&opt.handshake_address, engine_id, config)
        .await
        .with_context(|| format!("failed to register with the frontend at {}", opt.handshake_address))?;
    info!(address = opt.handshake_address, "registered with the vLLM frontend");

    let (input_tx, input_rx) = mpsc::unbounded_channel();
    let (output_tx, output_rx) = mpsc::channel(64);
    let limits = engine::Limits {
        max_num_seqs: opt.max_num_seqs.max(1),
        max_model_len,
        max_num_batched_tokens: opt.max_num_batched_tokens.max(1),
        streams: opt.streams.max(1),
        seed: opt.seed,
        log_requests: opt.log_requests,
    };
    let core = engine::Engine::new(0, model, limits);
    let mut io_loop = tokio::spawn(io::run_io_loop(data_sockets, input_tx, output_rx, shutdown.clone()));
    // The forward pass blocks for a long time, so the engine owns a plain thread.
    let mut engine_loop = tokio::task::spawn_blocking(move || engine::run_engine_thread(core, input_rx, output_tx));

    tokio::select! {
        biased;
        _ = shutdown.cancelled() => {
            io_loop.abort();
            Ok(())
        }
        result = &mut io_loop => {
            error!("IO loop exited");
            result.map_err(|e| anyhow!("IO task failed: {e}"))?
        }
        result = &mut engine_loop => {
            error!("engine loop exited");
            io_loop.abort();
            result.map_err(|e| anyhow!("engine thread failed: {e}"))?
        }
    }
}
