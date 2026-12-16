//! Qwen4-35B-A3B forward pass on GGUF weights.
//!
//! The graph follows vLLM's `vllm/models/qwen4_exp` and the GGUF tensor layout: four
//! hyper-connection residual streams, gated delta-net token mixers with one gated full
//! attention layer in every four, a routed mixture of experts with a shared expert, and
//! n-gram per-layer embeddings (PLE) injected before the PLE layer.
//!
//! Full-attention layers attend densely. The reference selects at most `indexer.top_k`
//! cached cells per query, which is every cell while the sequence is no longer than that
//! budget, so `max_context` is capped at `indexer.top_k` and the sparse indexer is not run.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::gguf::{Gguf, Tensor, Ty};
use crate::gpu::{self, Arg, CuPtr, DevExperts, DevWeight, Gpu, PoolGrids};
use crate::quant::{self, dequant_row, dot, rows};

#[derive(Debug, Clone)]
pub struct Hparams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub hc: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub ssm_d_conv: usize,
    pub ssm_d_state: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub recurrent: Vec<bool>,
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos: u64,
    pub ple_head_dim: usize,
    pub ple_multipliers: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    pub ple_layers: Vec<usize>,
    pub eos_token: u32,
    pub max_context: usize,
}

struct Hc {
    norm: Vec<f32>,
    down: Tensor,
    up: Tensor,
    n_lo: usize,
}

enum Mixer {
    Linear { qkv_gate: Tensor, conv: Vec<f32>, dt: Vec<f32>, a: Vec<f32>, beta_alpha: Tensor, norm: Vec<f32>, out: Tensor },
    Attn { q: Tensor, k: Tensor, v: Tensor, o: Tensor, q_norm: Vec<f32>, k_norm: Vec<f32> },
}

struct Ffn {
    gate_inp: Tensor,
    gate_exps: Tensor,
    up_exps: Tensor,
    down_exps: Tensor,
    gate_inp_shexp: Vec<f32>,
    gate_shexp: Tensor,
    up_shexp: Tensor,
    down_shexp: Tensor,
}

struct Ple {
    key: Tensor,
    value: Tensor,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

struct Layer {
    hc_attn: Hc,
    hc_ffn: Hc,
    mixer: Mixer,
    ffn: Ffn,
    ple: Option<Ple>,
}

pub struct Model {
    pub hp: Hparams,
    tok_embd: Tensor,
    ple_embd: Option<Tensor>,
    layers: Vec<Layer>,
    head: Hc,
    output: Tensor,
    gpu: Option<(Gpu, HashMap<usize, DevWeight>)>,
    gpu_experts: Option<(PoolGrids, Vec<Option<DevExperts>>)>,
    chain: Option<Chain>,
    /// Experts repacked to 4-bit codes on first use, keyed by weight and expert, within a byte budget.
    nib_cache: std::sync::RwLock<HashMap<(usize, usize), std::sync::Arc<quant::NibMat>>>,
    nib_bytes: std::sync::atomic::AtomicUsize,
    nib_budget: usize,
    /// Router selections per layer and expert since load, and an optional prior from a calibration run.
    usage: Vec<Vec<std::sync::atomic::AtomicU64>>,
    usage_prior: Option<Vec<Vec<u64>>>,
    _gguf: Gguf,
}

/// Which weights run on the GPU through Telluda.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuPlan {
    /// Routed experts of every supported layer placed on the device, so both devices share each layer.
    pub experts: usize,
    /// Also place the large dense projections: the delta-net and attention inputs and outputs and the output head.
    pub dense: bool,
    /// Place every dense projection and keep each layer's dense chain on the device, so the
    /// host only runs the recurrence, attention, routing and the experts without a device copy.
    pub chain: bool,
}

/// Device buffers of one engine stream in chain mode, each sized for `CHAIN_COLS` columns.
#[derive(Clone, Copy)]
struct ChainBufs {
    res: CuPtr,
    xn: CuPtr,
    gate: CuPtr,
    y: CuPtr,
    lo: CuPtr,
    mixed: CuPtr,
    proj: CuPtr,
    ba: CuPtr,
    kq: CuPtr,
    vq: CuPtr,
    core: CuPtr,
    cur: CuPtr,
    a: CuPtr,
    b: CuPtr,
    act: CuPtr,
    sh: CuPtr,
    routed: CuPtr,
    sgate: CuPtr,
    logits: CuPtr,
}

struct Chain {
    pool: usize,
    /// Norm weights of the attention-side and feed-forward-side mixer of every layer, then the head.
    gammas: Vec<[CuPtr; 2]>,
    head_gamma: CuPtr,
    free: std::sync::Mutex<Vec<ChainBufs>>,
}

/// Element-wise work up to this many floats runs on the calling thread.
const SMALL: usize = 1 << 18;

/// Columns one chain step can carry: the column limit of the dense kernel.
const CHAIN_COLS: usize = 8;

impl GpuPlan {
    /// Parses `dense`, `experts:N` or `experts:N+dense`.
    pub fn parse(text: &str) -> Result<Self> {
        let mut plan = GpuPlan::default();
        for part in text.split('+') {
            match part {
                "dense" | "head" => plan.dense = true,
                "chain" => {
                    plan.dense = true;
                    plan.chain = true;
                }
                other => match other.strip_prefix("experts:").and_then(|n| n.parse().ok()) {
                    Some(n) => plan.experts = n,
                    None => bail!("the GPU plan takes dense, chain, experts:N, experts:N+dense or experts:N+chain, got {text}"),
                },
            }
        }
        Ok(plan)
    }
}

enum LayerState {
    /// `conv` keeps the last `d_conv - 1` inputs per channel, oldest first.
    Linear { conv: Vec<f32>, s: Vec<f32> },
    /// Rotated keys and raw values of every cached position.
    Attn { k: Vec<f32>, v: Vec<f32> },
}

/// Everything one sequence carries between forward calls.
pub struct SeqState {
    pub tokens: Vec<u32>,
    layers: Vec<LayerState>,
    ple_hist: Vec<f32>,
}

/// Expert-stage counters: nanoseconds and jobs on each device, for the split profile.
pub static FFN_PROFILE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Running cost estimates of the expert stage in microseconds, stored as `f32` bits:
/// GPU fixed cost per call, GPU cost per job and CPU cost per job, then the GPU and CPU
/// costs of a dense product in nanoseconds per row and column.
static SPLIT_COST: [std::sync::atomic::AtomicU32; 5] = [const { std::sync::atomic::AtomicU32::new(0) }; 5];

fn cost(i: usize, initial: f32) -> f32 {
    let v = f32::from_bits(SPLIT_COST[i].load(std::sync::atomic::Ordering::Relaxed));
    if v > 0.0 { v } else { initial }
}

fn learn(i: usize, sample: f32, initial: f32) {
    let v = cost(i, initial) * 0.9 + sample * 0.1;
    SPLIT_COST[i].store(v.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// Fine-grained wall-time profile, keyed by a short label. Enabled by `TELLUDA_PROFILE=1`.
pub static PROFILE: std::sync::Mutex<std::collections::BTreeMap<&'static str, (u64, u64)>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

pub fn profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TELLUDA_PROFILE").is_some())
}

/// Adds the time since `t` to a profile label.
fn prof(label: &'static str, t: std::time::Instant) {
    if profiling() {
        let mut p = PROFILE.lock().unwrap();
        let e = p.entry(label).or_default();
        e.0 += t.elapsed().as_nanos() as u64;
        e.1 += 1;
    }
}

/// One sequence's share of an engine step.
pub struct BatchItem<'a> {
    pub state: &'a mut SeqState,
    pub tokens: &'a [u32],
    pub want_logits: bool,
}

/// Columns of one sequence inside a batch, and the position of its first new token.
#[derive(Clone, Copy)]
struct Span {
    start: usize,
    len: usize,
    pos0: usize,
}

/// Wall time per component, for the profile printed by `tv-run`.
#[derive(Default, Debug, Clone)]
pub struct Timing {
    pub hc: f64,
    pub linear: f64,
    pub attn: f64,
    pub ffn: f64,
    pub ple: f64,
    pub head: f64,
}

fn decode_all(t: &Tensor) -> Vec<f32> {
    let n_in = t.n_in();
    let mut out = vec![0.0f32; n_in * t.n_rows()];
    for (r, o) in out.chunks_exact_mut(n_in).enumerate() {
        dequant_row(t.ty, t.row(r), o);
    }
    out
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// `x / sqrt(mean(x^2) + eps)`, optionally scaled by a weight vector.
fn rms_norm(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter_mut().zip(w).for_each(|(v, g)| *v *= scale * g),
        None => x.iter_mut().for_each(|v| *v *= scale),
    }
}

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let arch = "qwen4exp";
        let key = |k: &str| format!("{arch}.{k}");
        let n_layer_all = g.u64(&key("block_count"))? as usize;
        let n_nextn = g.u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
        let n_layer = n_layer_all - n_nextn;
        let n_embd = g.u64(&key("embedding_length"))? as usize;
        let hc = g.u64(&key("hyper_connection.count"))? as usize;
        let recurrent: Vec<bool> = g.u64s(&key("attention.recurrent_layers"))?.iter().map(|&v| v != 0).collect();
        let ple_layers: Vec<usize> = g.u64s(&key("ple.layers")).unwrap_or_default().iter().map(|&v| v as usize).collect();
        let tok_embd = g.tensor("token_embd.weight")?;
        let top_k = g.u64(&key("attention.indexer.top_k")).unwrap_or(2048) as usize;
        let hp = Hparams {
            n_layer,
            n_embd,
            n_vocab: tok_embd.n_rows(),
            hc,
            n_head: g.u64(&key("attention.head_count"))? as usize,
            n_head_kv: g.u64(&key("attention.head_count_kv"))? as usize,
            head_dim: g.u64(&key("attention.key_length"))? as usize,
            eps: g.f64(&key("attention.layer_norm_rms_epsilon"))? as f32,
            n_expert: g.u64(&key("expert_count"))? as usize,
            n_expert_used: g.u64(&key("expert_used_count"))? as usize,
            n_ff_exp: g.u64(&key("expert_feed_forward_length"))? as usize,
            n_ff_shexp: g.u64(&key("expert_shared_feed_forward_length"))? as usize,
            ssm_d_conv: g.u64(&key("ssm.conv_kernel"))? as usize,
            ssm_d_state: g.u64(&key("ssm.state_size"))? as usize,
            ssm_k_heads: g.u64(&key("ssm.group_count"))? as usize,
            ssm_v_heads: g.u64(&key("ssm.time_step_rank"))? as usize,
            rope_dims: g.u64(&key("rope.dimension_count"))? as usize,
            rope_base: g.f64(&key("rope.freq_base"))? as f32,
            recurrent,
            ple_ngram: g.u64(&key("ple.ngram_size")).unwrap_or(0) as usize,
            ple_per_gram: g.u64(&key("ple.heads_per_ngram")).unwrap_or(0) as usize,
            ple_conv_kernel: g.u64(&key("ple.conv_kernel")).unwrap_or(0) as usize,
            ple_eos: g.u64(&key("ple.eos_token_id")).unwrap_or(0),
            ple_head_dim: g.u64(&key("embedding_length_per_layer_input")).unwrap_or(0) as usize,
            ple_multipliers: g.u64s(&key("ple.layer_multipliers")).unwrap_or_default(),
            ple_offsets: g.u64s(&key("ple.head_offsets")).unwrap_or_default(),
            ple_vocab: g.u64s(&key("ple.head_vocab_sizes")).unwrap_or_default(),
            ple_layers,
            eos_token: g.u64("tokenizer.ggml.eos_token_id")? as u32,
            max_context: top_k,
        };
        if hp.ssm_v_heads % hp.ssm_k_heads != 0 || hp.n_head % hp.n_head_kv != 0 {
            bail!("unsupported head layout");
        }

        let hc_load = |norm: &str, down: &[&str], up: &str| -> Result<Hc> {
            let down_t = down.iter().find_map(|n| g.tensor(n).ok());
            let Some(down_t) = down_t else { bail!("missing tensor {}", down[0]) };
            let up_t = g.tensor(up)?;
            Ok(Hc { norm: g.tensor(norm)?.f32s()?, down: down_t, n_lo: up_t.n_in(), up: up_t })
        };

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let t = |s: &str| g.tensor(&format!("blk.{il}.{s}"));
            let n = |s: &str| format!("blk.{il}.{s}");
            let mixer = if hp.recurrent[il] {
                Mixer::Linear {
                    qkv_gate: t("attn_qkv_gate.weight")?,
                    conv: decode_all(&t("ssm_conv1d.weight")?),
                    dt: t("ssm_dt.bias")?.f32s()?,
                    a: t("ssm_a")?.f32s()?,
                    beta_alpha: t("ssm_beta_alpha.weight")?,
                    norm: t("ssm_norm.weight")?.f32s()?,
                    out: t("ssm_out.weight")?,
                }
            } else {
                Mixer::Attn {
                    q: t("attn_q.weight")?,
                    k: t("attn_k.weight")?,
                    v: t("attn_v.weight")?,
                    o: t("attn_output.weight")?,
                    q_norm: t("attn_q_norm.weight")?.f32s()?,
                    k_norm: t("attn_k_norm.weight")?.f32s()?,
                }
            };
            let ple = if hp.ple_layers.contains(&il) {
                Some(Ple {
                    key: t("ple_key.weight")?,
                    value: t("ple_value.weight")?,
                    norm_key: t("ple_norm_key.weight")?.f32s()?,
                    norm_query: t("ple_norm_query.weight")?.f32s()?,
                    norm_conv: t("ple_norm_conv.weight")?.f32s()?,
                    conv: decode_all(&t("ple_conv1d.weight")?),
                })
            } else {
                None
            };
            layers.push(Layer {
                hc_attn: hc_load(&n("hc_attn_norm.weight"), &[&n("hc_attn_down_inject.weight")], &n("hc_attn_up.weight"))?,
                hc_ffn: hc_load(&n("hc_ffn_norm.weight"), &[&n("hc_ffn_down_inject.weight")], &n("hc_ffn_up.weight"))?,
                mixer,
                ffn: Ffn {
                    gate_inp: t("ffn_gate_inp.weight")?,
                    gate_exps: t("ffn_gate_exps.weight")?,
                    up_exps: t("ffn_up_exps.weight")?,
                    down_exps: t("ffn_down_exps.weight")?,
                    gate_inp_shexp: t("ffn_gate_inp_shexp.weight")?.f32s()?,
                    gate_shexp: t("ffn_gate_shexp.weight")?,
                    up_shexp: t("ffn_up_shexp.weight")?,
                    down_shexp: t("ffn_down_shexp.weight")?,
                },
                ple,
            });
        }
        let head = hc_load("output_hc_norm.weight", &["output_hc_down.weight"], "output_hc_up.weight")?;
        let output = g.tensor("output.weight").or_else(|_| g.tensor("token_embd.weight"))?;
        let ple_embd = g.tensor("per_layer_token_embd.weight").ok();
        let n_expert_all = hp.n_expert;
        Ok(Model { hp, tok_embd, ple_embd, layers, head, output, gpu: None, gpu_experts: None, chain: None, nib_cache: Default::default(), nib_bytes: Default::default(), nib_budget: std::env::var("TELLUDA_EXPERT_CACHE_GB").ok().and_then(|v| v.parse::<f64>().ok()).map_or(12usize << 30, |g| (g * 1073741824.0) as usize), usage: (0..n_layer).map(|_| (0..n_expert_all).map(|_| std::sync::atomic::AtomicU64::new(0)).collect()).collect(), usage_prior: None, _gguf: g })
    }

    /// Matrix product. A weight with a device copy is shared by rows: the GPU takes the first
    /// rows and the CPU the rest at the same time, in the ratio of their measured speeds.
    fn mm(&self, w: &Tensor, row0: usize, n_rows: usize, xs: &[f32], n_cols: usize, out: &mut [f32]) {
        let dev = self.gpu.as_ref().and_then(|(gpu, dev)| dev.get(&w.key()).map(|d| (gpu, d)));
        let t_all = std::time::Instant::now();
        let Some((gpu, d)) = dev else {
            quant::matmul(w, row0, n_rows, xs, n_cols, out);
            prof(if n_rows * w.n_in() >= 8_000_000 { "mm cpu large" } else if w.n_rows() > n_rows { "mm cpu expert" } else { "mm cpu small" }, t_all);
            return;
        };
        // Costs in nanoseconds per row and column, learned from the previous calls.
        let (gc, cc) = (cost(3, 1.0), cost(4, 1.0));
        // The Radeon alone finishes a large product faster than the shared form, and it keeps the CPU cool.
        let share = if std::env::var_os("TELLUDA_ROW_SPLIT").is_some() { cc / (gc + cc) } else { 1.0 };
        let k = (((n_rows as f32 * share) as usize).div_ceil(64) * 64).min(n_rows);
        if k == 0 {
            quant::matmul(w, row0, n_rows, xs, n_cols, out);
            return;
        }
        if k == n_rows {
            gpu.matmul(d, row0, n_rows, xs, n_cols, out).expect("Telluda kernel launch failed");
            prof(if n_rows > 100_000 { "mm gpu head" } else if n_rows > 8192 { "mm gpu qkv_gate" } else { "mm gpu other" }, t_all);
            return;
        }
        let mut top = vec![0.0f32; k * n_cols];
        let mut rest = vec![0.0f32; (n_rows - k) * n_cols];
        std::thread::scope(|sc| {
            let handle = sc.spawn(|| {
                let t = std::time::Instant::now();
                gpu.matmul(d, row0, k, xs, n_cols, &mut top).expect("Telluda kernel launch failed");
                learn(3, t.elapsed().as_nanos() as f32 / (k * n_cols) as f32, 1.0);
            });
            if k < n_rows {
                let t = std::time::Instant::now();
                quant::matmul(w, row0 + k, n_rows - k, xs, n_cols, &mut rest);
                learn(4, t.elapsed().as_nanos() as f32 / ((n_rows - k) * n_cols) as f32, 1.0);
            }
            handle.join().expect("GPU thread panicked");
        });
        prof(if n_rows > 100_000 { "mm gpu head" } else if n_rows > 8192 { "mm gpu qkv_gate" } else { "mm gpu other" }, t_all);
        for c in 0..n_cols {
            out[c * n_rows..c * n_rows + k].copy_from_slice(&top[c * k..(c + 1) * k]);
            out[c * n_rows + k..(c + 1) * n_rows].copy_from_slice(&rest[c * (n_rows - k)..(c + 1) * (n_rows - k)]);
        }
    }

    /// Uploads the planned weights and checks the kernels against the CPU.
    /// Returns the megabytes placed on the device and the largest relative deviation seen.
    pub fn enable_gpu(&mut self, gpu: Gpu, plan: GpuPlan) -> Result<(f64, f32)> {
        let (mut mib, mut worst) = (0.0f64, 0.0f32);
        let mut dense = HashMap::new();
        if plan.dense {
            // Dense weights go to the second pool when Telluda has one, beside the experts in the first.
            let pool = if plan.experts > 0 && gpu.pools > 1 { 1 } else { 0 };
            let mut list: Vec<Tensor> = vec![self.output];
            for l in &self.layers {
                match &l.mixer {
                    Mixer::Linear { qkv_gate, out, .. } => list.extend([*qkv_gate, *out]),
                    Mixer::Attn { q, o, .. } => list.extend([*q, *o]),
                }
            }
            if plan.chain {
                list.extend([self.head.down, self.head.up]);
                for l in &self.layers {
                    list.extend([l.hc_attn.down, l.hc_attn.up, l.hc_ffn.down, l.hc_ffn.up, l.ffn.gate_shexp, l.ffn.up_shexp, l.ffn.down_shexp]);
                    match &l.mixer {
                        Mixer::Linear { beta_alpha, .. } => list.push(*beta_alpha),
                        Mixer::Attn { k, v, .. } => list.extend([*k, *v]),
                    }
                }
                if let Some(t) = list.iter().find(|t| !Gpu::supports(t.ty)) {
                    bail!("chain mode needs every dense projection as Q8_0 or Q6_K, found {:?}", t.ty);
                }
            }
            let mut checked = std::collections::HashSet::new();
            for t in list.into_iter().filter(|t| Gpu::supports(t.ty)) {
                let d = gpu.upload(&t, pool)?;
                mib += Gpu::packed_bytes(&t) as f64 / 1048576.0;
                // One comparison per weight format and shape is enough to catch a broken kernel.
                if checked.insert((format!("{:?}", t.ty), t.n_in())) {
                    let n = t.n_rows().min(4096);
                    let xs: Vec<f32> = (0..t.n_in() * 3).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
                    let mut a = vec![0.0f32; n * 3];
                    let mut b = vec![0.0f32; n * 3];
                    quant::matmul_exact(&t, 0, n, &xs, 3, &mut a);
                    gpu.matmul(&d, 0, n, &xs, 3, &mut b)?;
                    let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
                    let diff = a.iter().zip(&b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs())) / scale;
                    if !(diff < 1e-3) {
                        bail!("GPU and CPU disagree on {:?} rows of length {}: relative deviation {diff}", t.ty, t.n_in());
                    }
                    worst = worst.max(diff);
                }
                dense.insert(t.key(), d);
            }
        }
        let experts = if plan.experts > 0 {
            let (grids, dev, e_mib, e_worst) = self.upload_gpu_experts(&gpu, plan.experts)?;
            mib += e_mib;
            worst = worst.max(e_worst);
            Some((grids, dev))
        } else {
            None
        };
        if plan.chain {
            let pool = if plan.experts > 0 && gpu.pools > 1 { 1 } else { 0 };
            let hp = &self.hp;
            let (e, wide) = (hp.n_embd, hp.n_embd * hp.hc);
            let up = |v: &[f32]| -> Result<CuPtr> {
                let p = gpu.alloc_f32(pool, v.len())?;
                gpu.write_f32(p, v)?;
                Ok(p)
            };
            let gammas = self.layers.iter().map(|l| Ok([up(&l.hc_attn.norm)?, up(&l.hc_ffn.norm)?])).collect::<Result<Vec<_>>>()?;
            let head_gamma = up(&self.head.norm)?;
            let n_proj = self.layers.iter().map(|l| match &l.mixer {
                Mixer::Linear { qkv_gate, .. } => qkv_gate.n_rows(),
                Mixer::Attn { q, .. } => q.n_rows(),
            }).max().unwrap_or(0);
            let c = CHAIN_COLS;
            let mut free = Vec::new();
            for _ in 0..4 {
                let a = |n: usize| gpu.alloc_f32(pool, n * c);
                free.push(ChainBufs {
                    res: a(wide)?, xn: a(wide)?, gate: a(wide)?, y: a(512)?, lo: a(512)?, mixed: a(e)?, proj: a(n_proj)?, ba: a(256)?,
                    kq: a(e)?, vq: a(e)?, core: a(2 * e)?, cur: a(e)?, a: a(e)?, b: a(e)?, act: a(e)?, sh: a(e)?, routed: a(e)?, sgate: a(1)?,
                    logits: a(hp.n_vocab)?,
                });
            }
            self.chain = Some(Chain { pool, gammas, head_gamma, free: std::sync::Mutex::new(free) });
        }
        self.gpu = Some((gpu, dense));
        self.gpu_experts = experts;
        Ok((mib, worst))
    }

    /// Places the first `n` experts of every layer on the device and checks one layer against the CPU.
    #[allow(clippy::type_complexity)]
    fn upload_gpu_experts(&self, gpu: &Gpu, n: usize) -> Result<(PoolGrids, Vec<Option<DevExperts>>, f64, f32)> {
        let hp = &self.hp;
        let n = n.min(hp.n_expert);
        // With calibration counts the most selected experts go to the device, else the first ones.
        let pick = |il: usize| -> Vec<usize> {
            let mut order: Vec<usize> = (0..hp.n_expert).collect();
            if let Some(prior) = &self.usage_prior {
                order.sort_by(|&a, &b| prior[il][b].cmp(&prior[il][a]).then(a.cmp(&b)));
            }
            order.truncate(n);
            order
        };
        let grids = gpu.upload_grids()?;
        let mut dev = Vec::with_capacity(self.layers.len());
        // The kernels cover the IQ3_XXS gate and up with IQ3_S down layout. Other layers stay on the CPU.
        let mut on_gpu = Vec::new();
        for (il, l) in self.layers.iter().enumerate() {
            let f = &l.ffn;
            let ok = f.gate_exps.ty == Ty::Iq3Xxs && f.up_exps.ty == Ty::Iq3Xxs && f.down_exps.ty == Ty::Iq3S;
            dev.push(if ok { Some(gpu.upload_experts(&f.gate_exps, &f.up_exps, &f.down_exps, &pick(il), hp.n_expert, 0)?) } else { None });
            if ok {
                on_gpu.push(il);
            }
        }
        if on_gpu.is_empty() {
            bail!("no layer has experts in a format the GPU kernels cover");
        }
        // Check: two experts of the first and the last layer on two columns.
        let (e, nf) = (hp.n_embd, hp.n_ff_exp);
        let xs: Vec<f32> = (0..2 * e).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut worst = 0.0f32;
        for il in [on_gpu[0], *on_gpu.last().unwrap()] {
            let f = &self.layers[il].ffn;
            let jobs = [(0i32, 0i32), ((n - 1) as i32, 1i32)];
            let d = dev[il].as_ref().unwrap();
            let got = gpu.run_experts(d, &grids, &jobs, &xs)?;
            for (j, &(slot, col)) in jobs.iter().enumerate() {
                let ex = d.slot.iter().position(|&s| s == slot).unwrap();
                let x = &xs[col as usize * e..(col as usize + 1) * e];
                let (mut act, mut up, mut want) = (vec![0.0f32; nf], vec![0.0f32; nf], vec![0.0f32; e]);
                quant::matmul_exact(&f.gate_exps, ex * nf, nf, x, 1, &mut act);
                quant::matmul_exact(&f.up_exps, ex * nf, nf, x, 1, &mut up);
                act.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
                quant::matmul_exact(&f.down_exps, ex * e, e, &act, 1, &mut want);
                let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
                let diff = want.iter().zip(&got[j * e..(j + 1) * e]).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
                if !(diff < 1e-3) {
                    bail!("GPU and CPU disagree on expert {ex} of layer {il}: relative deviation {diff}");
                }
                worst = worst.max(diff);
            }
        }
        let mib = (on_gpu.len() * n * Gpu::expert_bytes(e, nf)) as f64 / 1048576.0;
        Ok((grids, dev, mib, worst))
    }

    /// The 4-bit repack of one expert's rows, built on first use while the cache budget lasts.
    fn nib(&self, w: &Tensor, ex: usize, rows: usize) -> Option<std::sync::Arc<quant::NibMat>> {
        if !quant::NibMat::supports(w.ty) || self.nib_budget == 0 {
            return None;
        }
        let key = (w.key(), ex);
        if let Some(m) = self.nib_cache.read().unwrap().get(&key) {
            return Some(m.clone());
        }
        use std::sync::atomic::Ordering::Relaxed;
        if self.nib_bytes.load(Relaxed) >= self.nib_budget {
            return None;
        }
        let m = std::sync::Arc::new(quant::NibMat::build(w, ex * rows, rows)?);
        self.nib_bytes.fetch_add(m.bytes(), Relaxed);
        self.nib_cache.write().unwrap().insert(key, m.clone());
        Some(m)
    }

    /// Fills the 4-bit expert cache before the first request, in parallel. With router counts
    /// from an earlier run (`set_expert_usage`) it takes the experts that run selected, most
    /// used first, as a server that has been running would hold. Without counts it takes all
    /// experts in layer order until the budget is reached.
    pub fn warm_expert_cache(&self) {
        let (nf, e) = (self.hp.n_ff_exp, self.hp.n_embd);
        let mut list: Vec<(u64, Tensor, usize, usize)> = Vec::new();
        for (il, l) in self.layers.iter().enumerate() {
            for ex in 0..self.hp.n_expert {
                let count = match &self.usage_prior {
                    Some(prior) if prior[il][ex] == 0 => continue,
                    Some(prior) => prior[il][ex],
                    None => 1,
                };
                for (t, rows) in [(l.ffn.gate_exps, nf), (l.ffn.up_exps, nf), (l.ffn.down_exps, e)] {
                    if quant::NibMat::supports(t.ty) {
                        list.push((count, t, ex, rows));
                    }
                }
            }
        }
        list.sort_by(|a, b| b.0.cmp(&a.0));
        list.par_iter().for_each(|(_, t, ex, rows)| {
            self.nib(t, *ex, *rows);
        });
    }

    /// Megabytes of experts held in the 4-bit cache.
    pub fn expert_cache_mib(&self) -> f64 {
        self.nib_bytes.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1048576.0
    }

    /// Router selection counts per layer and expert since the model was loaded.
    pub fn expert_usage(&self) -> Vec<Vec<u64>> {
        self.usage.iter().map(|l| l.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect()).collect()
    }

    /// Counts from a calibration run, used to choose which experts go to the GPU.
    pub fn set_expert_usage(&mut self, counts: Vec<Vec<u64>>) -> Result<()> {
        if counts.len() != self.layers.len() || counts.iter().any(|l| l.len() != self.hp.n_expert) {
            bail!("expert usage must hold {} layers of {} counts", self.layers.len(), self.hp.n_expert);
        }
        self.usage_prior = Some(counts);
        Ok(())
    }

    /// Largest difference between the AVX2 and the scalar decoders on rows of each weight format.
    pub fn check_decoders(&self) -> f32 {
        let l = &self.layers[0];
        [l.ffn.gate_exps, l.ffn.down_exps, l.hc_attn.down, self.output].iter().fold(0.0f32, |m, t| m.max(quant::decoder_deviation(t, 64)))
    }

    pub fn new_state(&self) -> SeqState {
        let hp = &self.hp;
        let conv_ch = hp.ssm_d_state * (2 * hp.ssm_k_heads + hp.ssm_v_heads);
        let layers = self
            .layers
            .iter()
            .map(|l| match l.mixer {
                Mixer::Linear { .. } => LayerState::Linear {
                    conv: vec![0.0; conv_ch * (hp.ssm_d_conv - 1)],
                    s: vec![0.0; hp.ssm_v_heads * hp.ssm_d_state * hp.ssm_d_state],
                },
                Mixer::Attn { .. } => LayerState::Attn { k: Vec::new(), v: Vec::new() },
            })
            .collect();
        let hist = hp.ple_conv_kernel.saturating_sub(1) * hp.ple_ngram;
        SeqState { tokens: Vec::new(), layers, ple_hist: vec![0.0; hist * hp.hc * hp.n_embd] }
    }

    /// Hyper-connection mixer: returns the mixed stream `[T, n_embd]` and, when the weight
    /// carries inject rows, the scatter logits `[T, hc]`.
    fn hc_mix(&self, res: &[f32], m: &Hc, t_n: usize) -> (Vec<f32>, Vec<f32>) {
        let hp = &self.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let wide = e * hc;
        let t_el = std::time::Instant::now();
        let mut xn = res.to_vec();
        // A decode step is too small to be worth waking the thread pool for.
        let norm_one = |(i, x): (usize, &mut [f32])| {
            let s = i % hc;
            rms_norm(x, Some(&m.norm[s * e..(s + 1) * e]), hp.eps);
        };
        if xn.len() <= SMALL {
            xn.chunks_exact_mut(e).enumerate().for_each(norm_one);
        } else {
            xn.par_chunks_exact_mut(e).enumerate().for_each(norm_one);
        }
        prof("hc norm", t_el);
        let n_down = m.down.n_rows();
        let n_inj = n_down - m.n_lo;
        let mut lo_inj = vec![0.0f32; n_down * t_n];
        self.mm(&m.down, 0, n_down, &xn, t_n, &mut lo_inj);
        let inv = 1.0 / hc as f32;
        let mut lo = vec![0.0f32; m.n_lo * t_n];
        let mut inject = vec![0.0f32; n_inj * t_n];
        for t in 0..t_n {
            let row = &lo_inj[t * n_down..(t + 1) * n_down];
            for (o, v) in lo[t * m.n_lo..(t + 1) * m.n_lo].iter_mut().zip(row) {
                *o = silu(v * inv);
            }
            for (o, v) in inject[t * n_inj..(t + 1) * n_inj].iter_mut().zip(&row[m.n_lo..]) {
                *o = v * inv;
            }
        }
        let mut gate = vec![0.0f32; wide * t_n];
        self.mm(&m.up, 0, wide, &lo, t_n, &mut gate);
        let t_el = std::time::Instant::now();
        let mut mixed = vec![0.0f32; e * t_n];
        mixed.par_chunks_exact_mut(e).enumerate().for_each(|(t, out)| {
            let x = &xn[t * wide..(t + 1) * wide];
            let g = &gate[t * wide..(t + 1) * wide];
            for s in 0..hc {
                for i in 0..e {
                    out[i] += x[s * e + i] * sigmoid(g[s * e + i]);
                }
            }
            out.iter_mut().for_each(|v| *v *= inv);
        });
        prof("hc gated mean", t_el);
        (mixed, inject)
    }

    /// `res[s] += block_out * 2 * sigmoid(inject[s])` for every stream.
    fn hc_combine(&self, res: &mut [f32], block: &[f32], inject: &[f32]) {
        let (e, hc) = (self.hp.n_embd, self.hp.hc);
        let one = |(t, r): (usize, &mut [f32])| {
            let b = &block[t * e..(t + 1) * e];
            for s in 0..hc {
                let w = 2.0 * sigmoid(inject[t * hc + s]);
                for (o, v) in r[s * e..(s + 1) * e].iter_mut().zip(b) {
                    *o += v * w;
                }
            }
        };
        if res.len() <= SMALL {
            res.chunks_exact_mut(e * hc).enumerate().for_each(one);
        } else {
            res.par_chunks_exact_mut(e * hc).enumerate().for_each(one);
        }
    }

    /// Rotates the first `rope_dims` channels as pairs `(i, i + rope_dims / 2)`.
    /// Text tokens carry one position on every M-RoPE axis, so the sections collapse.
    fn rope(&self, x: &mut [f32], pos: usize) {
        let n = self.hp.rope_dims;
        let half = n / 2;
        let theta_scale = self.hp.rope_base.powf(-2.0 / n as f32);
        let mut theta = pos as f32;
        for i in 0..half {
            let (c, s) = (theta.cos(), theta.sin());
            let (x0, x1) = (x[i], x[i + half]);
            x[i] = x0 * c - x1 * s;
            x[i + half] = x0 * s + x1 * c;
            theta *= theta_scale;
        }
    }

    /// Gated delta-net mixer. The projections run over every column of the batch at once.
    /// The convolution and the recurrence then advance each sequence through its own state.
    fn linear_attn(&self, il: usize, cur: &[f32], spans: &[Span], states: &mut [&mut SeqState]) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Linear { qkv_gate, beta_alpha, out, .. } = &self.layers[il].mixer else { unreachable!() };
        let t_all = cur.len() / hp.n_embd;
        let (n_all, vh) = (qkv_gate.n_rows(), hp.ssm_v_heads);
        let mut qkvz_all = vec![0.0f32; n_all * t_all];
        self.mm(qkv_gate, 0, n_all, cur, t_all, &mut qkvz_all);
        let mut ba_all = vec![0.0f32; 2 * vh * t_all];
        self.mm(beta_alpha, 0, 2 * vh, cur, t_all, &mut ba_all);
        let core = self.linear_core(il, &qkvz_all, &ba_all, spans, states);
        let mut y = vec![0.0f32; hp.n_embd * t_all];
        self.mm(out, 0, hp.n_embd, &core, t_all, &mut y);
        y
    }

    /// Convolution, delta-net recurrence and gated norm of one layer, from the projections
    /// `qkvz_all` and `ba_all` to the input of the output projection.
    fn linear_core(&self, il: usize, qkvz_all: &[f32], ba_all: &[f32], spans: &[Span], states: &mut [&mut SeqState]) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Linear { qkv_gate, conv, dt, a, norm, .. } = &self.layers[il].mixer else { unreachable!() };
        let (sd, kh, vh) = (hp.ssm_d_state, hp.ssm_k_heads, hp.ssm_v_heads);
        let n_z = sd * vh;
        let n_all = qkv_gate.n_rows();
        let t_all = qkvz_all.len() / n_all;
        let n_qkv = n_all - n_z;
        let kc = hp.ssm_d_conv;
        let mut core = vec![0.0f32; n_z * t_all];

        let t_rec = std::time::Instant::now();
        // Sequences are independent, so each advances on its own core. Heads split further when cores are free.
        let per_seq: Vec<(usize, usize, Vec<Vec<f32>>)> = spans.par_iter().zip(states.par_iter_mut()).map(|(span, st)| {
            let t_n = span.len;
            let qkvz = &qkvz_all[span.start * n_all..(span.start + t_n) * n_all];
            let ba = &ba_all[span.start * 2 * vh..(span.start + t_n) * 2 * vh];
            let LayerState::Linear { conv: conv_st, s: state } = &mut st.layers[il] else { unreachable!() };

            // Causal depthwise convolution over [history | new tokens], then SiLU.
            let mut qkv = vec![0.0f32; n_qkv * t_n];
            for t in 0..t_n {
                let x = &qkvz[t * n_all..t * n_all + n_qkv];
                let o = &mut qkv[t * n_qkv..(t + 1) * n_qkv];
                for c in 0..n_qkv {
                    let h = &mut conv_st[c * (kc - 1)..(c + 1) * (kc - 1)];
                    let w = &conv[c * kc..(c + 1) * kc];
                    let mut sum = x[c] * w[kc - 1];
                    for k in 0..kc - 1 {
                        sum += h[k] * w[k];
                    }
                    h.copy_within(1.., 0);
                    h[kc - 2] = x[c];
                    o[c] = silu(sum);
                }
                // q and k are unit vectors per head: x / sqrt(sum(x^2) + eps).
                for head in o[..2 * kh * sd].chunks_exact_mut(sd) {
                    let ss: f32 = head.iter().map(|v| v * v).sum();
                    let inv = 1.0 / (ss + hp.eps).sqrt();
                    head.iter_mut().for_each(|v| *v *= inv);
                }
            }

            let scale = 1.0 / (sd as f32).sqrt();
            // One task per value head: the update is sequential in time, independent across heads.
            let by_head: Vec<Vec<f32>> = state
                .par_chunks_exact_mut(sd * sd)
                .enumerate()
                .map(|(h, m)| {
                    let mut out_h = vec![0.0f32; sd * t_n];
                    let mut delta = vec![0.0f32; sd];
                    let kq = h % kh;
                    for t in 0..t_n {
                        let row = &qkv[t * n_qkv..(t + 1) * n_qkv];
                        let q = &row[kq * sd..(kq + 1) * sd];
                        let k = &row[kh * sd + kq * sd..kh * sd + (kq + 1) * sd];
                        let v = &row[2 * kh * sd + h * sd..2 * kh * sd + (h + 1) * sd];
                        let beta = sigmoid(ba[t * 2 * vh + h]);
                        let g = softplus(ba[t * 2 * vh + vh + h] + dt[h]) * a[h];
                        let decay = g.exp();
                        m.iter_mut().for_each(|x| *x *= decay);
                        for j in 0..sd {
                            delta[j] = (v[j] - dot(&m[j * sd..(j + 1) * sd], k)) * beta;
                        }
                        for j in 0..sd {
                            let d = delta[j];
                            for (x, kk) in m[j * sd..(j + 1) * sd].iter_mut().zip(k) {
                                *x += kk * d;
                            }
                        }
                        let o = &mut out_h[t * sd..(t + 1) * sd];
                        for j in 0..sd {
                            o[j] = dot(&m[j * sd..(j + 1) * sd], q) * scale;
                        }
                        // Gated norm: RMS norm per head, then a sigmoid gate from z.
                        rms_norm(o, Some(norm), hp.eps);
                        let z = &qkvz[t * n_all + n_qkv + h * sd..t * n_all + n_qkv + (h + 1) * sd];
                        for (x, zz) in o.iter_mut().zip(z) {
                            *x *= sigmoid(*zz);
                        }
                    }
                    out_h
                })
                .collect();
            (span.start, t_n, by_head)
        }).collect();
        for (start, t_n, by_head) in &per_seq {
            for (h, out_h) in by_head.iter().enumerate() {
                for t in 0..*t_n {
                    let col = start + t;
                    core[col * n_z + h * sd..col * n_z + (h + 1) * sd].copy_from_slice(&out_h[t * sd..(t + 1) * sd]);
                }
            }
        }
        prof("linear conv+recurrence", t_rec);
        core
    }

    /// Gated full attention with grouped keys and values, dense over each sequence's cache.
    fn full_attn(&self, il: usize, cur: &[f32], spans: &[Span], states: &mut [&mut SeqState]) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Attn { q, k, v, o, .. } = &self.layers[il].mixer else { unreachable!() };
        let t_all = cur.len() / hp.n_embd;
        let nq = q.n_rows();
        let kv_w = hp.n_head_kv * hp.head_dim;
        let mut qf = vec![0.0f32; nq * t_all];
        self.mm(q, 0, nq, cur, t_all, &mut qf);
        let mut kn = vec![0.0f32; kv_w * t_all];
        self.mm(k, 0, kv_w, cur, t_all, &mut kn);
        let mut vn = vec![0.0f32; kv_w * t_all];
        self.mm(v, 0, kv_w, cur, t_all, &mut vn);
        let att = self.attn_core(il, &qf, &mut kn, &vn, spans, states);
        let mut y = vec![0.0f32; hp.n_embd * t_all];
        self.mm(o, 0, hp.n_embd, &att, t_all, &mut y);
        y
    }

    /// Norms, rotary encoding, cache update and attention of one layer, from the projected
    /// queries, keys and values to the input of the output projection.
    fn attn_core(&self, il: usize, qf: &[f32], kn: &mut [f32], vn: &[f32], spans: &[Span], states: &mut [&mut SeqState]) -> Vec<f32> {
        let hp = &self.hp;
        let Mixer::Attn { q, q_norm, k_norm, .. } = &self.layers[il].mixer else { unreachable!() };
        let (d, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        let rep = nh / nkv;
        let nq = q.n_rows();
        let kv_w = nkv * d;
        let t_all = qf.len() / nq;

        let kq_scale = 1.0 / (d as f32).sqrt();
        let mut att = vec![0.0f32; nh * d * t_all];
        for (span, st) in spans.iter().zip(states.iter_mut()) {
            let LayerState::Attn { k: kc, v: vc } = &mut st.layers[il] else { unreachable!() };
            for t in 0..span.len {
                let col = span.start + t;
                let pos = span.pos0 + t;
                for head in kn[col * kv_w..(col + 1) * kv_w].chunks_exact_mut(d) {
                    rms_norm(head, Some(k_norm), hp.eps);
                    self.rope(head, pos);
                }
                kc.extend_from_slice(&kn[col * kv_w..(col + 1) * kv_w]);
                vc.extend_from_slice(&vn[col * kv_w..(col + 1) * kv_w]);
                let n_ctx = pos + 1;
                let (kc, vc) = (&*kc, &*vc);
                let qrow = &qf[col * nq..(col + 1) * nq];
                att[col * nh * d..(col + 1) * nh * d].par_chunks_exact_mut(d).enumerate().for_each(|(h, out)| {
                    // Each query head packs [query | output gate].
                    let mut qh = qrow[h * 2 * d..h * 2 * d + d].to_vec();
                    let gate = &qrow[h * 2 * d + d..(h + 1) * 2 * d];
                    rms_norm(&mut qh, Some(q_norm), hp.eps);
                    self.rope(&mut qh, pos);
                    let g = h / rep;
                    let mut score: Vec<f32> = (0..n_ctx).map(|c| dot(&qh, &kc[c * kv_w + g * d..c * kv_w + (g + 1) * d]) * kq_scale).collect();
                    let mx = score.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for s in score.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    for (c, s) in score.iter().enumerate() {
                        let p = s / sum;
                        for (o, vv) in out.iter_mut().zip(&vc[c * kv_w + g * d..c * kv_w + (g + 1) * d]) {
                            *o += p * vv;
                        }
                    }
                    for (o, gg) in out.iter_mut().zip(gate) {
                        *o *= sigmoid(*gg);
                    }
                });
            }
        }
        att
    }

    fn ffn(&self, il: usize, cur: &[f32], t_n: usize) -> Vec<f32> {
        let hp = &self.hp;
        let f = &self.layers[il].ffn;
        let (e, ns) = (hp.n_embd, hp.n_ff_shexp);
        // Shared expert for all tokens at once.
        let mut sg = vec![0.0f32; ns * t_n];
        self.mm(&f.gate_shexp, 0, ns, cur, t_n, &mut sg);
        let mut su = vec![0.0f32; ns * t_n];
        self.mm(&f.up_shexp, 0, ns, cur, t_n, &mut su);
        for (g, u) in sg.iter_mut().zip(&su) {
            *g = silu(*g) * u;
        }
        let mut y = vec![0.0f32; e * t_n];
        self.mm(&f.down_shexp, 0, e, &sg, t_n, &mut y);
        self.ffn_routed(il, cur, t_n, &mut y, true);
        y
    }

    /// Router and routed experts. Adds the weighted expert outputs to `y` and returns the
    /// shared-expert gate of every token. With `gate_shared`, `y` holds the shared expert
    /// output on entry and is scaled by that gate first.
    fn ffn_routed(&self, il: usize, cur: &[f32], t_n: usize, y: &mut [f32], gate_shared: bool) -> Vec<f32> {
        let hp = &self.hp;
        let f = &self.layers[il].ffn;
        let (e, ne, nu, nf) = (hp.n_embd, hp.n_expert, hp.n_expert_used, hp.n_ff_exp);
        let mut logits = vec![0.0f32; ne * t_n];
        quant::matmul(&f.gate_inp, 0, ne, cur, t_n, &mut logits);
        let mut shared_gates = vec![0.0f32; t_n];

        let t_router = std::time::Instant::now();
        // Softmax router, top-k experts, weights renormalised over the selection.
        // Tokens that pick the same expert share one decode of its rows.
        let mut by_expert: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = std::collections::BTreeMap::new();
        for t in 0..t_n {
            let x = &cur[t * e..(t + 1) * e];
            let shared_gate = sigmoid(dot(&f.gate_inp_shexp, x));
            shared_gates[t] = shared_gate;
            if gate_shared {
                y[t * e..(t + 1) * e].iter_mut().for_each(|v| *v *= shared_gate);
            }

            let lg = &logits[t * ne..(t + 1) * ne];
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect();
            let total: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= total);
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&i, &j| probs[j].total_cmp(&probs[i]).then(i.cmp(&j)));
            let sel = &order[..nu];
            let wsum = sel.iter().map(|&i| probs[i]).sum::<f32>().max(6.103_515_625e-5);
            for &ex in sel {
                self.usage[il][ex].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                by_expert.entry(ex).or_default().push((t, probs[ex] / wsum));
            }
        }
        prof("ffn router", t_router);
        let t_exp = std::time::Instant::now();
        // Experts with a device copy run on the GPU while the CPU computes the rest.
        let mut gpu_jobs: Vec<(i32, i32)> = Vec::new();
        let mut gpu_meta: Vec<(usize, f32)> = Vec::new();
        let dev = match (&self.gpu, &self.gpu_experts) {
            (Some((gpu, _)), Some((grids, layers))) => layers[il].as_ref().map(|d| (gpu, grids, d)),
            _ => None,
        };
        if let Some((_, _, d)) = &dev {
            // Every expert also has its CPU copy, so a device expert may run on either side.
            // Send experts to the GPU, largest first, while that shortens the longer of the two sides.
            let total: usize = by_expert.values().map(|c| c.len()).sum();
            let (g0, ga, cb) = (cost(0, 330.0), cost(1, 300.0), cost(2, 300.0));
            let mut eligible: Vec<(usize, usize)> = by_expert.iter().filter(|(ex, _)| d.slot[**ex] >= 0).map(|(ex, c)| (*ex, c.len())).collect();
            eligible.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut n_gpu = 0usize;
            for (ex, n) in eligible {
                let now = (if n_gpu > 0 { g0 + ga * n_gpu as f32 } else { 0.0 }).max(cb * (total - n_gpu) as f32);
                let then = (g0 + ga * (n_gpu + n) as f32).max(cb * (total - n_gpu - n) as f32);
                if then >= now {
                    continue;
                }
                n_gpu += n;
                let cols = by_expert.remove(&ex).unwrap();
                for (t, w) in cols {
                    gpu_jobs.push((d.slot[ex], t as i32));
                    gpu_meta.push((t, w));
                }
            }
        }
        let cpu_part = |y: &mut [f32]| {
            // With many experts in the layer each one is a task on one core. With few, the rows
            // of each product are spread over the cores instead.
            let per_expert = by_expert.len() >= 4;
            // One product of an expert: from the 4-bit cache when it holds the expert, else from the file format.
            let emm = |w: &Tensor, ex: usize, rows: usize, xs: &[f32], n: usize, out: &mut [f32]| {
                if let Some(m) = self.nib(w, ex, rows) {
                    m.matmul(&crate::simd::quantize_cols(xs), n, out, !per_expert);
                } else if per_expert {
                    quant::matmul_st(w, ex * rows, rows, xs, n, out);
                } else {
                    quant::matmul(w, ex * rows, rows, xs, n, out);
                }
            };
            let run = |ex: usize, cols: &Vec<(usize, f32)>| -> Vec<f32> {
                let n = cols.len();
                let mut xs = vec![0.0f32; e * n];
                for (i, &(t, _)) in cols.iter().enumerate() {
                    xs[i * e..(i + 1) * e].copy_from_slice(&cur[t * e..(t + 1) * e]);
                }
                let mut act = vec![0.0f32; nf * n];
                let mut up = vec![0.0f32; nf * n];
                let mut down = vec![0.0f32; e * n];
                emm(&f.gate_exps, ex, nf, &xs, n, &mut act);
                emm(&f.up_exps, ex, nf, &xs, n, &mut up);
                for (g, u) in act.iter_mut().zip(&up) {
                    *g = silu(*g) * u;
                }
                emm(&f.down_exps, ex, e, &act, n, &mut down);
                down
            };
            let list: Vec<(&usize, &Vec<(usize, f32)>)> = by_expert.iter().collect();
            let outs: Vec<Vec<f32>> = if per_expert { list.par_iter().map(|(ex, cols)| run(**ex, cols)).collect() } else { list.iter().map(|(ex, cols)| run(**ex, cols)).collect() };
            for ((_, cols), down) in list.iter().zip(&outs) {
                for (i, &(t, w)) in cols.iter().enumerate() {
                    for (o, d) in y[t * e..(t + 1) * e].iter_mut().zip(&down[i * e..(i + 1) * e]) {
                        *o += w * d;
                    }
                }
            }
        };
        match dev {
            Some((gpu, grids, d)) if !gpu_jobs.is_empty() => {
                use std::sync::atomic::Ordering::Relaxed;
                let n_cpu: usize = by_expert.values().map(|c| c.len()).sum();
                FFN_PROFILE[2].fetch_add(gpu_jobs.len() as u64, Relaxed);
                FFN_PROFILE[3].fetch_add(n_cpu as u64, Relaxed);
                let gpu_out = std::thread::scope(|sc| {
                    let handle = sc.spawn(|| {
                        let t = std::time::Instant::now();
                        let r = gpu.run_experts(d, grids, &gpu_jobs, cur);
                        let ns = t.elapsed().as_nanos() as u64;
                        FFN_PROFILE[0].fetch_add(ns, Relaxed);
                        // Attribute what exceeds the fixed round trip to the jobs.
                        let per_job = (ns as f32 / 1e3 - cost(0, 330.0)).max(20.0) / gpu_jobs.len() as f32;
                        learn(1, per_job, 300.0);
                        r
                    });
                    let t = std::time::Instant::now();
                    cpu_part(&mut *y);
                    let ns = t.elapsed().as_nanos() as u64;
                    FFN_PROFILE[1].fetch_add(ns, Relaxed);
                    if n_cpu > 0 {
                        learn(2, ns as f32 / 1e3 / n_cpu as f32, 300.0);
                    }
                    handle.join().expect("GPU expert thread panicked")
                })
                .expect("Telluda expert kernels failed");
                for (j, &(t, w)) in gpu_meta.iter().enumerate() {
                    for (o, v) in y[t * e..(t + 1) * e].iter_mut().zip(&gpu_out[j * e..(j + 1) * e]) {
                        *o += w * v;
                    }
                }
            }
            Some(_) => {
                let n_cpu: usize = by_expert.values().map(|c| c.len()).sum();
                let t = std::time::Instant::now();
                cpu_part(&mut *y);
                if n_cpu > 0 {
                    learn(2, t.elapsed().as_nanos() as f32 / 1e3 / n_cpu as f32, 300.0);
                }
            }
            None => cpu_part(&mut *y),
        }
        prof(if self.gpu_experts.as_ref().is_some_and(|(_, l)| l[il].is_some()) { "ffn experts, split layer" } else { "ffn experts, cpu layer" }, t_exp);
        shared_gates
    }

    /// Table rows of the n-gram hash heads for the token at `idx` of `tokens`.
    fn ple_rows(&self, tokens: &[u32], idx: usize) -> Vec<usize> {
        let hp = &self.hp;
        let n_gram = hp.ple_ngram;
        let eos = hp.ple_eos;
        let mut ctx = vec![0u64; n_gram];
        ctx[0] = tokens[idx] as u64;
        let mut cut = false;
        for s in 1..n_gram {
            // A missing predecessor reads as EOS, and an EOS hides everything before it.
            let tok = if cut || idx < s { None } else { Some(tokens[idx - s] as u64) };
            cut = cut || tok.is_none() || tok == Some(eos);
            ctx[s] = if cut { eos } else { tok.unwrap() };
        }
        let mut out = Vec::with_capacity((n_gram - 1) * hp.ple_per_gram);
        for n in 2..=n_gram {
            let mut mixed = ctx[0].wrapping_mul(hp.ple_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(hp.ple_multipliers[j]);
            }
            for gidx in 0..hp.ple_per_gram {
                let h = (n - 2) * hp.ple_per_gram + gidx;
                out.push((mixed % hp.ple_vocab[h] + hp.ple_offsets[h]) as usize);
            }
        }
        out
    }

    /// Per-layer n-gram embeddings: a gated value plus a dilated causal convolution of it.
    fn ple(&self, il: usize, res: &mut [f32], spans: &[Span], states: &mut [&mut SeqState]) -> Result<()> {
        let hp = &self.hp;
        let Some(p) = &self.layers[il].ple else { return Ok(()) };
        let Some(table) = &self.ple_embd else { bail!("the PLE table is missing") };
        let (e, hc) = (hp.n_embd, hp.hc);
        let wide = e * hc;
        let t_all = res.len() / wide;
        let n_heads = (hp.ple_ngram - 1) * hp.ple_per_gram;
        let emb_w = n_heads * hp.ple_head_dim;
        let mut emb = vec![0.0f32; emb_w * t_all];
        for (span, st) in spans.iter().zip(states.iter()) {
            for t in 0..span.len {
                let idx = self.ple_rows(&st.tokens, span.pos0 + t);
                let col = span.start + t;
                rows(table, &idx, &mut emb[col * emb_w..(col + 1) * emb_w]);
            }
        }
        let mut key = vec![0.0f32; wide * t_all];
        self.mm(&p.key, 0, wide, &emb, t_all, &mut key);
        let mut value = vec![0.0f32; e * t_all];
        self.mm(&p.value, 0, e, &emb, t_all, &mut value);

        let kern = hp.ple_conv_kernel;
        let dil = hp.ple_ngram;
        let hist = (kern - 1) * dil;
        for (span, st) in spans.iter().zip(states.iter_mut()) {
            for t in 0..span.len {
                let col = span.start + t;
                let r = &mut res[col * wide..(col + 1) * wide];
                let kt = &mut key[col * wide..(col + 1) * wide];
                let mut gated = vec![0.0f32; wide];
                for s in 0..hc {
                    let k = &mut kt[s * e..(s + 1) * e];
                    rms_norm(k, Some(&p.norm_key[s * e..(s + 1) * e]), hp.eps);
                    let mut q = r[s * e..(s + 1) * e].to_vec();
                    rms_norm(&mut q, Some(&p.norm_query[s * e..(s + 1) * e]), hp.eps);
                    // Signed square root of the scaled dot product, then a sigmoid gate per stream.
                    let sdot = dot(k, &q) / (e as f32).sqrt();
                    let mag = sdot.abs().max(1e-6).sqrt();
                    let sign = if sdot > 0.0 { 1.0 } else if sdot < 0.0 { -1.0 } else { 0.0 };
                    let gate = sigmoid(sign * mag);
                    for (g, v) in gated[s * e..(s + 1) * e].iter_mut().zip(&value[col * e..(col + 1) * e]) {
                        *g = v * gate;
                    }
                }
                let mut normed = gated.clone();
                for s in 0..hc {
                    rms_norm(&mut normed[s * e..(s + 1) * e], Some(&p.norm_conv[s * e..(s + 1) * e]), hp.eps);
                }
                // Depthwise causal convolution dilated by the n-gram size:
                // out[c] = sum_k w[k, c] * x[c, t - (K - 1 - k) * dil], history columns oldest first.
                let h = &mut st.ple_hist;
                for c in 0..wide {
                    let w = &p.conv[c * kern..(c + 1) * kern];
                    let mut sum = normed[c] * w[kern - 1];
                    for k in 0..kern - 1 {
                        sum += h[(k * dil) * wide + c] * w[k];
                    }
                    r[c] += gated[c] + silu(sum);
                }
                h.copy_within(wide.., 0);
                h[(hist - 1) * wide..].copy_from_slice(&normed);
            }
        }
        Ok(())
    }

    /// Runs `tokens` through the model after the cached prefix of `st`.
    /// Returns the logits of the last token when `want_logits` is set.
    pub fn forward(&self, st: &mut SeqState, tokens: &[u32], want_logits: bool, timing: &mut Timing) -> Result<Option<Vec<f32>>> {
        let mut out = self.forward_batch(&mut [BatchItem { state: st, tokens, want_logits }], timing)?;
        Ok(out.pop().flatten())
    }

    /// One engine step as `streams` concurrent half-batches.
    ///
    /// A layer alternates between work for the GPU (large dense products) and work for the CPU
    /// (routed experts, small products). One batch therefore keeps one device idle most of the
    /// time. Independent streams fill those gaps: while one waits for the GPU, the other uses
    /// the CPU. Results come back in the order of `items`.
    pub fn forward_streams(&self, items: &mut [BatchItem<'_>], streams: usize, timing: &mut Timing) -> Result<Vec<Option<Vec<f32>>>> {
        let streams = streams.clamp(1, items.len().max(1));
        if streams == 1 {
            return self.forward_batch(items, timing);
        }
        let per = items.len().div_ceil(streams);
        let parts: Vec<(Result<Vec<Option<Vec<f32>>>>, Timing)> = std::thread::scope(|sc| {
            let handles: Vec<_> = items
                .chunks_mut(per)
                .map(|chunk| {
                    sc.spawn(move || {
                        let mut t = Timing::default();
                        (self.forward_batch(chunk, &mut t), t)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("engine stream panicked")).collect()
        });
        let mut out = Vec::with_capacity(items.len());
        for (res, t) in parts {
            out.extend(res?);
            timing.hc += t.hc;
            timing.linear += t.linear;
            timing.attn += t.attn;
            timing.ffn += t.ffn;
            timing.ple += t.ple;
            timing.head += t.head;
        }
        Ok(out)
    }

    /// One engine step over several sequences: every item appends its tokens to its own state.
    ///
    /// All columns share each weight decode, so a step over `n` sequences costs far less than
    /// `n` separate steps. Returns the last-token logits of every item that asked for them.
    pub fn forward_batch(&self, items: &mut [BatchItem<'_>], timing: &mut Timing) -> Result<Vec<Option<Vec<f32>>>> {
        if let Some(chain) = &self.chain {
            let cols: usize = items.iter().map(|it| it.tokens.len()).sum();
            let bufs = if cols <= CHAIN_COLS { chain.free.lock().unwrap().pop() } else { None };
            if let Some(bufs) = bufs {
                let result = self.forward_chain(chain, &bufs, items, timing);
                chain.free.lock().unwrap().push(bufs);
                return result;
            }
        }
        self.forward_host(items, timing)
    }

    /// One step with every dense product and the element-wise steps between them on the device.
    /// Per layer the host reads the mixer projections and the feed-forward input, runs the
    /// recurrence or attention and the routing, and uploads two small vectors.
    fn forward_chain(&self, chain: &Chain, b: &ChainBufs, items: &mut [BatchItem<'_>], timing: &mut Timing) -> Result<Vec<Option<Vec<f32>>>> {
        let hp = &self.hp;
        let (gpu, dense) = self.gpu.as_ref().expect("chain mode has a device");
        let (e, hc) = (hp.n_embd, hp.hc);
        let wide = e * hc;
        let pool = chain.pool;
        let mut spans = Vec::with_capacity(items.len());
        let mut cols = 0usize;
        for it in items.iter() {
            let (pos0, n) = (it.state.tokens.len(), it.tokens.len());
            if n == 0 {
                bail!("empty batch item");
            }
            if pos0 + n > hp.max_context {
                bail!("sequence of {} tokens exceeds the dense attention limit of {}", pos0 + n, hp.max_context);
            }
            if let Some(&bad) = it.tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
                bail!("token id {bad} is outside the vocabulary");
            }
            spans.push(Span { start: cols, len: n, pos0 });
            cols += n;
        }
        let mut idx = Vec::with_capacity(cols);
        for it in items.iter_mut() {
            it.state.tokens.extend_from_slice(it.tokens);
            idx.extend(it.tokens.iter().map(|&t| t as usize));
        }
        let wants: Vec<bool> = items.iter().map(|it| it.want_logits).collect();
        let mut states: Vec<&mut SeqState> = items.iter_mut().map(|it| &mut *it.state).collect();

        let mut emb = vec![0.0f32; e * cols];
        rows(&self.tok_embd, &idx, &mut emb);
        let mut res = vec![0.0f32; wide * cols];
        for t in 0..cols {
            for s in 0..hc {
                res[t * wide + s * e..t * wide + (s + 1) * e].copy_from_slice(&emb[t * e..(t + 1) * e]);
            }
        }
        gpu.write_f32(b.res, &res)?;

        let dw = |t: &Tensor| -> &DevWeight { dense.get(&t.key()).expect("chain mode uploads every dense weight") };
        let inv = 1.0 / hc as f32;
        let (ci, ei, hi) = (Arg::I(cols as i32), Arg::I(e as i32), Arg::I(hc as i32));
        // Mixer: res -> mixed, leaving the down projection (with the inject rows) in `y`.
        let mix = |m: &Hc, gamma: CuPtr| -> Result<()> {
            let n_down = m.down.n_rows();
            gpu.launch(pool, gpu::K_HC_NORM, cols * hc, 256, &[Arg::P(b.res), Arg::P(gamma), Arg::P(b.xn), ei, hi, Arg::I((e / 256) as i32), Arg::F(hp.eps)])?;
            gpu.mm_dev(dw(&m.down), n_down, b.xn, cols, b.y)?;
            gpu.launch(pool, gpu::K_PREP_LO, (cols * m.n_lo).div_ceil(256), 256, &[Arg::P(b.y), Arg::P(b.lo), Arg::I(n_down as i32), Arg::I(m.n_lo as i32), ci, Arg::F(inv)])?;
            gpu.mm_dev(dw(&m.up), wide, b.lo, cols, b.gate)?;
            gpu.launch(pool, gpu::K_GATED_MEAN, (cols * e).div_ceil(256), 256, &[Arg::P(b.xn), Arg::P(b.gate), Arg::P(b.mixed), ei, hi, ci])
        };
        let combine = |m: &Hc| -> Result<()> {
            gpu.launch(pool, gpu::K_HC_COMBINE, (cols * wide).div_ceil(256), 256, &[Arg::P(b.res), Arg::P(b.cur), Arg::P(b.y), ei, hi, ci, Arg::I(m.down.n_rows() as i32), Arg::I(m.n_lo as i32), Arg::F(inv)])
        };

        let mut clock = std::time::Instant::now();
        let mut lap = |slot: &mut f64| {
            let now = std::time::Instant::now();
            *slot += (now - clock).as_secs_f64();
            clock = now;
        };
        for il in 0..hp.n_layer {
            let l = &self.layers[il];
            if l.ple.is_some() {
                gpu.read_f32(b.res, &mut res)?;
                self.ple(il, &mut res, &spans, &mut states)?;
                gpu.write_f32(b.res, &res)?;
                lap(&mut timing.ple);
            }
            mix(&l.hc_attn, chain.gammas[il][0])?;
            match &l.mixer {
                Mixer::Linear { qkv_gate, beta_alpha, out, .. } => {
                    let (n_all, n_ba) = (qkv_gate.n_rows(), beta_alpha.n_rows());
                    gpu.mm_dev(dw(qkv_gate), n_all, b.mixed, cols, b.proj)?;
                    gpu.mm_dev(dw(beta_alpha), n_ba, b.mixed, cols, b.ba)?;
                    let mut qkvz = vec![0.0f32; n_all * cols];
                    let mut ba = vec![0.0f32; n_ba * cols];
                    gpu.read_f32(b.proj, &mut qkvz)?;
                    gpu.read_f32(b.ba, &mut ba)?;
                    lap(&mut timing.hc);
                    let core = self.linear_core(il, &qkvz, &ba, &spans, &mut states);
                    gpu.write_f32(b.core, &core)?;
                    gpu.mm_dev(dw(out), e, b.core, cols, b.cur)?;
                    lap(&mut timing.linear);
                }
                Mixer::Attn { q, k, v, o, .. } => {
                    let (nq, kv_w) = (q.n_rows(), k.n_rows());
                    gpu.mm_dev(dw(q), nq, b.mixed, cols, b.proj)?;
                    gpu.mm_dev(dw(k), kv_w, b.mixed, cols, b.kq)?;
                    gpu.mm_dev(dw(v), kv_w, b.mixed, cols, b.vq)?;
                    let (mut qf, mut kn, mut vn) = (vec![0.0f32; nq * cols], vec![0.0f32; kv_w * cols], vec![0.0f32; kv_w * cols]);
                    gpu.read_f32(b.proj, &mut qf)?;
                    gpu.read_f32(b.kq, &mut kn)?;
                    gpu.read_f32(b.vq, &mut vn)?;
                    lap(&mut timing.hc);
                    let att = self.attn_core(il, &qf, &mut kn, &vn, &spans, &mut states);
                    gpu.write_f32(b.core, &att)?;
                    gpu.mm_dev(dw(o), e, b.core, cols, b.cur)?;
                    lap(&mut timing.attn);
                }
            }
            combine(&l.hc_attn)?;
            mix(&l.hc_ffn, chain.gammas[il][1])?;
            // Shared expert on the device while the host routes.
            let f = &l.ffn;
            let ns = f.gate_shexp.n_rows();
            gpu.mm_dev(dw(&f.gate_shexp), ns, b.mixed, cols, b.a)?;
            gpu.mm_dev(dw(&f.up_shexp), ns, b.mixed, cols, b.b)?;
            gpu.launch(pool, gpu::K_SILU_MUL, (ns * cols).div_ceil(256), 256, &[Arg::P(b.a), Arg::P(b.b), Arg::P(b.act), Arg::I((ns * cols) as i32)])?;
            gpu.mm_dev(dw(&f.down_shexp), e, b.act, cols, b.sh)?;
            let mut mixed = vec![0.0f32; e * cols];
            gpu.read_f32(b.mixed, &mut mixed)?;
            lap(&mut timing.hc);
            let mut routed = vec![0.0f32; e * cols];
            let sgate = self.ffn_routed(il, &mixed, cols, &mut routed, false);
            gpu.write_f32(b.routed, &routed)?;
            gpu.write_f32(b.sgate, &sgate)?;
            gpu.launch(pool, gpu::K_FFN_CUR, (cols * e).div_ceil(256), 256, &[Arg::P(b.routed), Arg::P(b.sh), Arg::P(b.sgate), Arg::P(b.cur), ei, ci])?;
            combine(&l.hc_ffn)?;
            lap(&mut timing.ffn);
        }
        // The final mixer is the output norm, then the output projection for every column.
        mix(&self.head, chain.head_gamma)?;
        gpu.mm_dev(dw(&self.output), hp.n_vocab, b.mixed, cols, b.logits)?;
        let mut logits = vec![0.0f32; hp.n_vocab * cols];
        gpu.read_f32(b.logits, &mut logits)?;
        lap(&mut timing.head);
        Ok(spans
            .iter()
            .zip(&wants)
            .map(|(s, want)| want.then(|| logits[(s.start + s.len - 1) * hp.n_vocab..(s.start + s.len) * hp.n_vocab].to_vec()))
            .collect())
    }

    /// One step with the element-wise work on the host.
    fn forward_host(&self, items: &mut [BatchItem<'_>], timing: &mut Timing) -> Result<Vec<Option<Vec<f32>>>> {
        let hp = &self.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let wide = e * hc;
        let mut spans = Vec::with_capacity(items.len());
        let mut t_all = 0usize;
        for it in items.iter() {
            let (pos0, n) = (it.state.tokens.len(), it.tokens.len());
            if n == 0 {
                bail!("empty batch item");
            }
            if pos0 + n > hp.max_context {
                bail!("sequence of {} tokens exceeds the dense attention limit of {}", pos0 + n, hp.max_context);
            }
            if let Some(&bad) = it.tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
                bail!("token id {bad} is outside the vocabulary");
            }
            spans.push(Span { start: t_all, len: n, pos0 });
            t_all += n;
        }
        let mut idx = Vec::with_capacity(t_all);
        for it in items.iter_mut() {
            it.state.tokens.extend_from_slice(it.tokens);
            idx.extend(it.tokens.iter().map(|&t| t as usize));
        }
        let wants: Vec<bool> = items.iter().map(|it| it.want_logits).collect();
        let mut states: Vec<&mut SeqState> = items.iter_mut().map(|it| &mut *it.state).collect();

        let mut emb = vec![0.0f32; e * t_all];
        rows(&self.tok_embd, &idx, &mut emb);
        // The wide residual starts as hc copies of the embedding.
        let mut res = vec![0.0f32; wide * t_all];
        for t in 0..t_all {
            for s in 0..hc {
                res[t * wide + s * e..t * wide + (s + 1) * e].copy_from_slice(&emb[t * e..(t + 1) * e]);
            }
        }

        let mut clock = std::time::Instant::now();
        let mut lap = |slot: &mut f64| {
            let now = std::time::Instant::now();
            *slot += (now - clock).as_secs_f64();
            clock = now;
        };
        for il in 0..hp.n_layer {
            if self.layers[il].ple.is_some() {
                self.ple(il, &mut res, &spans, &mut states)?;
                lap(&mut timing.ple);
            }
            let (mixed, inject) = self.hc_mix(&res, &self.layers[il].hc_attn, t_all);
            lap(&mut timing.hc);
            let cur = if hp.recurrent[il] {
                let y = self.linear_attn(il, &mixed, &spans, &mut states);
                lap(&mut timing.linear);
                y
            } else {
                let y = self.full_attn(il, &mixed, &spans, &mut states);
                lap(&mut timing.attn);
                y
            };
            self.hc_combine(&mut res, &cur, &inject);
            let (mixed, inject) = self.hc_mix(&res, &self.layers[il].hc_ffn, t_all);
            lap(&mut timing.hc);
            let cur = self.ffn(il, &mixed, t_all);
            lap(&mut timing.ffn);
            self.hc_combine(&mut res, &cur, &inject);
        }

        // The final mixer is the output norm. Only the last token of an item needs logits.
        let out_cols: Vec<usize> = spans.iter().zip(&wants).filter(|(_, w)| **w).map(|(s, _)| s.start + s.len - 1).collect();
        let mut result: Vec<Option<Vec<f32>>> = wants.iter().map(|_| None).collect();
        if out_cols.is_empty() {
            return Ok(result);
        }
        let n_out = out_cols.len();
        let mut last = vec![0.0f32; wide * n_out];
        for (i, &c) in out_cols.iter().enumerate() {
            last[i * wide..(i + 1) * wide].copy_from_slice(&res[c * wide..(c + 1) * wide]);
        }
        let (mixed, _) = self.hc_mix(&last, &self.head, n_out);
        let mut logits = vec![0.0f32; hp.n_vocab * n_out];
        self.mm(&self.output, 0, hp.n_vocab, &mixed, n_out, &mut logits);
        lap(&mut timing.head);
        let mut chunks = logits.chunks_exact(hp.n_vocab);
        for (slot, want) in result.iter_mut().zip(&wants) {
            if *want {
                *slot = Some(chunks.next().unwrap().to_vec());
            }
        }
        Ok(result)
    }
}
