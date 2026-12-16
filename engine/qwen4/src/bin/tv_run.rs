//! Greedy token-in, token-out run of the executor, used to check it against reference outputs.
//!
//! tv-run MODEL.gguf --tokens 1,2,3 [--n 32] [--threads 8] [--expect 4,5,6]
//!        [--gpu experts:N+dense --telluda libtelluda.dylib --ptx kernels/qwen4.ptx]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use telluda_qwen4::{Gpu, GpuPlan, Model, Timing};

fn ids(s: &str) -> Result<Vec<u32>> {
    s.split(',').filter(|p| !p.trim().is_empty()).map(|p| p.trim().parse::<u32>().map_err(|e| anyhow!("bad token id {p}: {e}"))).collect()
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().ok_or_else(|| anyhow!("usage: tv-run MODEL.gguf --tokens IDS [--n N] [--threads T] [--expect IDS] [--gpu dense|experts:N|experts:N+dense --telluda LIB --ptx FILE]"))?);
    let (mut prompt, mut expect, mut n, mut threads) = (Vec::new(), Vec::new(), 32usize, 0usize);
    let (mut batch, mut streams) = (1usize, 1usize);
    let mut warm = false;
    let (mut usage_out, mut usage_in, mut prompt_only): (Option<PathBuf>, Option<PathBuf>, bool) = (None, None, false);
    let (mut telluda, mut ptx, mut plan): (Option<PathBuf>, Option<PathBuf>, Option<GpuPlan>) = (None, None, None);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--tokens" => prompt = ids(&val()?)?,
            "--expect" => expect = ids(&val()?)?,
            "--n" => n = val()?.parse()?,
            "--threads" => threads = val()?.parse()?,
            "--batch" => batch = val()?.parse()?,
            "--streams" => streams = val()?.parse()?,
            "--usage-out" => usage_out = Some(PathBuf::from(val()?)),
            "--usage-in" => usage_in = Some(PathBuf::from(val()?)),
            "--warm" => {
                warm = true;
                continue;
            }
            "--prompt-only" => {
                prompt_only = true;
                continue;
            }
            "--telluda" => telluda = Some(PathBuf::from(val()?)),
            "--ptx" => ptx = Some(PathBuf::from(val()?)),
            "--gpu" => plan = Some(GpuPlan::parse(&val()?)?),
            other => bail!("unknown argument {other}"),
        }
    }
    if prompt.is_empty() {
        bail!("--tokens is required");
    }
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    }
    let t0 = Instant::now();
    let mut model = Model::load(&model)?;
    if let Some(path) = &usage_in {
        let counts = std::fs::read_to_string(path)?.lines().map(|l| l.split_whitespace().map(|v| v.parse().unwrap_or(0)).collect()).collect();
        model.set_expert_usage(counts)?;
    }
    if let Some(plan) = plan {
        let lib = telluda.ok_or_else(|| anyhow!("--gpu needs --telluda LIBTELLUDA"))?;
        let ptx = ptx.ok_or_else(|| anyhow!("--gpu needs --ptx KERNELS.ptx"))?;
        let gpu = Gpu::open(&lib, &ptx)?;
        let device = gpu.device.clone();
        let (mib, dev) = model.enable_gpu(gpu, plan)?;
        eprintln!("Telluda device {device}: {mib:.0} MiB of weights uploaded, largest GPU-CPU deviation {dev:.2e} relative");
    }
    eprintln!("loaded in {:.2} s: {} layers, vocabulary {}", t0.elapsed().as_secs_f64(), model.hp.n_layer, model.hp.n_vocab);

    eprintln!("AVX2 kernels: {}, integer path: {}, largest decoder deviation from scalar {:.1e}", telluda_qwen4::quant::fast_enabled(), telluda_qwen4::quant::int8_enabled(), model.check_decoders());

    if warm {
        let t = Instant::now();
        model.warm_expert_cache();
        eprintln!("expert cache warmed: {:.0} MiB in {:.1} s", model.expert_cache_mib(), t.elapsed().as_secs_f64());
    }
    if prompt_only {
        // Calibration: run the prompt in chunks and save how often the router chose each expert.
        let mut st = model.new_state();
        let mut timing = Timing::default();
        for chunk in prompt.chunks(32) {
            model.forward(&mut st, chunk, false, &mut timing)?;
        }
        eprintln!("ran {} prompt tokens", prompt.len());
    } else if batch > 1 {
        run_batch(&model, &prompt, n, batch, streams)?;
    } else {
        run_single(&model, &prompt, &expect, n)?;
    }
    if let Some(path) = &usage_out {
        let text: String = model.expert_usage().iter().map(|l| l.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" ") + "\n").collect();
        std::fs::write(path, text)?;
    }
    Ok(())
}

fn run_single(model: &Model, prompt: &[u32], expect: &[u32], n: usize) -> Result<()> {

    let mut st = model.new_state();
    let mut timing = Timing::default();
    let t1 = Instant::now();
    let mut logits = model.forward(&mut st, prompt, true, &mut timing)?.unwrap();
    let prompt_s = t1.elapsed().as_secs_f64();
    eprintln!("prompt: {} tokens in {:.2} s ({:.2} tokens/s)", prompt.len(), prompt_s, prompt.len() as f64 / prompt_s);

    let mut out = Vec::with_capacity(n);
    let t2 = Instant::now();
    let mut decode_timing = Timing::default();
    for step in 0..n {
        let (best, top) = logits.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
        let (second, next) = logits.iter().enumerate().filter(|(i, _)| *i != best).fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
        out.push(best as u32);
        eprintln!("step {step}: token {best} (logit {top:.3}), runner-up {second} (margin {:.3})", top - next);
        if best as u32 == model.hp.eos_token || step + 1 == n {
            break;
        }
        logits = model.forward(&mut st, &[best as u32], true, &mut decode_timing)?.unwrap();
    }
    let decode_s = t2.elapsed().as_secs_f64();
    let steps = out.len().saturating_sub(1).max(1);
    eprintln!("decode: {} steps in {:.2} s ({:.2} tokens/s)", steps, decode_s, steps as f64 / decode_s);
    eprintln!("decode time by part (s): {decode_timing:?}");
    eprintln!("expert cache: {:.0} MiB", model.expert_cache_mib());
    split_profile();
    println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    if !expect.is_empty() {
        let n_match = out.iter().zip(expect).take_while(|(a, b)| a == b).count();
        let n_cmp = out.len().min(expect.len());
        eprintln!("reference match: {n_match} of {n_cmp} tokens");
        if n_match != n_cmp {
            std::process::exit(1);
        }
    }
    Ok(())
}

/// Decodes `batch` copies of the prompt together and reports the total output rate.
/// Sequence `i` drops its first `i` prompt tokens, so the sequences differ and route differently.
fn run_batch(model: &Model, prompt: &[u32], n: usize, batch: usize, streams: usize) -> Result<()> {
    use telluda_qwen4::BatchItem;
    let prompts: Vec<&[u32]> = (0..batch).map(|i| &prompt[i.min(prompt.len() - 1)..]).collect();
    let mut states: Vec<_> = (0..batch).map(|_| model.new_state()).collect();
    let mut timing = Timing::default();
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
    let t0 = Instant::now();
    let mut last: Vec<u32> = {
        let mut items: Vec<BatchItem<'_>> = states.iter_mut().zip(&prompts).map(|(state, tokens)| BatchItem { state, tokens, want_logits: true }).collect();
        model.forward_streams(&mut items, streams, &mut timing)?.iter().map(|l| argmax(l.as_ref().unwrap())).collect()
    };
    let prompt_s = t0.elapsed().as_secs_f64();
    let n_prompt: usize = prompts.iter().map(|p| p.len()).sum();
    eprintln!("prompt: {n_prompt} tokens in {prompt_s:.2} s ({:.2} tokens/s)", n_prompt as f64 / prompt_s);
    for a in telluda_qwen4::gpu::GPU_TIME.iter() {
        a.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    // The profile should describe decode steps only.
    telluda_qwen4::model::PROFILE.lock().unwrap().clear();
    let mut outs: Vec<Vec<u32>> = last.iter().map(|&t| vec![t]).collect();
    let mut decode = Timing::default();
    let t1 = Instant::now();
    let mut step_ms: Vec<u32> = Vec::new();
    for _ in 1..n {
        let t_step = Instant::now();
        let toks: Vec<[u32; 1]> = last.iter().map(|&t| [t]).collect();
        let mut items: Vec<BatchItem<'_>> = states.iter_mut().zip(&toks).map(|(state, tokens)| BatchItem { state, tokens, want_logits: true }).collect();
        last = model.forward_streams(&mut items, streams, &mut decode)?.iter().map(|l| argmax(l.as_ref().unwrap())).collect();
        outs.iter_mut().zip(&last).for_each(|(o, &t)| o.push(t));
        step_ms.push(t_step.elapsed().as_millis() as u32);
    }
    let dt = t1.elapsed().as_secs_f64();
    eprintln!("step times (ms): {step_ms:?}");
    let total = batch * (n - 1);
    eprintln!("decode: {batch} sequences in {streams} streams, {total} tokens in {dt:.2} s ({:.2} tokens/s in total, {:.2} per sequence)", total as f64 / dt, (n - 1) as f64 / dt);
    eprintln!("decode time by part (s): {decode:?}");
    eprintln!("expert cache: {:.0} MiB", model.expert_cache_mib());
    let g: Vec<f64> = telluda_qwen4::gpu::GPU_TIME.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9).collect();
    eprintln!("GPU during decode: dense calls {:.2} s, expert calls {:.2} s, busy {:.0}% of {dt:.2} s, streams waited {:.2} s for it", g[1], g[2], 100.0 * (g[1] + g[2]) / dt, g[0]);
    split_profile();
    for o in &outs {
        println!("{}", o.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    }
    Ok(())
}

/// Prints the fine-grained profile collected with `TELLUDA_PROFILE=1`.
fn fine_profile() {
    let p = telluda_qwen4::model::PROFILE.lock().unwrap();
    for (label, (ns, n)) in p.iter() {
        eprintln!("  {label:28} {:8.2} s  {n:>7} calls  {:8.3} ms/call", *ns as f64 / 1e9, *ns as f64 / 1e6 / (*n).max(1) as f64);
    }
}

/// Prints how the expert stage divided between the devices in layers that have GPU experts.
fn split_profile() {
    use std::sync::atomic::Ordering::Relaxed;
    fine_profile();
    let p: Vec<u64> = telluda_qwen4::model::FFN_PROFILE.iter().map(|a| a.load(Relaxed)).collect();
    if p[2] + p[3] > 0 {
        eprintln!(
            "split layers, prompt included: GPU {} jobs in {:.2} s ({:.2} ms/job), CPU {} jobs in {:.2} s ({:.2} ms/job)",
            p[2], p[0] as f64 / 1e9, p[0] as f64 / 1e6 / p[2].max(1) as f64, p[3], p[1] as f64 / 1e9, p[1] as f64 / 1e6 / p[3].max(1) as f64
        );
    }
}
