//! Kernel micro-benchmark: weights per second of the row product for each hot weight format.
use std::path::PathBuf;
use std::time::Instant;

use telluda_qwen4::gguf::Gguf;
use telluda_qwen4::quant::matmul;

fn main() -> anyhow::Result<()> {
    let path = PathBuf::from(std::env::args().nth(1).expect("usage: tv-kbench MODEL.gguf"));
    let g = Gguf::open(&path)?;
    for (name, rows) in [("blk.0.ffn_gate_exps.weight", 512), ("blk.0.ffn_down_exps.weight", 2048), ("blk.0.hc_attn_down_inject.weight", 260), ("blk.0.hc_attn_up.weight", 8192), ("blk.0.attn_qkv_gate.weight", 12288), ("output.weight", 248320), ("blk.4.ffn_gate_exps.weight", 512), ("blk.4.ffn_down_exps.weight", 2048), ("blk.2.ffn_gate_exps.weight", 512), ("blk.2.ffn_down_exps.weight", 2048)] {
        let t = g.tensor(name)?;
        let x: Vec<f32> = (0..t.n_in()).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        let mut y = vec![0.0f32; rows];
        matmul(&t, 0, rows, &x, 1, &mut y);
        // Reference in single precision, by decoding every row.
        let mut exact = vec![0.0f32; rows];
        let mut buf = vec![0.0f32; t.n_in()];
        for (r, e) in exact.iter_mut().enumerate() {
            telluda_qwen4::quant::dequant_row(t.ty, t.row(r), &mut buf);
            *e = telluda_qwen4::quant::dot(&buf, &x);
        }
        let scale = exact.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-9);
        let dev = exact.iter().zip(&y).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        let reps = (200_000_000 / (rows * t.n_in())).clamp(3, 400);
        let t0 = Instant::now();
        for _ in 0..reps {
            matmul(&t, 0, rows, &x, 1, &mut y);
        }
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        let x8: Vec<f32> = (0..t.n_in() * 8).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        let mut y8 = vec![0.0f32; rows * 8];
        let t1 = Instant::now();
        for _ in 0..reps.div_ceil(4) {
            matmul(&t, 0, rows, &x8, 8, &mut y8);
        }
        let dt8 = t1.elapsed().as_secs_f64() / reps.div_ceil(4) as f64;
        println!(
            "{name:34} {:?} {rows:>6} x {:>5}: 1 col {:7.3} ms {:6.2} G w/s | 8 cols {:7.3} ms {:6.1} G MAC/s | deviation {dev:.1e}",
            t.ty, t.n_in(), dt * 1e3, (rows * t.n_in()) as f64 / dt / 1e9, dt8 * 1e3, (rows * t.n_in() * 8) as f64 / dt8 / 1e9
        );
    }
    // Direct IQ3 products from the file bytes on one thread.
    for name in ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight"] {
        let t = g.tensor(name)?;
        let rows = if t.n_in() == 2048 { 512 } else { 2048 };
        let x: Vec<f32> = (0..t.n_in()).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        let mut y = vec![0.0f32; rows];
        let mut exact = vec![0.0f32; rows];
        telluda_qwen4::quant::matmul_exact(&t, 0, rows, &x, 1, &mut exact);
        telluda_qwen4::quant::matmul_st(&t, 0, rows, &x, 1, &mut y);
        let scale = exact.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-9);
        let dev = exact.iter().zip(&y).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        let reps = 400;
        let t0 = Instant::now();
        for _ in 0..reps {
            telluda_qwen4::quant::matmul_st(&t, 0, rows, &x, 1, &mut y);
        }
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        println!("{name:34} direct from file, 1 thread: {:7.3} ms {:6.2} G w/s | deviation {dev:.1e}", dt * 1e3, (rows * t.n_in()) as f64 / dt / 1e9);
    }
    // The 4-bit expert cache on one thread, as experts run one per core in a batch.
    for name in ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight"] {
        let t = g.tensor(name)?;
        let rows = if t.n_in() == 2048 { 512 } else { 2048 };
        let Some(m) = telluda_qwen4::quant::NibMat::build(&t, 0, rows) else { continue };
        let x: Vec<f32> = (0..t.n_in()).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        let act = telluda_qwen4::simd::quantize_cols(&x);
        let mut y = vec![0.0f32; rows];
        let reps = 400;
        let t0 = Instant::now();
        for _ in 0..reps {
            m.matmul(&act, 1, &mut y, false);
        }
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        let t1 = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(telluda_qwen4::simd::quantize_cols(&x));
        }
        let dq = t1.elapsed().as_secs_f64() / reps as f64;
        println!("{name:34} 4-bit cache, 1 thread: {:7.3} ms {:6.2} G w/s | quantize activations {:.4} ms", dt * 1e3, (rows * t.n_in()) as f64 / dt / 1e9, dq * 1e3);
    }
    Ok(())
}
