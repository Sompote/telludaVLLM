//! Kernel micro-benchmark: weights per second of the row product for each hot weight format.
use std::path::PathBuf;
use std::time::Instant;

use telluda_qwen4::gguf::Gguf;
use telluda_qwen4::quant::matmul;

fn main() -> anyhow::Result<()> {
    let path = PathBuf::from(std::env::args().nth(1).expect("usage: tv-kbench MODEL.gguf"));
    let g = Gguf::open(&path)?;
    for (name, rows) in [("blk.0.ffn_gate_exps.weight", 512), ("blk.0.ffn_down_exps.weight", 2048), ("blk.0.hc_attn_down_inject.weight", 260), ("blk.0.hc_attn_up.weight", 8192), ("blk.0.attn_qkv_gate.weight", 12288), ("output.weight", 248320)] {
        let t = g.tensor(name)?;
        let x: Vec<f32> = (0..t.n_in()).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        let mut y = vec![0.0f32; rows];
        matmul(&t, 0, rows, &x, 1, &mut y);
        let reps = (200_000_000 / (rows * t.n_in())).clamp(3, 400);
        let t0 = Instant::now();
        for _ in 0..reps {
            matmul(&t, 0, rows, &x, 1, &mut y);
        }
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        println!("{name:36} {:?} {rows:>6} x {:>5}: {:8.3} ms  {:6.2} G weights/s", t.ty, t.n_in(), dt * 1e3, (rows * t.n_in()) as f64 / dt / 1e9);
    }
    Ok(())
}
