//! Row decoders for the GGUF weight formats and a row-parallel matrix product.
//!
//! Every decoder follows the block layout of the GGUF format: a weight `{n_in, n_out}` stores
//! `n_out` rows, each a whole number of blocks.

use rayon::prelude::*;

use crate::gguf::{Tensor, Ty};
use crate::tables::{IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_IQ4NL};

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal: renormalise the mantissa.
            let shift = man.leading_zeros() - 21;
            let man = (man << shift) & 0x3ff;
            sign | ((113 - shift) << 23) | (man << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn rd16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

/// Decodes one row of `n` values (`src` holds exactly the row's blocks).
pub fn dequant_row(ty: Ty, src: &[u8], out: &mut [f32]) {
    match ty {
        Ty::F32 => {
            for (o, b) in out.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        Ty::F16 => {
            for (o, b) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            }
        }
        Ty::BF16 => {
            for (o, b) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
        }
        Ty::Q8_0 => {
            for (y, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
                let d = f16_to_f32(rd16(blk, 0));
                for (o, &q) in y.iter_mut().zip(&blk[2..34]) {
                    *o = d * (q as i8) as f32;
                }
            }
        }
        Ty::Q4K => {
            for (y, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(144)) {
                let d = f16_to_f32(rd16(blk, 0));
                let dmin = f16_to_f32(rd16(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let scale_min = |j: usize| -> (u8, u8) {
                    if j < 4 {
                        (scales[j] & 63, scales[j + 4] & 63)
                    } else {
                        ((scales[j + 4] & 0xf) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
                    }
                };
                for j in 0..4 {
                    let (sc1, m1) = scale_min(2 * j);
                    let (sc2, m2) = scale_min(2 * j + 1);
                    let (d1, mn1) = (d * sc1 as f32, dmin * m1 as f32);
                    let (d2, mn2) = (d * sc2 as f32, dmin * m2 as f32);
                    let q = &qs[32 * j..32 * j + 32];
                    let yy = &mut y[64 * j..64 * j + 64];
                    for l in 0..32 {
                        yy[l] = d1 * (q[l] & 0xf) as f32 - mn1;
                        yy[l + 32] = d2 * (q[l] >> 4) as f32 - mn2;
                    }
                }
            }
        }
        Ty::Q6K => {
            for (y, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(rd16(blk, 208));
                for n in 0..2 {
                    let ql = &ql[64 * n..64 * n + 64];
                    let qh = &qh[32 * n..32 * n + 32];
                    let sc = &sc[8 * n..8 * n + 8];
                    let yy = &mut y[128 * n..128 * n + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        yy[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        yy[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        yy[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        yy[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        Ty::Iq3Xxs => {
            for (y, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(98)) {
                let d = f16_to_f32(rd16(blk, 0));
                let qs = &blk[2..66];
                let ss = &blk[66..98];
                for ib in 0..8 {
                    let aux = u32::from_le_bytes([ss[4 * ib], ss[4 * ib + 1], ss[4 * ib + 2], ss[4 * ib + 3]]);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                        let yy = &mut y[32 * ib + 8 * l..32 * ib + 8 * l + 8];
                        for j in 0..4 {
                            yy[j] = db * g1[j] as f32 * if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                            yy[j + 4] = db * g2[j] as f32 * if signs & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
        }
        Ty::Iq3S => {
            for (y, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(110)) {
                let d = f16_to_f32(rd16(blk, 0));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                for ib in 0..8 {
                    let s = scales[ib / 2];
                    let db = d * (1 + 2 * (if ib % 2 == 0 { s & 0xf } else { s >> 4 }) as i32) as f32;
                    let qhb = qh[ib] as usize;
                    for l in 0..4 {
                        let i1 = qs[8 * ib + 2 * l] as usize | ((qhb << (8 - 2 * l)) & 256);
                        let i2 = qs[8 * ib + 2 * l + 1] as usize | ((qhb << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[i1].to_le_bytes();
                        let g2 = IQ3S_GRID[i2].to_le_bytes();
                        let sg = signs[4 * ib + l];
                        let yy = &mut y[32 * ib + 8 * l..32 * ib + 8 * l + 8];
                        for j in 0..4 {
                            yy[j] = db * g1[j] as f32 * if sg & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                            yy[j + 4] = db * g2[j] as f32 * if sg & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
        }
        Ty::Iq4Nl => {
            for (y, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                let d = f16_to_f32(rd16(blk, 0));
                let qs = &blk[2..18];
                for j in 0..16 {
                    y[j] = d * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
                    y[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                }
            }
        }
        Ty::Iq4Xs => {
            for (y, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(136)) {
                let d = f16_to_f32(rd16(blk, 0));
                let scales_h = rd16(blk, 2) as u32;
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[16 * ib..16 * ib + 16];
                    let yy = &mut y[32 * ib..32 * ib + 32];
                    for j in 0..16 {
                        yy[j] = dl * KVALUES_IQ4NL[(q[j] & 0xf) as usize] as f32;
                        yy[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut ca = a.chunks_exact(16);
    let mut cb = b.chunks_exact(16);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

/// A dense weight held as signed bytes with integer scales: 16 per block of 256 values, stored
/// as [even indices, odd indices], and one float per block. Q6_K maps onto this exactly. Q8_0
/// has a float scale per 32 values, which is rounded to 8 bits relative to the largest scale of
/// its block of 256.
struct KMat {
    w: Vec<i8>,
    m: Vec<i16>,
    d: Vec<f32>,
}

/// Dense weights by tensor, built on first use. `TELLUDA_DENSE_CACHE=0` turns it off.
fn k_mat(w: &Tensor) -> Option<std::sync::Arc<KMat>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static CACHE: std::sync::OnceLock<std::sync::RwLock<std::collections::HashMap<usize, std::sync::Arc<KMat>>>> = std::sync::OnceLock::new();
    let (n_in, n_rows) = (w.n_in(), w.n_rows());
    // Experts are not dense weights: they are Q8_0 or Q6_K in no file seen, and three-axis tensors are left alone.
    if !matches!(w.ty, Ty::Q6K | Ty::Q8_0) || n_in % 256 != 0 || w.n_dims != 2 || !*ON.get_or_init(|| std::env::var("TELLUDA_DENSE_CACHE").map_or(true, |v| v != "0")) {
        return None;
    }
    let cache = CACHE.get_or_init(Default::default);
    if let Some(m) = cache.read().unwrap().get(&w.key()) {
        return Some(m.clone());
    }
    let nk = n_in / 256;
    let mut bytes = vec![0i8; n_rows * n_in];
    let mut ms = vec![0i16; n_rows * nk * 16];
    let mut ds = vec![0.0f32; n_rows * nk];
    let ty = w.ty;
    bytes.par_chunks_exact_mut(n_in).zip(ms.par_chunks_exact_mut(nk * 16)).zip(ds.par_chunks_exact_mut(nk)).enumerate().for_each_init(
        || (vec![0.0f32; n_in / 16], vec![0.0f32; n_in / 32]),
        |(s16, m32), (r, ((wq, m), d))| {
            let src = w.row(r);
            // SAFETY: the caller checked `int8_enabled`.
            unsafe { crate::simd::row_i8(ty, src, wq, s16, m32) };
            for k in 0..nk {
                let mut scales = [0i16; 16];
                if ty == Ty::Q6K {
                    let blk = &src[210 * k..210 * (k + 1)];
                    d[k] = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                    for (g, sc) in blk[192..208].iter().enumerate() {
                        scales[g] = *sc as i8 as i16;
                    }
                } else {
                    // Eight float scales, each covering two groups of 16.
                    let s = &s16[16 * k..16 * (k + 1)];
                    let top = s.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                    d[k] = top / 255.0;
                    if top > 0.0 {
                        for g in 0..16 {
                            scales[g] = (s[g] / top * 255.0).round() as i16;
                        }
                    }
                }
                for g in 0..8 {
                    m[16 * k + g] = scales[2 * g];
                    m[16 * k + 8 + g] = scales[2 * g + 1];
                }
            }
        },
    );
    let m = std::sync::Arc::new(KMat { w: bytes, m: ms, d: ds });
    cache.write().unwrap().insert(w.key(), m.clone());
    Some(m)
}

/// Columns per pass of a wide product. `TELLUDA_COL_CHUNK=0` turns chunking off.
fn col_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("TELLUDA_COL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}

/// Output buffer shared by the row tasks of one product. Every task writes its own cells.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

/// AVX2 kernels are used when the CPU has them, unless `TELLUDA_SCALAR=1` asks for the reference path.
pub fn fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TELLUDA_SCALAR").is_none() && crate::simd::available())
}

/// The integer path multiplies packed weight codes by activations quantized to 8 bits per
/// block of 32, as llama.cpp's CPU kernels do. `TELLUDA_F32=1` keeps activations in single precision.
pub fn int8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| fast_enabled() && std::env::var_os("TELLUDA_F32").is_none())
}

/// One weight row against every activation column, on the integer path.
#[allow(clippy::too_many_arguments)]
#[inline]
fn row_dots_i8(ty: Ty, src: &[u8], wq: &mut [i8], s16: &mut [f32], m32: &mut [f32], act: &crate::simd::ActQ, n_in: usize, o: &mut [f32]) {
    let nb = n_in / 32;
    if crate::simd::supports_raw(ty) {
        // The file already stores bytes or nibbles: multiply without a decode step.
        // The first `nb` entries of `s16` serve as the per-block scales.
        // SAFETY: `int8_enabled` is set only after the CPU features were detected.
        let has_min = unsafe { crate::simd::raw_scales(ty, src, &mut s16[..nb], m32) };
        for (t, v) in o.iter_mut().enumerate() {
            let (sx, xq) = (&act.scale[t * nb..(t + 1) * nb], &act.q[t * n_in..(t + 1) * n_in]);
            // SAFETY: `int8_enabled` is set only after the CPU features were detected.
            let mut d = unsafe { crate::simd::dot_raw(ty, src, &s16[..nb], xq, sx) };
            if has_min {
                let sums = &act.sum[t * nb..(t + 1) * nb];
                d -= m32.iter().zip(sx).zip(sums).map(|((m, s), q)| m * s * q).sum::<f32>();
            }
            *v = d;
        }
        return;
    }
    // SAFETY: `int8_enabled` is set only after the CPU features were detected.
    let has_min = unsafe { crate::simd::row_i8(ty, src, wq, s16, m32) };
    for (t, v) in o.iter_mut().enumerate() {
        let (sx, xq) = (&act.scale[t * nb..(t + 1) * nb], &act.q[t * n_in..(t + 1) * n_in]);
        let mut d = unsafe { crate::simd::dot_i8(wq, s16, xq, sx) };
        if has_min {
            let sums = &act.sum[t * nb..(t + 1) * nb];
            d -= m32.iter().zip(sx).zip(sums).map(|((m, s), q)| m * s * q).sum::<f32>();
        }
        *v = d;
    }
}

#[inline]
fn decode(ty: Ty, src: &[u8], buf: &mut [f32], fast: bool) {
    if fast && crate::simd::supports(ty) {
        // SAFETY: `fast` is set only after the CPU features were detected.
        unsafe { crate::simd::decode_row(ty, src, buf) }
    } else {
        dequant_row(ty, src, buf);
    }
}

#[inline]
fn fdot(a: &[f32], b: &[f32], fast: bool) -> f32 {
    if fast {
        // SAFETY: as above.
        unsafe { crate::simd::dot(a, b) }
    } else {
        dot(a, b)
    }
}

/// Largest difference between the AVX2 and the scalar decoder over the first rows of a tensor.
pub fn decoder_deviation(w: &Tensor, n_rows: usize) -> f32 {
    if !(crate::simd::available() && crate::simd::supports(w.ty)) {
        return 0.0;
    }
    let n_in = w.n_in();
    let (mut a, mut b) = (vec![0.0f32; n_in], vec![0.0f32; n_in]);
    let mut worst = 0.0f32;
    for r in 0..n_rows.min(w.n_rows()) {
        dequant_row(w.ty, w.row(r), &mut a);
        unsafe { crate::simd::decode_row(w.ty, w.row(r), &mut b) };
        worst = a.iter().zip(&b).fold(worst, |m, (x, y)| m.max((x - y).abs()));
    }
    worst
}

/// Computes `out[t * n_rows + r] = row(row0 + r) . xs[t]` for `t < n_cols`.
///
/// `xs` holds `n_cols` vectors of the tensor's row length. Each row is decoded once and
/// reused for every column, so a prompt batch pays for the decode only once.
pub fn matmul(w: &Tensor, row0: usize, n_rows: usize, xs: &[f32], n_cols: usize, out: &mut [f32]) {
    let n_in = w.n_in();
    assert_eq!(xs.len(), n_in * n_cols, "matmul input size");
    assert_eq!(out.len(), n_rows * n_cols, "matmul output size");
    assert!(row0 + n_rows <= w.n_rows(), "matmul row range");
    // A prompt step can carry hundreds of columns. Their quantized activations then exceed the
    // per-core cache, so wide products run as several passes over column chunks.
    // At most 63 columns reach a kernel: 42 plus the half chunk that is not split off.
    let chunk = match col_chunk() {
        0 => 42,
        c => c.min(42),
    };
    if n_cols > chunk + chunk / 2 {
        for (xc, oc) in xs.chunks(chunk * n_in).zip(out.chunks_mut(chunk * n_rows)) {
            matmul(w, row0, n_rows, xc, xc.len() / n_in, oc);
        }
        return;
    }
    let ty = w.ty;
    let fast = fast_enabled();
    let rb = w.row_bytes();
    if int8_enabled() && crate::simd::supports_i8(ty) && n_in % 32 == 0 {
        let nb = n_in / 32;
        let bytes = &w.bytes()[row0 * rb..(row0 + n_rows) * rb];
        // Each row task writes its cells of the column-major output directly, so no
        // temporary is allocated, zeroed and transposed on one thread while the others wait.
        let dst = OutPtr(out.as_mut_ptr());
        if let Some(m) = k_mat(w) {
            // Integer block scales: activations get one scale per 256 values.
            let act = crate::simd::quantize_blocks(xs, 256);
            let nk = n_in / 256;
            (row0..row0 + n_rows).into_par_iter().with_min_len(8).for_each_init(
                || vec![0.0f32; n_cols],
                |o, row| {
                    let (wq, ms, ds) = (&m.w[row * n_in..(row + 1) * n_in], &m.m[row * nk * 16..(row + 1) * nk * 16], &m.d[row * nk..(row + 1) * nk]);
                    let dst = dst;
                    // SAFETY: the CPU features were detected, the chunking above keeps the column
                    // count at 64 or less, and (t, row) is unique to this task.
                    unsafe {
                        if n_cols >= 12 {
                            // Many columns, as in a prompt step: the block-outer form keeps the row in registers.
                            crate::simd::dots_k(wq, ms, ds, &act.q, &act.scale, o);
                        } else {
                            // Few columns, as in a decode step: one pass per column measured faster.
                            for (t, v) in o.iter_mut().enumerate() {
                                *v = crate::simd::dot_k(wq, ms, ds, &act.q[t * n_in..(t + 1) * n_in], &act.scale[t * nk..(t + 1) * nk]);
                            }
                        }
                        for (t, v) in o.iter().enumerate() {
                            *dst.0.add(t * n_rows + row - row0) = *v;
                        }
                    }
                },
            );
            return;
        }
        let act = crate::simd::quantize_cols(xs);
        bytes.par_chunks_exact(rb).enumerate().with_min_len(8).for_each_init(
            || (vec![0i8; n_in], vec![0.0f32; n_in / 16], vec![0.0f32; nb], vec![0.0f32; n_cols]),
            |(wq, s16, m32, o), (r, src)| {
                row_dots_i8(ty, src, wq, s16, m32, &act, n_in, o);
                let dst = dst;
                for (t, v) in o.iter().enumerate() {
                    // SAFETY: (t, r) is unique to this task and inside `out`.
                    unsafe { *dst.0.add(t * n_rows + r) = *v };
                }
            },
        );
        return;
    }
    let bytes = &w.bytes()[row0 * rb..(row0 + n_rows) * rb];
    if n_cols == 1 {
        out.par_iter_mut().zip(bytes.par_chunks_exact(rb)).with_min_len(8).for_each_init(
            || vec![0.0f32; n_in],
            |buf, (o, src)| {
                decode(ty, src, buf, fast);
                *o = fdot(buf, xs, fast);
            },
        );
        return;
    }
    let dst = OutPtr(out.as_mut_ptr());
    bytes.par_chunks_exact(rb).enumerate().with_min_len(8).for_each_init(
        || vec![0.0f32; n_in],
        |buf, (r, src)| {
            decode(ty, src, buf, fast);
            let dst = dst;
            for t in 0..n_cols {
                // SAFETY: (t, r) is unique to this task and inside `out`.
                unsafe { *dst.0.add(t * n_rows + r) = fdot(buf, &xs[t * n_in..(t + 1) * n_in], fast) };
            }
        },
    );
}

/// Reference product in single precision from the scalar decoders, for checks of other kernels.
pub fn matmul_exact(w: &Tensor, row0: usize, n_rows: usize, xs: &[f32], n_cols: usize, out: &mut [f32]) {
    let n_in = w.n_in();
    let mut buf = vec![0.0f32; n_in];
    for r in 0..n_rows {
        dequant_row(w.ty, w.row(row0 + r), &mut buf);
        for t in 0..n_cols {
            out[t * n_rows + r] = dot(&buf, &xs[t * n_in..(t + 1) * n_in]);
        }
    }
}

/// `matmul` on the calling thread only, for callers that already run one task per core.
pub fn matmul_st(w: &Tensor, row0: usize, n_rows: usize, xs: &[f32], n_cols: usize, out: &mut [f32]) {
    let n_in = w.n_in();
    let (ty, fast, rb) = (w.ty, fast_enabled(), w.row_bytes());
    let bytes = &w.bytes()[row0 * rb..(row0 + n_rows) * rb];
    if int8_enabled() && crate::simd::supports_i8(ty) && n_in % 32 == 0 {
        let act = crate::simd::quantize_cols(xs);
        let (mut wq, mut s16, mut m32) = (vec![0i8; n_in], vec![0.0f32; n_in / 16], vec![0.0f32; n_in / 32]);
        let mut o = vec![0.0f32; n_cols];
        for (r, src) in bytes.chunks_exact(rb).enumerate() {
            row_dots_i8(ty, src, &mut wq, &mut s16, &mut m32, &act, n_in, &mut o);
            for t in 0..n_cols {
                out[t * n_rows + r] = o[t];
            }
        }
        return;
    }
    let mut buf = vec![0.0f32; n_in];
    for (r, src) in bytes.chunks_exact(rb).enumerate() {
        decode(ty, src, &mut buf, fast);
        for t in 0..n_cols {
            out[t * n_rows + r] = fdot(&buf, &xs[t * n_in..(t + 1) * n_in], fast);
        }
    }
}

/// Rows of an IQ3 weight repacked to 4-bit codes. IQ3 values are one of eight magnitudes with
/// a sign, so the repack is exact, and it decodes with a byte shuffle where the file format
/// needs a table lookup per four values. Block scales stay as the file's 4-bit code per 32
/// values and one float per 256, because the experts are limited by the bytes they read.
pub struct NibMat {
    nib: Vec<u8>,
    k: Vec<u8>,
    d: Vec<f32>,
    ktab: [f32; 16],
    table: [i8; 16],
    n_in: usize,
    n_rows: usize,
}

impl NibMat {
    /// Whether the weight format can be repacked.
    pub fn supports(ty: Ty) -> bool {
        // IQ4_XS could be cached the same way, but it measured no faster than reading the
        // file bytes directly and it costs 2 GB more memory.
        matches!(ty, Ty::Iq3Xxs | Ty::Iq3S)
    }

    pub fn bytes(&self) -> usize {
        self.nib.len() + self.k.len() + self.d.len() * 4
    }

    /// Repacks `n_rows` rows starting at `row0`. Returns `None` when the CPU or the format does not fit.
    pub fn build(w: &Tensor, row0: usize, n_rows: usize) -> Option<Self> {
        if !int8_enabled() || !Self::supports(w.ty) || w.n_in() % 256 != 0 {
            return None;
        }
        let n_in = w.n_in();
        let xxs = w.ty == Ty::Iq3Xxs;
        // Magnitude to level: IQ3_XXS holds 4, 12, ..., 52, 62 and IQ3_S holds 1, 3, ..., 15.
        let (levels, shift): ([i8; 8], u32) = if xxs { ([4, 12, 20, 28, 36, 44, 52, 62], 3) } else { ([1, 3, 5, 7, 9, 11, 13, 15], 1) };
        let mut table = [0i8; 16];
        for (i, l) in levels.iter().enumerate() {
            table[i] = *l;
            table[i + 8] = -*l;
        }
        // Block scale = d * ktab[code]: (0.5 + code) / 2 for IQ3_XXS and 1 + 2 * code for IQ3_S.
        let mut ktab = [0.0f32; 16];
        for (c, v) in ktab.iter_mut().enumerate() {
            *v = if xxs { (0.5 + c as f32) * 0.5 } else { 1.0 + 2.0 * c as f32 };
        }
        let (nb, nk) = (n_in / 32, n_in / 256);
        let mut nib = vec![0u8; n_rows * n_in / 2];
        let mut k = vec![0u8; n_rows * nb];
        let mut d = vec![0.0f32; n_rows * nk];
        let (mut wq, mut s16, mut m32) = (vec![0i8; n_in], vec![0.0f32; n_in / 16], vec![0.0f32; nb]);
        let block = if xxs { 98 } else { 110 };
        for r in 0..n_rows {
            let src = w.row(row0 + r);
            // SAFETY: `int8_enabled` implies the CPU features.
            unsafe { crate::simd::row_i8(w.ty, src, &mut wq, &mut s16, &mut m32) };
            let code = |v: i8| -> u8 {
                let level = (v.unsigned_abs() >> shift) as u8;
                level | if v < 0 { 8 } else { 0 }
            };
            for b in 0..nb {
                let o = &mut nib[r * n_in / 2 + 16 * b..r * n_in / 2 + 16 * b + 16];
                for j in 0..16 {
                    o[j] = code(wq[32 * b + j]) | (code(wq[32 * b + 16 + j]) << 4);
                }
            }
            for (kb, blk) in src.chunks_exact(block).enumerate() {
                d[r * nk + kb] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for ib in 0..8 {
                    k[r * nb + 8 * kb + ib] = if xxs {
                        blk[66 + 4 * ib + 3] >> 4
                    } else {
                        let sc = blk[106 + ib / 2];
                        if ib % 2 == 0 { sc & 0xf } else { sc >> 4 }
                    };
                }
            }
        }
        Some(NibMat { nib, k, d, ktab, table, n_in, n_rows })
    }

    pub fn view(&self) -> NibRef<'_> {
        NibRef { nib: &self.nib, k: &self.k, d: &self.d, ktab: self.ktab, table: self.table, n_in: self.n_in, n_rows: self.n_rows }
    }

    /// `out[t * n_rows + r] = row(r) . column(t)` for quantized activation columns.
    pub fn matmul(&self, act: &crate::simd::ActQ, n_cols: usize, out: &mut [f32], parallel: bool) {
        self.view().matmul(act, n_cols, out, parallel)
    }
}

/// Borrowed 4-bit rows.
#[derive(Clone, Copy)]
pub struct NibRef<'a> {
    pub nib: &'a [u8],
    pub k: &'a [u8],
    pub d: &'a [f32],
    pub ktab: [f32; 16],
    pub table: [i8; 16],
    pub n_in: usize,
    pub n_rows: usize,
}

impl NibRef<'_> {
    /// `out[t * n_rows + r] = row(r) . column(t)` for quantized activation columns.
    pub fn matmul(&self, act: &crate::simd::ActQ, n_cols: usize, out: &mut [f32], parallel: bool) {
        let (n_in, nb, nk) = (self.n_in, self.n_in / 32, self.n_in / 256);
        let row = |r: usize, t: usize| -> f32 {
            // SAFETY: 4-bit rows exist only when the CPU features were detected.
            unsafe {
                crate::simd::dot_nib(
                    &self.nib[r * n_in / 2..(r + 1) * n_in / 2],
                    &self.k[r * nb..(r + 1) * nb],
                    &self.d[r * nk..(r + 1) * nk],
                    &self.ktab,
                    &self.table,
                    &act.q[t * n_in..(t + 1) * n_in],
                    &act.scale[t * nb..(t + 1) * nb],
                )
            }
        };
        if n_cols == 1 && parallel {
            out.par_iter_mut().enumerate().with_min_len(64).for_each(|(r, o)| *o = row(r, 0));
        } else {
            // Row outside, column inside: the row's codes stay in the nearest cache for all columns.
            for r in 0..self.n_rows {
                for t in 0..n_cols {
                    out[t * self.n_rows + r] = row(r, t);
                }
            }
        }
    }
}

/// Decodes whole rows of a tensor into `out`, one after another.
pub fn rows(w: &Tensor, idx: &[usize], out: &mut [f32]) {
    let n_in = w.n_in();
    for (o, &r) in out.chunks_exact_mut(n_in).zip(idx) {
        dequant_row(w.ty, w.row(r), o);
    }
}
