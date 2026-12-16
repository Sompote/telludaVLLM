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

/// AVX2 kernels are used when the CPU has them, unless `TELLUDA_SCALAR=1` asks for the reference path.
pub fn fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TELLUDA_SCALAR").is_none() && crate::simd::available())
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
    let ty = w.ty;
    let fast = fast_enabled();
    let rb = w.row_bytes();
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
    let mut tmp = vec![0.0f32; n_rows * n_cols];
    tmp.par_chunks_exact_mut(n_cols).zip(bytes.par_chunks_exact(rb)).with_min_len(8).for_each_init(
        || vec![0.0f32; n_in],
        |buf, (o, src)| {
            decode(ty, src, buf, fast);
            for (t, v) in o.iter_mut().enumerate() {
                *v = fdot(buf, &xs[t * n_in..(t + 1) * n_in], fast);
            }
        },
    );
    for r in 0..n_rows {
        for t in 0..n_cols {
            out[t * n_rows + r] = tmp[r * n_cols + t];
        }
    }
}

/// `matmul` on the calling thread only, for callers that already run one task per core.
pub fn matmul_st(w: &Tensor, row0: usize, n_rows: usize, xs: &[f32], n_cols: usize, out: &mut [f32]) {
    let n_in = w.n_in();
    let (ty, fast, rb) = (w.ty, fast_enabled(), w.row_bytes());
    let bytes = &w.bytes()[row0 * rb..(row0 + n_rows) * rb];
    let mut buf = vec![0.0f32; n_in];
    for (r, src) in bytes.chunks_exact(rb).enumerate() {
        decode(ty, src, &mut buf, fast);
        for t in 0..n_cols {
            out[t * n_rows + r] = fdot(&buf, &xs[t * n_in..(t + 1) * n_in], fast);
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
