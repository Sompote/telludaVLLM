//! AVX2 row decoders for the formats on the hot path: IQ3_XXS and IQ3_S (routed experts),
//! Q8_0 and Q6_K (dense projections). Each writes the same values as the scalar decoder in
//! `quant.rs`, which stays as the reference and the fallback.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use crate::gguf::Ty;
use crate::quant::f16_to_f32;
use crate::tables::{IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};

/// For a byte of sign bits, eight lanes that hold the float sign bit where the bit is set.
static SIGN_LANES: [[u32; 8]; 256] = {
    let mut t = [[0u32; 8]; 256];
    let mut b = 0;
    while b < 256 {
        let mut j = 0;
        while j < 8 {
            if b & (1 << j) != 0 {
                t[b][j] = 0x8000_0000;
            }
            j += 1;
        }
        b += 1;
    }
    t
};

pub fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
}

/// Half to single precision with the CPU's conversion instruction.
#[inline]
#[target_feature(enable = "f16c")]
unsafe fn half(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

/// Eight table entries by ordinary loads. The gather instruction is far slower on Intel
/// CPUs that carry the Gather Data Sampling mitigation, which includes this one.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn lookup8(table: *const i32, idx: *const u8, high: u32) -> __m256i {
    unsafe {
        let e = |k: usize| *table.add(*idx.add(k) as usize | (((high >> k) & 1) << 8) as usize);
        _mm256_setr_epi32(e(0), e(1), e(2), e(3), e(4), e(5), e(6), e(7))
    }
}

/// Whether `decode_row` handles the format.
pub fn supports(ty: Ty) -> bool {
    matches!(ty, Ty::Iq3Xxs | Ty::Iq3S | Ty::Q8_0 | Ty::Q6K)
}

/// # Safety
/// The CPU must support AVX2 and FMA, `src` must hold whole blocks and `out` their values.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn decode_row(ty: Ty, src: &[u8], out: &mut [f32]) {
    unsafe {
        match ty {
            Ty::Iq3Xxs => iq3_xxs(src, out),
            Ty::Iq3S => iq3_s(src, out),
            Ty::Q8_0 => q8_0(src, out),
            Ty::Q6K => q6_k(src, out),
            _ => unreachable!("no AVX2 decoder for {ty:?}"),
        }
    }
}

/// Writes 32 values: grid magnitudes `mags`, one sign byte per eight values, scale `db`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn emit32(mags: __m256i, signs: [u8; 4], db: f32, out: *mut f32) {
    unsafe {
        let mut bytes = [0u8; 32];
        _mm256_storeu_si256(bytes.as_mut_ptr().cast(), mags);
        let scale = _mm256_set1_ps(db);
        for l in 0..4 {
            let m = _mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes.as_ptr().add(8 * l).cast()));
            let v = _mm256_mul_ps(_mm256_cvtepi32_ps(m), scale);
            let s = _mm256_loadu_ps(SIGN_LANES[signs[l] as usize].as_ptr().cast());
            _mm256_storeu_ps(out.add(8 * l), _mm256_xor_ps(v, s));
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn iq3_xxs(src: &[u8], out: &mut [f32]) {
    unsafe {
        let grid = IQ3XXS_GRID.as_ptr().cast::<i32>();
        for (y, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(98)) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = blk.as_ptr().add(2);
            let ss = blk.as_ptr().add(66);
            for ib in 0..8 {
                let aux = ss.add(4 * ib).cast::<u32>().read_unaligned();
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                let mags = lookup8(grid, qs.add(8 * ib), 0);
                let signs = [
                    KSIGNS_IQ2XS[(aux & 127) as usize],
                    KSIGNS_IQ2XS[((aux >> 7) & 127) as usize],
                    KSIGNS_IQ2XS[((aux >> 14) & 127) as usize],
                    KSIGNS_IQ2XS[((aux >> 21) & 127) as usize],
                ];
                emit32(mags, signs, db, y.as_mut_ptr().add(32 * ib));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn iq3_s(src: &[u8], out: &mut [f32]) {
    unsafe {
        let grid = IQ3S_GRID.as_ptr().cast::<i32>();
        for (y, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(110)) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = blk.as_ptr().add(2);
            let qh = &blk[66..74];
            let signs = &blk[74..106];
            let scales = &blk[106..110];
            for ib in 0..8 {
                let s = scales[ib / 2];
                let db = d * (1 + 2 * (if ib % 2 == 0 { s & 0xf } else { s >> 4 }) as i32) as f32;
                // Bit k of qh is the ninth index bit of the k-th grid entry.
                let mags = lookup8(grid, qs.add(8 * ib), qh[ib] as u32);
                let sg = [signs[4 * ib], signs[4 * ib + 1], signs[4 * ib + 2], signs[4 * ib + 3]];
                emit32(mags, sg, db, y.as_mut_ptr().add(32 * ib));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q8_0(src: &[u8], out: &mut [f32]) {
    unsafe {
        for (y, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
            let d = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
            for l in 0..4 {
                let q = _mm256_cvtepi8_epi32(_mm_loadl_epi64(blk.as_ptr().add(2 + 8 * l).cast()));
                _mm256_storeu_ps(y.as_mut_ptr().add(8 * l), _mm256_mul_ps(_mm256_cvtepi32_ps(q), d));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q6_k(src: &[u8], out: &mut [f32]) {
    unsafe {
        let low4 = _mm256_set1_epi8(0x0f);
        let two = _mm256_set1_epi8(3);
        let bias = _mm256_set1_epi8(32);
        for (y, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            let sc = &blk[192..208];
            for n in 0..2 {
                // 128 values from 64 low-nibble bytes and 32 bytes of two-bit high parts.
                let la = _mm256_loadu_si256(blk.as_ptr().add(64 * n).cast());
                let lb = _mm256_loadu_si256(blk.as_ptr().add(64 * n + 32).cast());
                let h = _mm256_loadu_si256(blk.as_ptr().add(128 + 32 * n).cast());
                let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(h, two));
                let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(h), two));
                let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(h), two));
                let h4 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(h), two));
                let q = [
                    _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(la, low4), h1), bias),
                    _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(lb, low4), h2), bias),
                    _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(la), low4), h3), bias),
                    _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(lb), low4), h4), bias),
                ];
                for (part, qv) in q.iter().enumerate() {
                    let mut bytes = [0i8; 32];
                    _mm256_storeu_si256(bytes.as_mut_ptr().cast(), *qv);
                    for half in 0..2 {
                        // Sixteen values share one signed sub-scale.
                        let scale = _mm256_set1_ps(d * (sc[8 * n + 2 * part + half] as i8) as f32);
                        for k in 0..2 {
                            let off = 16 * half + 8 * k;
                            let v = _mm256_cvtepi8_epi32(_mm_loadl_epi64(bytes.as_ptr().add(off).cast()));
                            _mm256_storeu_ps(y.as_mut_ptr().add(128 * n + 32 * part + off), _mm256_mul_ps(_mm256_cvtepi32_ps(v), scale));
                        }
                    }
                }
            }
        }
    }
}

/// # Safety
/// The CPU must support AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0;
        while i + 32 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 16)), _mm256_loadu_ps(pb.add(i + 16)), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 24)), _mm256_loadu_ps(pb.add(i + 24)), s3);
            i += 32;
        }
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            i += 8;
        }
        let s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        let lo = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
        let lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        let mut r = _mm_cvtss_f32(_mm_add_ss(lo, _mm_shuffle_ps::<1>(lo, lo)));
        while i < n {
            r += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        r
    }
}

// ---- Integer path ---------------------------------------------------------------------------
// Weights stay signed bytes with one float scale per 16 values, and activations are quantized
// to signed bytes with one scale per 32 values. A product of 32 values is then two integer
// instructions, and no row is ever expanded to floats.

/// For a byte of sign bits, eight bytes that are 0xFF where the bit is set.
static SIGN_BYTES: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut b = 0;
    while b < 256 {
        let mut j = 0;
        while j < 8 {
            if b & (1 << j) != 0 {
                t[b] |= 0xFFu64 << (8 * j);
            }
            j += 1;
        }
        b += 1;
    }
    t
};

/// Activation columns as signed bytes: `q[c * n_in + i]`, with a scale and the sum of the
/// codes for every block of 32 values.
pub struct ActQ {
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub sum: Vec<f32>,
}

pub fn quantize_cols(xs: &[f32]) -> ActQ {
    quantize_blocks(xs, 32)
}

/// Quantizes with one scale per `block` values, a multiple of 32. `sum` is filled for blocks of 32 only.
pub fn quantize_blocks(xs: &[f32], block: usize) -> ActQ {
    if block != 32 {
        let nb = xs.len() / block;
        let mut q = vec![0i8; xs.len()];
        let mut scale = vec![0.0f32; nb];
        for (b, (x, o)) in xs.chunks_exact(block).zip(q.chunks_exact_mut(block)).enumerate() {
            let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if amax == 0.0 {
                continue;
            }
            let d = amax / 127.0;
            scale[b] = d;
            if available() {
                // SAFETY: the CPU features were detected.
                unsafe { round_to_i8(x, 1.0 / d, o) };
            } else {
                let inv = 1.0 / d;
                for (v, c) in x.iter().zip(o.iter_mut()) {
                    *c = (v * inv).round() as i8;
                }
            }
        }
        return ActQ { q, scale, sum: Vec::new() };
    }
    let nb = xs.len() / 32;
    let mut q = vec![0i8; xs.len()];
    let (mut scale, mut sum) = (vec![0.0f32; nb], vec![0.0f32; nb]);
    if available() {
        // SAFETY: the CPU features were detected, and the slices cover whole blocks of 32.
        unsafe { quantize_avx2(xs, &mut q, &mut scale, &mut sum) };
        return ActQ { q, scale, sum };
    }
    for (b, (x, o)) in xs.chunks_exact(32).zip(q.chunks_exact_mut(32)).enumerate() {
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if amax == 0.0 {
            continue;
        }
        let d = amax / 127.0;
        let inv = 1.0 / d;
        let mut s = 0i32;
        for (v, c) in x.iter().zip(o.iter_mut()) {
            let r = (v * inv).round() as i32;
            *c = r as i8;
            s += r;
        }
        scale[b] = d;
        sum[b] = s as f32;
    }
    ActQ { q, scale, sum }
}

/// `o[i] = round(x[i] * inv)`, half away from zero, for whole groups of 32.
#[target_feature(enable = "avx2,fma")]
unsafe fn round_to_i8(x: &[f32], inv: f32, o: &mut [i8]) {
    unsafe {
        let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
        let half = _mm256_set1_ps(0.5);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let inv = _mm256_set1_ps(inv);
        let r = |p: *const f32| -> __m256i {
            let t = _mm256_mul_ps(_mm256_loadu_ps(p), inv);
            _mm256_cvttps_epi32(_mm256_add_ps(t, _mm256_or_ps(_mm256_and_ps(t, sign_mask), half)))
        };
        for b in 0..x.len() / 32 {
            let p = x.as_ptr().add(32 * b);
            let bytes = _mm256_packs_epi16(_mm256_packs_epi32(r(p), r(p.add(8))), _mm256_packs_epi32(r(p.add(16)), r(p.add(24))));
            _mm256_storeu_si256(o.as_mut_ptr().add(32 * b).cast(), _mm256_permutevar8x32_epi32(bytes, order));
        }
    }
}

/// The scalar loop of `quantize_cols` on eight values at a time, rounding half away from zero.
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_avx2(xs: &[f32], q: &mut [i8], scale: &mut [f32], sum: &mut [f32]) {
    unsafe {
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
        let half = _mm256_set1_ps(0.5);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for b in 0..scale.len() {
            let p = xs.as_ptr().add(32 * b);
            let v = [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)), _mm256_loadu_ps(p.add(16)), _mm256_loadu_ps(p.add(24))];
            let m = _mm256_max_ps(
                _mm256_max_ps(_mm256_and_ps(v[0], abs_mask), _mm256_and_ps(v[1], abs_mask)),
                _mm256_max_ps(_mm256_and_ps(v[2], abs_mask), _mm256_and_ps(v[3], abs_mask)),
            );
            let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2)));
            if amax == 0.0 {
                continue;
            }
            let d = amax / 127.0;
            let inv = _mm256_set1_ps(1.0 / d);
            let r = |x: __m256| -> __m256i {
                let t = _mm256_mul_ps(x, inv);
                _mm256_cvttps_epi32(_mm256_add_ps(t, _mm256_or_ps(_mm256_and_ps(t, sign_mask), half)))
            };
            let (r0, r1, r2, r3) = (r(v[0]), r(v[1]), r(v[2]), r(v[3]));
            let bytes = _mm256_packs_epi16(_mm256_packs_epi32(r0, r1), _mm256_packs_epi32(r2, r3));
            _mm256_storeu_si256(q.as_mut_ptr().add(32 * b).cast(), _mm256_permutevar8x32_epi32(bytes, order));
            let t = _mm256_add_epi32(_mm256_add_epi32(r0, r1), _mm256_add_epi32(r2, r3));
            let t4 = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
            let t2 = _mm_add_epi32(t4, _mm_shuffle_epi32::<0b0100_1110>(t4));
            let total = _mm_cvtsi128_si32(_mm_add_epi32(t2, _mm_shuffle_epi32::<0b0000_0001>(t2)));
            scale[b] = d;
            sum[b] = total as f32;
        }
    }
}

/// Whether `row_i8` handles the format.
pub fn supports_i8(ty: Ty) -> bool {
    matches!(ty, Ty::Q8_0 | Ty::Q6K | Ty::Iq3Xxs | Ty::Iq3S | Ty::Iq4Xs | Ty::Q4K)
}

/// Decodes a row to signed bytes `w`, one scale per 16 values `s16`, and for Q4_K one offset
/// per 32 values `m32` (value = scale * code - offset). Returns whether offsets are in use.
///
/// # Safety
/// The CPU must support AVX2, `src` must hold whole blocks and the outputs their values.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn row_i8(ty: Ty, src: &[u8], w: &mut [i8], s16: &mut [f32], m32: &mut [f32]) -> bool {
    unsafe {
        let wp = w.as_mut_ptr().cast::<u8>();
        match ty {
            Ty::Q8_0 => {
                for (b, blk) in src.chunks_exact(34).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    std::ptr::copy_nonoverlapping(blk.as_ptr().add(2), wp.add(32 * b), 32);
                    s16[2 * b] = d;
                    s16[2 * b + 1] = d;
                }
                false
            }
            Ty::Q6K => {
                let low4 = _mm256_set1_epi8(0x0f);
                let two = _mm256_set1_epi8(3);
                let bias = _mm256_set1_epi8(32);
                for (b, blk) in src.chunks_exact(210).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                    for (g, sc) in blk[192..208].iter().enumerate() {
                        s16[16 * b + g] = d * (*sc as i8) as f32;
                    }
                    for n in 0..2 {
                        let la = _mm256_loadu_si256(blk.as_ptr().add(64 * n).cast());
                        let lb = _mm256_loadu_si256(blk.as_ptr().add(64 * n + 32).cast());
                        let h = _mm256_loadu_si256(blk.as_ptr().add(128 + 32 * n).cast());
                        let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(h, two));
                        let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(h), two));
                        let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(h), two));
                        let h4 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(h), two));
                        let o = wp.add(256 * b + 128 * n);
                        _mm256_storeu_si256(o.cast(), _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(la, low4), h1), bias));
                        _mm256_storeu_si256(o.add(32).cast(), _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(lb, low4), h2), bias));
                        _mm256_storeu_si256(o.add(64).cast(), _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(la), low4), h3), bias));
                        _mm256_storeu_si256(o.add(96).cast(), _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(lb), low4), h4), bias));
                    }
                }
                false
            }
            Ty::Iq3Xxs => {
                let grid = IQ3XXS_GRID.as_ptr().cast::<i32>();
                for (b, blk) in src.chunks_exact(98).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let qs = blk.as_ptr().add(2);
                    let ss = blk.as_ptr().add(66);
                    for ib in 0..8 {
                        let aux = ss.add(4 * ib).cast::<u32>().read_unaligned();
                        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                        let mags = lookup8(grid, qs.add(8 * ib), 0);
                        let m = _mm256_set_epi64x(
                            SIGN_BYTES[KSIGNS_IQ2XS[((aux >> 21) & 127) as usize] as usize] as i64,
                            SIGN_BYTES[KSIGNS_IQ2XS[((aux >> 14) & 127) as usize] as usize] as i64,
                            SIGN_BYTES[KSIGNS_IQ2XS[((aux >> 7) & 127) as usize] as usize] as i64,
                            SIGN_BYTES[KSIGNS_IQ2XS[(aux & 127) as usize] as usize] as i64,
                        );
                        let k = 8 * b + ib;
                        _mm256_storeu_si256(wp.add(32 * k).cast(), _mm256_sub_epi8(_mm256_xor_si256(mags, m), m));
                        s16[2 * k] = db;
                        s16[2 * k + 1] = db;
                    }
                }
                false
            }
            Ty::Iq3S => {
                let grid = IQ3S_GRID.as_ptr().cast::<i32>();
                for (b, blk) in src.chunks_exact(110).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let qs = blk.as_ptr().add(2);
                    let (qh, signs, scales) = (&blk[66..74], &blk[74..106], &blk[106..110]);
                    for ib in 0..8 {
                        let s = scales[ib / 2];
                        let db = d * (1 + 2 * (if ib % 2 == 0 { s & 0xf } else { s >> 4 }) as i32) as f32;
                        let mags = lookup8(grid, qs.add(8 * ib), qh[ib] as u32);
                        let m = _mm256_set_epi64x(
                            SIGN_BYTES[signs[4 * ib + 3] as usize] as i64,
                            SIGN_BYTES[signs[4 * ib + 2] as usize] as i64,
                            SIGN_BYTES[signs[4 * ib + 1] as usize] as i64,
                            SIGN_BYTES[signs[4 * ib] as usize] as i64,
                        );
                        let k = 8 * b + ib;
                        _mm256_storeu_si256(wp.add(32 * k).cast(), _mm256_sub_epi8(_mm256_xor_si256(mags, m), m));
                        s16[2 * k] = db;
                        s16[2 * k + 1] = db;
                    }
                }
                false
            }
            Ty::Iq4Xs => {
                let kv = _mm_loadu_si128(crate::tables::KVALUES_IQ4NL.as_ptr().cast());
                let low4 = _mm_set1_epi8(0x0f);
                for (b, blk) in src.chunks_exact(136).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let scales_h = u16::from_le_bytes([blk[2], blk[3]]) as u32;
                    let scales_l = &blk[4..8];
                    for ib in 0..8 {
                        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                        let dl = d * (ls - 32) as f32;
                        let q = _mm_loadu_si128(blk.as_ptr().add(8 + 16 * ib).cast());
                        let k = 8 * b + ib;
                        _mm_storeu_si128(wp.add(32 * k).cast(), _mm_shuffle_epi8(kv, _mm_and_si128(q, low4)));
                        _mm_storeu_si128(wp.add(32 * k + 16).cast(), _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16::<4>(q), low4)));
                        s16[2 * k] = dl;
                        s16[2 * k + 1] = dl;
                    }
                }
                false
            }
            Ty::Q4K => {
                let low4 = _mm256_set1_epi8(0x0f);
                for (b, blk) in src.chunks_exact(144).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                    let scales = &blk[4..16];
                    let scale_min = |j: usize| -> (u8, u8) {
                        if j < 4 {
                            (scales[j] & 63, scales[j + 4] & 63)
                        } else {
                            ((scales[j + 4] & 0xf) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
                        }
                    };
                    for j in 0..4 {
                        let q = _mm256_loadu_si256(blk.as_ptr().add(16 + 32 * j).cast());
                        let o = wp.add(256 * b + 64 * j);
                        _mm256_storeu_si256(o.cast(), _mm256_and_si256(q, low4));
                        _mm256_storeu_si256(o.add(32).cast(), _mm256_and_si256(_mm256_srli_epi16::<4>(q), low4));
                        for half in 0..2 {
                            let (sc, mn) = scale_min(2 * j + half);
                            let k = 8 * b + 2 * j + half;
                            s16[2 * k] = d * sc as f32;
                            s16[2 * k + 1] = d * sc as f32;
                            m32[k] = dmin * mn as f32;
                        }
                    }
                }
                true
            }
            _ => unreachable!("no integer decoder for {ty:?}"),
        }
    }
}

/// `sum_i w[i] * s16[i / 16] * xq[i] * sx[i / 32]`.
///
/// # Safety
/// The CPU must support AVX2 and FMA, and every slice must cover the same whole blocks of 32.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_i8(w: &[i8], s16: &[f32], xq: &[i8], sx: &[f32]) -> f32 {
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for b in 0..w.len() / 32 {
            let wv = _mm256_loadu_si256(w.as_ptr().add(32 * b).cast());
            let xv = _mm256_loadu_si256(xq.as_ptr().add(32 * b).cast());
            // Unsigned magnitude times signed activation: pairs never exceed 16 bits.
            let p = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
            let d = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
            let x = *sx.get_unchecked(b);
            let sc = _mm256_set_m128(_mm_set1_ps(*s16.get_unchecked(2 * b + 1) * x), _mm_set1_ps(*s16.get_unchecked(2 * b) * x));
            acc = _mm256_fmadd_ps(d, sc, acc);
        }
        let lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        _mm_cvtss_f32(_mm_add_ss(lo, _mm_shuffle_ps::<1>(lo, lo)))
    }
}

/// `dot_i8` for a row stored as 4-bit codes: byte `j` of each 16 holds value `j` in its low
/// nibble and value `j + 16` in its high nibble, and `table` maps a code to its signed value.
/// The scale of block `b` of 32 values is `d[b / 8] * ktab[k[b]]`.
///
/// # Safety
/// The CPU must support AVX2 and FMA, and the slices must cover the same whole blocks of 256.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_nib(nib: &[u8], k: &[u8], d: &[f32], ktab: &[f32; 16], table: &[i8; 16], xq: &[i8], sx: &[f32]) -> f32 {
    unsafe {
        let tab = _mm_loadu_si128(table.as_ptr().cast());
        let low4 = _mm_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for b in 0..k.len() {
            let q = _mm_loadu_si128(nib.as_ptr().add(16 * b).cast());
            let lo = _mm_shuffle_epi8(tab, _mm_and_si128(q, low4));
            let hi = _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16::<4>(q), low4));
            let wv = _mm256_set_m128i(hi, lo);
            let xv = _mm256_loadu_si256(xq.as_ptr().add(32 * b).cast());
            let p = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
            let dv = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
            let scale = *d.get_unchecked(b / 8) * *ktab.get_unchecked((*k.get_unchecked(b) & 15) as usize) * *sx.get_unchecked(b);
            acc = _mm256_fmadd_ps(dv, _mm256_set1_ps(scale), acc);
        }
        let lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        _mm_cvtss_f32(_mm_add_ss(lo, _mm_shuffle_ps::<1>(lo, lo)))
    }
}

// ---- Products straight from the file bytes ---------------------------------------------------
// Q8_0 stores signed bytes, and IQ4_XS and Q4_K store 4-bit codes in the layout a byte shuffle
// wants. Their rows therefore need no decode step: only the block scales are read first.

/// Whether `raw_scales` and `dot_raw` handle the format.
pub fn supports_raw(ty: Ty) -> bool {
    matches!(ty, Ty::Q8_0 | Ty::Iq4Xs | Ty::Q4K | Ty::Iq3Xxs | Ty::Iq3S)
}

/// One scale per 32 values, and for Q4_K one offset per 32 values. Returns whether offsets are in use.
///
/// # Safety
/// The CPU must support F16C.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn raw_scales(ty: Ty, src: &[u8], sc: &mut [f32], mn: &mut [f32]) -> bool {
    unsafe {
    match ty {
        Ty::Q8_0 => {
            for (b, blk) in src.chunks_exact(34).enumerate() {
                sc[b] = half(u16::from_le_bytes([blk[0], blk[1]]));
            }
            false
        }
        Ty::Iq4Xs => {
            for (b, blk) in src.chunks_exact(136).enumerate() {
                let d = half(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]) as u32;
                for ib in 0..8 {
                    let ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    sc[8 * b + ib] = d * (ls - 32) as f32;
                }
            }
            false
        }
        Ty::Q4K => {
            for (b, blk) in src.chunks_exact(144).enumerate() {
                let d = half(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = half(u16::from_le_bytes([blk[2], blk[3]]));
                let s = &blk[4..16];
                for j in 0..8 {
                    let (c, m) = if j < 4 { (s[j] & 63, s[j + 4] & 63) } else { ((s[j + 4] & 0xf) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4)) };
                    sc[8 * b + j] = d * c as f32;
                    mn[8 * b + j] = dmin * m as f32;
                }
            }
            true
        }
        // The IQ3 kernels read their scales as they go.
        Ty::Iq3Xxs | Ty::Iq3S => false,
        _ => unreachable!("no raw product for {ty:?}"),
    }
    }
}

/// `sum_i value(i) * xq[i] * sx[i / 32]` with the row's codes read from the file bytes.
/// For Q4_K the offset term is left to the caller.
///
/// # Safety
/// The CPU must support AVX2 and FMA, `src` must hold whole blocks and the slices their values.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_raw(ty: Ty, src: &[u8], sc: &[f32], xq: &[i8], sx: &[f32]) -> f32 {
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let xp = xq.as_ptr();
        macro_rules! step {
            ($w:expr, $b:expr) => {{
                let wv = $w;
                let xv = _mm256_loadu_si256(xp.add(32 * $b).cast());
                let p = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
                let d = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
                acc = _mm256_fmadd_ps(d, _mm256_set1_ps(*sc.get_unchecked($b) * *sx.get_unchecked($b)), acc);
            }};
        }
        match ty {
            Ty::Q8_0 => {
                for b in 0..sc.len() {
                    step!(_mm256_loadu_si256(src.as_ptr().add(34 * b + 2).cast()), b);
                }
            }
            Ty::Iq4Xs => {
                let tab = _mm_loadu_si128(crate::tables::KVALUES_IQ4NL.as_ptr().cast());
                let low4 = _mm_set1_epi8(0x0f);
                for b in 0..sc.len() {
                    let q = _mm_loadu_si128(src.as_ptr().add(136 * (b / 8) + 8 + 16 * (b % 8)).cast());
                    let lo = _mm_shuffle_epi8(tab, _mm_and_si128(q, low4));
                    let hi = _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16::<4>(q), low4));
                    step!(_mm256_set_m128i(hi, lo), b);
                }
            }
            Ty::Q4K => {
                let low4 = _mm256_set1_epi8(0x0f);
                for j in 0..sc.len() / 2 {
                    // 64 values: low nibbles are the first 32, high nibbles the next 32.
                    let q = _mm256_loadu_si256(src.as_ptr().add(144 * (j / 4) + 16 + 32 * (j % 4)).cast());
                    step!(_mm256_and_si256(q, low4), 2 * j);
                    step!(_mm256_and_si256(_mm256_srli_epi16::<4>(q), low4), 2 * j + 1);
                }
            }
            Ty::Iq3Xxs | Ty::Iq3S => {
                // Magnitudes come from one gather per 32 values. The four sign bytes are spread
                // to 32 byte masks in registers and applied to the activations, so the unsigned
                // magnitudes multiply directly.
                let xxs = ty == Ty::Iq3Xxs;
                let grid = if xxs { IQ3XXS_GRID.as_ptr().cast::<i32>() } else { IQ3S_GRID.as_ptr().cast::<i32>() };
                let spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
                let bit = _mm256_set1_epi64x(i64::from_le_bytes([1, 2, 4, 8, 16, 32, 64, 128]));
                let block = if xxs { 98 } else { 110 };
                for b in 0..xq.len() / 32 {
                    let blk = src.as_ptr().add(block * (b / 8));
                    let ib = b % 8;
                    let d = f16_to_f32(blk.cast::<u16>().read_unaligned());
                    let qs = blk.add(2 + 8 * ib);
                    let mut high = 0u32;
                    let (sg, db) = if xxs {
                        let aux = blk.add(66 + 4 * ib).cast::<u32>().read_unaligned();
                        let sg = KSIGNS_IQ2XS[(aux & 127) as usize] as u32
                            | (KSIGNS_IQ2XS[((aux >> 7) & 127) as usize] as u32) << 8
                            | (KSIGNS_IQ2XS[((aux >> 14) & 127) as usize] as u32) << 16
                            | (KSIGNS_IQ2XS[((aux >> 21) & 127) as usize] as u32) << 24;
                        (sg, d * (0.5 + (aux >> 28) as f32) * 0.5)
                    } else {
                        high = *blk.add(66 + ib) as u32;
                        let s = *blk.add(106 + ib / 2);
                        (blk.add(74 + 4 * ib).cast::<u32>().read_unaligned(), d * (1 + 2 * (if ib % 2 == 0 { s & 0xf } else { s >> 4 }) as i32) as f32)
                    };
                    let mags = lookup8(grid, qs, high);
                    let m = _mm256_shuffle_epi8(_mm256_set1_epi32(sg as i32), spread);
                    let m = _mm256_cmpeq_epi8(_mm256_and_si256(m, bit), bit);
                    let xv = _mm256_loadu_si256(xp.add(32 * b).cast());
                    let xs = _mm256_sub_epi8(_mm256_xor_si256(xv, m), m);
                    let p = _mm256_maddubs_epi16(mags, xs);
                    let dv = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
                    acc = _mm256_fmadd_ps(dv, _mm256_set1_ps(db * *sx.get_unchecked(b)), acc);
                }
            }
            _ => unreachable!("no raw product for {ty:?}"),
        }
        let lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        _mm_cvtss_f32(_mm_add_ss(lo, _mm_shuffle_ps::<1>(lo, lo)))
    }
}

/// Word-select patterns for `dot_k`: pattern `b` repeats word `b` of each 128-bit half eight times.
static SCALE_PICK: [[u8; 32]; 8] = {
    let mut t = [[0u8; 32]; 8];
    let mut b = 0;
    while b < 8 {
        let mut i = 0;
        while i < 32 {
            t[b][i] = (2 * b + i % 2) as u8;
            i += 1;
        }
        b += 1;
    }
    t
};

/// Product with integer block scales: `sum_k d[k] * sx[k] * sum_i w[i] * m[i / 16] * xq[i]` over
/// blocks `k` of 256 values. The inner sum stays in 32-bit integers, so the conversion to float
/// happens once per 256 values. `m` holds 16 scales per block as [even indices, odd indices].
///
/// # Safety
/// The CPU must support AVX2 and FMA, and the slices must cover the same whole blocks of 256.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_k(w: &[i8], m: &[i16], d: &[f32], xq: &[i8], sx: &[f32]) -> f32 {
    unsafe {
        let mut accf = _mm256_setzero_ps();
        for k in 0..d.len() {
            let mv = _mm256_loadu_si256(m.as_ptr().add(16 * k).cast());
            let mut acc = _mm256_setzero_si256();
            for b in 0..8 {
                let wv = _mm256_loadu_si256(w.as_ptr().add(256 * k + 32 * b).cast());
                let xv = _mm256_loadu_si256(xq.as_ptr().add(256 * k + 32 * b).cast());
                let p = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
                let sc = _mm256_shuffle_epi8(mv, _mm256_loadu_si256(SCALE_PICK[b].as_ptr().cast()));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, sc));
            }
            accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(*d.get_unchecked(k) * *sx.get_unchecked(k)), accf);
        }
        let lo = _mm_add_ps(_mm256_castps256_ps128(accf), _mm256_extractf128_ps::<1>(accf));
        let lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        _mm_cvtss_f32(_mm_add_ss(lo, _mm_shuffle_ps::<1>(lo, lo)))
    }
}

/// `dot_k` for one weight row against several activation columns, block by block: the row's
/// 256 values and their magnitudes stay in registers while every column multiplies them.
/// `xq` holds the columns one after another, `sx` their block scales, and `out` gets one value per column.
///
/// # Safety
/// As `dot_k`. At most 64 columns.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dots_k(w: &[i8], m: &[i16], d: &[f32], xq: &[i8], sx: &[f32], out: &mut [f32]) {
    unsafe {
        let (n_in, nk, cols) = (w.len(), d.len(), out.len());
        debug_assert!(cols <= 64);
        let mut accf = [_mm256_setzero_ps(); 64];
        for k in 0..nk {
            let mv = _mm256_loadu_si256(m.as_ptr().add(16 * k).cast());
            let mut wv = [_mm256_setzero_si256(); 8];
            let mut wa = [_mm256_setzero_si256(); 8];
            let mut sc = [_mm256_setzero_si256(); 8];
            for b in 0..8 {
                wv[b] = _mm256_loadu_si256(w.as_ptr().add(256 * k + 32 * b).cast());
                wa[b] = _mm256_abs_epi8(wv[b]);
                sc[b] = _mm256_shuffle_epi8(mv, _mm256_loadu_si256(SCALE_PICK[b].as_ptr().cast()));
            }
            let dk = *d.get_unchecked(k);
            for c in 0..cols {
                let xp = xq.as_ptr().add(c * n_in + 256 * k);
                let mut acc = _mm256_setzero_si256();
                for b in 0..8 {
                    let xv = _mm256_loadu_si256(xp.add(32 * b).cast());
                    let p = _mm256_maddubs_epi16(wa[b], _mm256_sign_epi8(xv, wv[b]));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, sc[b]));
                }
                accf[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(dk * *sx.get_unchecked(c * nk + k)), accf[c]);
            }
        }
        for (c, o) in out.iter_mut().enumerate() {
            let a = accf[c];
            let lo = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            *o = _mm_cvtss_f32(_mm_add_ss(lo, _mm_shuffle_ps::<1>(lo, lo)));
        }
    }
}
