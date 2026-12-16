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
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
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
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs.add(8 * ib).cast()));
                let mags = _mm256_i32gather_epi32::<4>(grid, idx);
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
        let bit_sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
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
                let high = _mm256_and_si256(_mm256_set1_epi32(qh[ib] as i32), bit_sel);
                let high = _mm256_and_si256(_mm256_cmpeq_epi32(high, bit_sel), _mm256_set1_epi32(256));
                let idx = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64(qs.add(8 * ib).cast())), high);
                let mags = _mm256_i32gather_epi32::<4>(grid, idx);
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
