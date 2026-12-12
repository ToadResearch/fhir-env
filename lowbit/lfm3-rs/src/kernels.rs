//! Row dot products: one quantized weight row x one prepared activation vector.
//!
//! Integer formats use int8 activations (`ActQ`) and integer multiply-adds (AVX2 `maddubs`), the scheme of
//! ggml's CPU backend (llama.cpp, MIT). Each format unpacks a block into eight 32-byte vectors of
//! unsigned codes; per-16 scales and the code offset (codes are stored unsigned) are applied with
//! `madd` and the activation block sums. Formats with small blocks (Q4_0, Q2_0, Q1_0) read their
//! activations in a permuted layout (see `quant::Layout`) so that unpacking is whole-register shifts.
//!
//! Float formats (F32/F16/BF16) take f32 activations rounded the way ggml rounds them
//! (to bf16 for BF16 weights, f16 for F16 weights) for parity with llama.cpp.
use crate::quant::{self, *};

/// Activations prepared once per matvec input, in every form the weights reading it need.
pub struct Prepared {
    pub x: Vec<f32>,
    pub x_bf16: Vec<f32>,
    pub x_f16: Vec<f32>,
    pub q: [ActQ; 5], // indexed by layout_idx
    pub have: [bool; 5],
}

pub fn layout_idx(l: Layout) -> usize { match l { Layout::Natural => 0, Layout::Q4_0 => 1, Layout::Q2_0 => 2, Layout::Q1_0 => 3, Layout::Nat32 => 4 } }

impl Prepared {
    pub fn new(n: usize) -> Self {
        Prepared { x: vec![0.0; n], x_bf16: vec![0.0; n], x_f16: vec![0.0; n],
                   q: [ActQ::new(n), ActQ::new(n), ActQ::new(n), ActQ::new(n), ActQ::new(n)], have: [false; 5] }
    }
    /// Fill from x for weights of the given types.
    pub fn prepare(&mut self, x: &[f32], types: &[u32]) { self.prepare_par(x, types, None) }
    /// as `prepare`, quantizing in parallel on the pool when given
    pub fn prepare_par(&mut self, x: &[f32], types: &[u32], pool: Option<&crate::pool::Pool>) {
        let _t = std::time::Instant::now();
        self.prepare_inner(x, types, pool);
        crate::model::prof::add(&crate::model::prof::PREP, _t);
    }
    fn prepare_inner(&mut self, x: &[f32], types: &[u32], pool: Option<&crate::pool::Pool>) {
        self.x.copy_from_slice(x);
        self.have = [false; 5];
        if exact() { return; }
        for &t in types {
            match t {
                F32 => {}
                BF16 => for (o, &v) in self.x_bf16.iter_mut().zip(x) { *o = half::bf16::from_f32(v).to_f32() },
                F16 => for (o, &v) in self.x_f16.iter_mut().zip(x) { *o = half::f16::from_f32(v).to_f32() },
                _ => {
                    let l = layout_for(t); let li = layout_idx(l);
                    if self.have[li] { continue; }
                    // reuse an existing quantization of the same activation format (Q8_K vs Q8_0)
                    let src = (0..5).find(|&k| self.have[k] && (k == 0) == (li == 0));
                    match src {
                        Some(k) if k < li => { let (a, b) = self.q.split_at_mut(li); a[k].relayout(l, &mut b[0]); }
                        Some(k) => { let (a, b) = self.q.split_at_mut(k); b[0].relayout(l, &mut a[li]); }
                        None => match pool {
                            Some(pool) if x.len() >= 2048 => {
                                let q = &mut self.q[li]; q.layout = l;
                                let raw = q.raw(); let nb = x.len() / QK_K;
                                pool.run(|t, n| { let (b0, b1) = (nb * t / n, nb * (t + 1) / n); unsafe { raw.quantize_blocks(x, l, b0, b1) } });
                            }
                            _ => self.q[li].quantize(x, l),
                        },
                    }
                    self.have[li] = true;
                }
            }
        }
    }
}

/// AVX2 + FMA + F16C kernels in use (not LFM3_SCALAR)
#[cfg(target_arch = "x86_64")]
pub fn avx2_on() -> bool { use_avx2() }

pub fn simd_level() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() { return "avx2+fma+f16c"; }
    "scalar"
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn use_avx2() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var_os("LFM3_SCALAR").is_none()
        && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c"))
}

/// f32 · f16 dot (attention scores over the f16 KV cache)
#[inline]
pub fn dot_f32_f16(a: &[f32], b: &[half::f16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() { return unsafe { avx2::dot_f32_f16(a, b) }; }
    a.iter().zip(b).map(|(x, y)| x * y.to_f32()).sum()
}
/// acc += w * b (attention value accumulation)
#[inline]
pub fn axpy_f16(acc: &mut [f32], w: f32, b: &[half::f16]) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() { return unsafe { avx2::axpy_f16(acc, w, b) }; }
    for (a, y) in acc.iter_mut().zip(b) { *a += w * y.to_f32(); }
}

/// LFM3_EXACT=1: dequantize weights and use f32 activations (no int8 activation rounding). Slow; for
/// measuring how much of a difference is activation-quantization noise.
pub fn exact() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var_os("LFM3_EXACT").is_some()) }

/// dot(weight row, prepared activations)
#[inline]
pub fn dot(ty: u32, w: &[u8], p: &Prepared) -> f32 {
    if exact() {
        thread_local! { static BUF: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) }; }
        return BUF.with(|b| { let mut b = b.borrow_mut(); b.resize(p.x.len(), 0.0); quant::dequant_row(ty, w, &mut b);
            b.iter().zip(&p.x).map(|(a, c)| (*a as f64) * (*c as f64)).sum::<f64>() as f32 });
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2() { return unsafe { avx2::dot(ty, w, p) }; }
    scalar_dot(ty, w, p)
}

/// out[t] = dot(ty, w, ps[t]) for every t, unpacking each weight block once per group of 4 tokens where a
/// kernel exists (K-quants). Same integer sums as `dot`; the float accumulation is vectorized across blocks
/// (reduced once per row), so results differ from `dot` only in float rounding order.
pub fn dot_n(ty: u32, w: &[u8], ps: &[Prepared], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if !exact() && use_avx2() && matches!(ty, Q2_K | Q3_K | Q4_K | Q5_K | Q6_K) {
        for (pc, oc) in ps.chunks(4).zip(out.chunks_mut(4)) { unsafe { avx2::dot_n_k(ty, w, pc, oc) } }
        return;
    }
    for (p, o) in ps.iter().zip(out.iter_mut()) { *o = dot(ty, w, p); }
}

/// Scalar reference: dequantize the row and multiply with the dequantized activations.
pub fn scalar_dot(ty: u32, w: &[u8], p: &Prepared) -> f32 {
    let n = p.x.len();
    let mut wf = vec![0f32; n];
    quant::dequant_row(ty, w, &mut wf);
    match ty {
        F32 => wf.iter().zip(&p.x).map(|(a, b)| a * b).sum(),
        BF16 => wf.iter().zip(&p.x_bf16).map(|(a, b)| a * b).sum(),
        F16 => wf.iter().zip(&p.x_f16).map(|(a, b)| a * b).sum(),
        _ => {
            let a = &p.q[layout_idx(layout_for(ty))];
            let mut s = 0f32;
            for bi in 0..n / QK_K {
                let mut nat = [0i8; QK_K];
                for q in 0..QK_K { nat[perm_src(a.layout, q)] = a.qs[bi * QK_K + q]; }
                for j in 0..QK_K { s += wf[bi * QK_K + j] * nat[j] as f32 * a.scale_of(bi * QK_K + j); }
            }
            s
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum_i32(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        _mm_cvtsi128_si32(s)
    }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum_f32(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_movehdup_ps(s));
        _mm_cvtss_f32(s)
    }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn ld(p: *const u8) -> __m256i { _mm256_loadu_si256(p as *const __m256i) }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn ld2x128(lo: *const u8, hi: *const u8) -> __m256i {
        _mm256_set_m128i(_mm_loadu_si128(hi as *const __m128i), _mm_loadu_si128(lo as *const __m128i))
    }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn srl16(v: __m256i, k: i32) -> __m256i { _mm256_srl_epi16(v, _mm_cvtsi32_si128(k)) }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hf(p: *const u8) -> f32 { half::f16::from_bits(u16::from_le_bytes([*p, *p.add(1)])).to_f32() }

    /// Σ_c madd(maddubs(codes[c], a[c]), [s[2c] x8 | s[2c+1] x8])  ==  Σ_g s_g · Σ_{i in g} code_i · a_i
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn kdot(codes: &[__m256i; 8], s: &[i16; 16], q: *const i8) -> i32 {
        let mut acc = _mm256_setzero_si256();
        for c in 0..8 {
            let a = _mm256_loadu_si256(q.add(32 * c) as *const __m256i);
            let p = _mm256_maddubs_epi16(codes[c], a);
            let sv = _mm256_set_m128i(_mm_set1_epi16(s[2 * c + 1]), _mm_set1_epi16(s[2 * c]));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, sv));
        }
        hsum_i32(acc)
    }

    /// one K-quant block unpacked: codes, per-16 scales, per-16 min/offset multipliers, block scales
    struct KB { c: [__m256i; 8], s: [i16; 16], m: [i16; 16], d: f32, dmin: f32 }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn kb(ty: u32, b: *const u8) -> KB {
        let mut k = KB { c: [_mm256_setzero_si256(); 8], s: [0; 16], m: [0; 16], d: 0.0, dmin: 0.0 };
        let m4 = _mm256_set1_epi8(0x0F); let m3 = _mm256_set1_epi8(3); let m1 = _mm256_set1_epi8(1);
        match ty {
            Q2_K => {
                k.d = hf(b.add(80)); k.dmin = hf(b.add(82));
                for g in 0..16 { let sc = *b.add(g); k.s[g] = (sc & 0xF) as i16; k.m[g] = (sc >> 4) as i16; }
                for n in 0..2 { let v = ld(b.add(16 + 32 * n)); for j in 0..4 { k.c[4 * n + j] = _mm256_and_si256(srl16(v, 2 * j as i32), m3); } }
            }
            Q3_K => {
                k.d = hf(b.add(108));
                let sc = q3k_scales(std::slice::from_raw_parts(b.add(96), 12));
                for g in 0..16 { k.s[g] = sc[g] as i16; k.m[g] = k.s[g]; }
                let hm = ld(b);
                for n in 0..2 { let v = ld(b.add(32 + 32 * n));
                    for j in 0..4 { let kk = (4 * n + j) as i32;
                        let lo = _mm256_and_si256(srl16(v, 2 * j as i32), m3);
                        let hb = _mm256_slli_epi16(_mm256_and_si256(srl16(hm, kk), m1), 2);
                        k.c[4 * n + j] = _mm256_or_si256(lo, hb); } }
            }
            Q4_K | Q5_K => {
                k.d = hf(b); k.dmin = hf(b.add(2));
                let sc = std::slice::from_raw_parts(b.add(4), 12);
                for j in 0..8 { let (sk, mk) = scale_min_k4(j, sc); k.s[2 * j] = sk as i16; k.s[2 * j + 1] = sk as i16; k.m[2 * j] = mk as i16; k.m[2 * j + 1] = mk as i16; }
                if ty == Q4_K {
                    for j in 0..4 { let v = ld(b.add(16 + 32 * j)); k.c[2 * j] = _mm256_and_si256(v, m4); k.c[2 * j + 1] = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4); }
                } else {
                    let hv = ld(b.add(16));
                    for j in 0..4 { let v = ld(b.add(48 + 32 * j));
                        let h0 = _mm256_slli_epi16(_mm256_and_si256(srl16(hv, 2 * j as i32), m1), 4);
                        let h1 = _mm256_slli_epi16(_mm256_and_si256(srl16(hv, 2 * j as i32 + 1), m1), 4);
                        k.c[2 * j] = _mm256_or_si256(_mm256_and_si256(v, m4), h0);
                        k.c[2 * j + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), h1); }
                }
            }
            _ => { // Q6_K
                k.d = hf(b.add(208));
                for g in 0..16 { k.s[g] = *b.add(192 + g) as i8 as i16; k.m[g] = k.s[g]; }
                for n in 0..2 {
                    let ql0 = ld(b.add(64 * n)); let ql1 = ld(b.add(64 * n + 32)); let hq = ld(b.add(128 + 32 * n));
                    k.c[4 * n] = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(hq, m3), 4));
                    k.c[4 * n + 1] = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hq, 2), m3), 4));
                    k.c[4 * n + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hq, 4), m3), 4));
                    k.c[4 * n + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hq, 6), m3), 4));
                }
            }
        }
        k
    }

    /// K-quant row against up to 4 tokens: each block unpacked once. Per token, the same integer sums and the
    /// same float expression as the single-token kernels, so results are bit-identical.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_n_k(ty: u32, w: &[u8], ps: &[Prepared], out: &mut [f32]) {
        let bs = match ty { Q2_K => 84, Q3_K => 110, Q4_K => 144, Q5_K => 176, _ => 210 };
        let nt = ps.len();
        // per token, a float vector accumulator across blocks (reduced once at the end, as ggml does): each block's
        // integer sums are converted and fused in with their scales instead of being reduced per block
        let mut facc = [_mm256_setzero_ps(); 4];
        for i in 0..ps[0].q[0].n / QK_K {
            let k = kb(ty, w.as_ptr().add(i * bs));
            // per block, shared by the tokens: the 8 scale vectors and the min / offset multipliers as one vector
            let mut sv = [_mm256_setzero_si256(); 8];
            for c in 0..8 { sv[c] = _mm256_set_m128i(_mm_set1_epi16(k.s[2 * c + 1]), _mm_set1_epi16(k.s[2 * c])); }
            let mv = _mm256_loadu_si256(k.m.as_ptr() as *const __m256i);
            // value = d_t * (cs * isum - cm * corr) for the format's (cs, cm)
            let (cs, cm) = match ty { Q3_K => (k.d, 4.0 * k.d), Q6_K => (k.d, 32.0 * k.d), _ => (k.d, k.dmin) };
            for t in 0..nt {
                let a = &ps[t].q[0];
                let q = a.qs.as_ptr().add(i * QK_K);
                let mut acc = _mm256_setzero_si256();
                for c in 0..8 {
                    let av = _mm256_loadu_si256(q.add(32 * c) as *const __m256i);
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(k.c[c], av), sv[c]));
                }
                let corr = _mm256_madd_epi16(mv, _mm256_loadu_si256(a.bsums.as_ptr().add(i * 16) as *const __m256i));
                let dt = a.d[i];
                facc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(dt * cs), facc[t]);
                facc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(corr), _mm256_set1_ps(-dt * cm), facc[t]);
            }
        }
        for t in 0..nt { out[t] = hsum_f32(facc[t]); }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot(ty: u32, w: &[u8], p: &Prepared) -> f32 {
        match ty {
            Q2_K => dot_q2k(w, &p.q[0]), Q3_K => dot_q3k(w, &p.q[0]), Q4_K => dot_q4k(w, &p.q[0]),
            Q5_K => dot_q5k(w, &p.q[0]), Q6_K => dot_q6k(w, &p.q[0]), TQ2_0 => dot_tq2(w, &p.q[0]),
            Q8_0 => dot_q8_0(w, &p.q[4]), Q4_0 => dot_q4_0(w, &p.q[1]), Q2_0 => dot_q2_0(w, &p.q[2]),
            Q1_0 => dot_q1_0(w, &p.q[3]),
            F32 => dot_f32(w, &p.x), F16 => dot_f16(w, &p.x_f16), BF16 => dot_bf16(w, &p.x_bf16),
            _ => panic!("no kernel for type {ty}"),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn bsum(a: &ActQ, i: usize, g: usize) -> i32 { *a.bsums.get_unchecked(i * 16 + g) as i32 }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q4k(w: &[u8], a: &ActQ) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sum = 0f32;
        for i in 0..a.n / QK_K {
            let b = w.as_ptr().add(i * 144);
            let (d, dmin) = (hf(b), hf(b.add(2)));
            let sc = std::slice::from_raw_parts(b.add(4), 12);
            let mut s = [0i16; 16]; let mut mins = 0i32;
            for k in 0..8 { let (sk, mk) = scale_min_k4(k, sc);
                s[2 * k] = sk as i16; s[2 * k + 1] = sk as i16;
                mins += mk as i32 * (bsum(a, i, 2 * k) + bsum(a, i, 2 * k + 1)); }
            let mut c = [_mm256_setzero_si256(); 8];
            for j in 0..4 { let v = ld(b.add(16 + 32 * j));
                c[2 * j] = _mm256_and_si256(v, m4); c[2 * j + 1] = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4); }
            let isum = kdot(&c, &s, a.qs.as_ptr().add(i * QK_K));
            sum += a.d[i] * (d * isum as f32 - dmin * mins as f32);
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q5k(w: &[u8], a: &ActQ) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F); let m1 = _mm256_set1_epi8(1);
        let mut sum = 0f32;
        for i in 0..a.n / QK_K {
            let b = w.as_ptr().add(i * 176);
            let (d, dmin) = (hf(b), hf(b.add(2)));
            let sc = std::slice::from_raw_parts(b.add(4), 12);
            let mut s = [0i16; 16]; let mut mins = 0i32;
            for k in 0..8 { let (sk, mk) = scale_min_k4(k, sc);
                s[2 * k] = sk as i16; s[2 * k + 1] = sk as i16;
                mins += mk as i32 * (bsum(a, i, 2 * k) + bsum(a, i, 2 * k + 1)); }
            let hv = ld(b.add(16));
            let mut c = [_mm256_setzero_si256(); 8];
            for j in 0..4 { let v = ld(b.add(48 + 32 * j));
                let h0 = _mm256_slli_epi16(_mm256_and_si256(srl16(hv, 2 * j as i32), m1), 4);
                let h1 = _mm256_slli_epi16(_mm256_and_si256(srl16(hv, 2 * j as i32 + 1), m1), 4);
                c[2 * j] = _mm256_or_si256(_mm256_and_si256(v, m4), h0);
                c[2 * j + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), h1); }
            let isum = kdot(&c, &s, a.qs.as_ptr().add(i * QK_K));
            sum += a.d[i] * (d * isum as f32 - dmin * mins as f32);
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q6k(w: &[u8], a: &ActQ) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F); let m3 = _mm256_set1_epi8(3);
        let mut sum = 0f32;
        for i in 0..a.n / QK_K {
            let b = w.as_ptr().add(i * 210);
            let d = hf(b.add(208));
            let mut s = [0i16; 16]; let mut off = 0i32;
            for g in 0..16 { s[g] = *b.add(192 + g) as i8 as i16; off += s[g] as i32 * bsum(a, i, g); }
            let mut c = [_mm256_setzero_si256(); 8];
            for n in 0..2 {
                let ql0 = ld(b.add(64 * n)); let ql1 = ld(b.add(64 * n + 32)); let hq = ld(b.add(128 + 32 * n));
                c[4 * n] = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(hq, m3), 4));
                c[4 * n + 1] = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hq, 2), m3), 4));
                c[4 * n + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hq, 4), m3), 4));
                c[4 * n + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hq, 6), m3), 4));
            }
            let isum = kdot(&c, &s, a.qs.as_ptr().add(i * QK_K));
            sum += a.d[i] * d * (isum - 32 * off) as f32;
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q2k(w: &[u8], a: &ActQ) -> f32 {
        let m3 = _mm256_set1_epi8(3);
        let mut sum = 0f32;
        for i in 0..a.n / QK_K {
            let b = w.as_ptr().add(i * 84);
            let (d, dmin) = (hf(b.add(80)), hf(b.add(82)));
            let mut s = [0i16; 16]; let mut mins = 0i32;
            for g in 0..16 { let sc = *b.add(g); s[g] = (sc & 0xF) as i16; mins += (sc >> 4) as i32 * bsum(a, i, g); }
            let mut c = [_mm256_setzero_si256(); 8];
            for n in 0..2 { let v = ld(b.add(16 + 32 * n));
                for j in 0..4 { c[4 * n + j] = _mm256_and_si256(srl16(v, 2 * j as i32), m3); } }
            let isum = kdot(&c, &s, a.qs.as_ptr().add(i * QK_K));
            sum += a.d[i] * (d * isum as f32 - dmin * mins as f32);
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q3k(w: &[u8], a: &ActQ) -> f32 {
        let m3 = _mm256_set1_epi8(3); let m1 = _mm256_set1_epi8(1);
        let mut sum = 0f32;
        for i in 0..a.n / QK_K {
            let b = w.as_ptr().add(i * 110);
            let d = hf(b.add(108));
            let sc = q3k_scales(std::slice::from_raw_parts(b.add(96), 12));
            let mut s = [0i16; 16]; let mut off = 0i32;
            for g in 0..16 { s[g] = sc[g] as i16; off += s[g] as i32 * bsum(a, i, g); }
            let hm = ld(b);
            let mut c = [_mm256_setzero_si256(); 8];
            for n in 0..2 { let v = ld(b.add(32 + 32 * n));
                for j in 0..4 { let k = (4 * n + j) as i32;
                    let lo = _mm256_and_si256(srl16(v, 2 * j as i32), m3);
                    let hb = _mm256_slli_epi16(_mm256_and_si256(srl16(hm, k), m1), 2);
                    c[4 * n + j] = _mm256_or_si256(lo, hb); } }
            let isum = kdot(&c, &s, a.qs.as_ptr().add(i * QK_K));
            sum += a.d[i] * d * (isum - 4 * off) as f32;
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_tq2(w: &[u8], a: &ActQ) -> f32 {
        let m3 = _mm256_set1_epi8(3); let ones = _mm256_set1_epi16(1);
        let mut sum = 0f32;
        for i in 0..a.n / QK_K {
            let b = w.as_ptr().add(i * 66);
            let d = hf(b.add(64));
            let q = a.qs.as_ptr().add(i * QK_K);
            let mut acc = _mm256_setzero_si256();
            for half in 0..2 { let v = ld(b.add(32 * half));
                let mut p = _mm256_setzero_si256();
                for l in 0..4 { let c = _mm256_and_si256(srl16(v, 2 * l as i32), m3);
                    p = _mm256_add_epi16(p, _mm256_maddubs_epi16(c, _mm256_loadu_si256(q.add(128 * half + 32 * l) as *const __m256i))); }
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones)); }
            let mut bs = 0i32; for g in 0..16 { bs += bsum(a, i, g); }
            sum += a.d[i] * d * (hsum_i32(acc) - bs) as f32;
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q8_0(w: &[u8], a: &ActQ) -> f32 {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for blk in 0..a.n / 32 {
            let b = w.as_ptr().add(blk * 34);
            let wv = ld(b.add(2));
            let av = _mm256_loadu_si256(a.qs.as_ptr().add(32 * blk) as *const __m256i);
            let p = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(av, wv));
            let f = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
            acc = _mm256_fmadd_ps(f, _mm256_set1_ps(hf(b) * a.d32[blk]), acc);
        }
        hsum_f32(acc)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q4_0(w: &[u8], a: &ActQ) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F); let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps(); let mut corr = 0f32;
        for r in 0..a.n / 64 {
            let (b0, b1) = (w.as_ptr().add(r * 36), w.as_ptr().add(r * 36 + 18));
            let (d0, d1) = (hf(b0) * a.d32[2 * r], hf(b1) * a.d32[2 * r + 1]);
            let v = ld2x128(b0.add(2), b1.add(2));
            let q = a.qs.as_ptr().add(64 * r);
            let p = _mm256_add_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(v, m4), _mm256_loadu_si256(q as *const __m256i)),
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), _mm256_loadu_si256(q.add(32) as *const __m256i)));
            let f = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
            acc = _mm256_fmadd_ps(f, _mm256_set_m128(_mm_set1_ps(d1), _mm_set1_ps(d0)), acc);
            corr += 8.0 * (d0 * a.s32[2 * r] as f32 + d1 * a.s32[2 * r + 1] as f32);
        }
        hsum_f32(acc) - corr
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q2_0(w: &[u8], a: &ActQ) -> f32 {
        let m3 = _mm256_set1_epi8(3); let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps(); let mut corr = 0f32;
        for r in 0..a.n / 128 {
            let (b0, b1) = (w.as_ptr().add(r * 36), w.as_ptr().add(r * 36 + 18));
            let (d0, d1) = (hf(b0), hf(b1));
            let ad = &a.d32[4 * r..4 * r + 4];
            let v = ld2x128(b0.add(2), b1.add(2));
            let q = a.qs.as_ptr().add(128 * r);
            let mut p = _mm256_setzero_si256();
            for j in 0..4 { let c = _mm256_and_si256(srl16(v, 2 * j as i32), m3);
                p = _mm256_add_epi16(p, _mm256_maddubs_epi16(c, _mm256_loadu_si256(q.add(32 * j) as *const __m256i))); }
            let f = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
            // i32 lanes 0-1 / 2-3 hold the two 32-halves of block 0, lanes 4-5 / 6-7 those of block 1
            let sv = _mm256_setr_ps(d0 * ad[0], d0 * ad[0], d0 * ad[1], d0 * ad[1], d1 * ad[2], d1 * ad[2], d1 * ad[3], d1 * ad[3]);
            acc = _mm256_fmadd_ps(f, sv, acc);
            let s = &a.s32[4 * r..4 * r + 4];
            corr += d0 * (ad[0] * s[0] as f32 + ad[1] * s[1] as f32) + d1 * (ad[2] * s[2] as f32 + ad[3] * s[3] as f32);
        }
        hsum_f32(acc) - corr
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q1_0(w: &[u8], a: &ActQ) -> f32 {
        let m1 = _mm256_set1_epi8(1); let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps(); let mut corr = 0f32;
        for r in 0..a.n / 256 {
            let (b0, b1) = (w.as_ptr().add(r * 36), w.as_ptr().add(r * 36 + 18));
            let (d0, d1) = (hf(b0), hf(b1));
            let ad = &a.d32[8 * r..8 * r + 8];
            let v = ld2x128(b0.add(2), b1.add(2));
            let q = a.qs.as_ptr().add(256 * r);
            let mut p = _mm256_setzero_si256();
            for j in 0..8 { let c = _mm256_and_si256(srl16(v, j as i32), m1);
                p = _mm256_add_epi16(p, _mm256_maddubs_epi16(c, _mm256_loadu_si256(q.add(32 * j) as *const __m256i))); }
            let f = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
            // value = 2*bit - 1; i32 lane k of 128-bit lane L holds 32-group 4L + k
            let (e0, e1) = (2.0 * d0, 2.0 * d1);
            let sv = _mm256_setr_ps(e0 * ad[0], e0 * ad[1], e0 * ad[2], e0 * ad[3], e1 * ad[4], e1 * ad[5], e1 * ad[6], e1 * ad[7]);
            acc = _mm256_fmadd_ps(f, sv, acc);
            let s = &a.s32[8 * r..8 * r + 8];
            corr += d0 * (0..4).map(|k| ad[k] * s[k] as f32).sum::<f32>() + d1 * (4..8).map(|k| ad[k] * s[k] as f32).sum::<f32>();
        }
        hsum_f32(acc) - corr
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f32_f16(a: &[f32], b: &[half::f16]) -> f32 {
        let n = a.len(); let bp = b.as_ptr() as *const u16; let mut acc = _mm256_setzero_ps(); let mut i = 0;
        while i + 8 <= n { acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i) as *const __m128i)), acc); i += 8; }
        let mut s = hsum_f32(acc); while i < n { s += a[i] * b[i].to_f32(); i += 1; } s
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn axpy_f16(acc: &mut [f32], w: f32, b: &[half::f16]) {
        let n = acc.len(); let bp = b.as_ptr() as *const u16; let wv = _mm256_set1_ps(w); let mut i = 0;
        while i + 8 <= n { let p = acc.as_mut_ptr().add(i);
            _mm256_storeu_ps(p, _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i) as *const __m128i)), _mm256_loadu_ps(p))); i += 8; }
        while i < n { acc[i] += w * b[i].to_f32(); i += 1; }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_f32(w: &[u8], x: &[f32]) -> f32 {
        let wp = w.as_ptr() as *const f32;
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let n = x.len(); let mut i = 0;
        while i + 16 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(x.as_ptr().add(i)), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i + 8)), _mm256_loadu_ps(x.as_ptr().add(i + 8)), a1);
            i += 16;
        }
        let mut s = hsum_f32(_mm256_add_ps(a0, a1));
        while i < n { s += *wp.add(i) * x[i]; i += 1; }
        s
    }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_f16(w: &[u8], x: &[f32]) -> f32 {
        let wp = w.as_ptr() as *const u16;
        let mut a0 = _mm256_setzero_ps();
        let n = x.len(); let mut i = 0;
        while i + 8 <= n {
            let wv = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i) as *const __m128i));
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x.as_ptr().add(i)), a0); i += 8;
        }
        let mut s = hsum_f32(a0);
        while i < n { s += half::f16::from_bits(*wp.add(i)).to_f32() * x[i]; i += 1; }
        s
    }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_bf16(w: &[u8], x: &[f32]) -> f32 {
        let wp = w.as_ptr() as *const u16;
        let mut a0 = _mm256_setzero_ps();
        let n = x.len(); let mut i = 0;
        while i + 8 <= n {
            let u = _mm256_cvtepu16_epi32(_mm_loadu_si128(wp.add(i) as *const __m128i));
            let wv = _mm256_castsi256_ps(_mm256_slli_epi32(u, 16));
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x.as_ptr().add(i)), a0); i += 8;
        }
        let mut s = hsum_f32(a0);
        while i < n { s += f32::from_bits((*wp.add(i) as u32) << 16) * x[i]; i += 1; }
        s
    }
}
