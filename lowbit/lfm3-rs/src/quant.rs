//! GGML weight formats: block layouts, scalar reference dequantization (bit-exact with ggml-quants.c),
//! and int8 activation quantization (Q8_K-style, one f32 scale per 256 values).
//!
//! Block layouts follow ggml/src/ggml-common.h (llama.cpp, MIT).
use half::f16;

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q8_0: u32 = 8;
pub const Q2_K: u32 = 10;
pub const Q3_K: u32 = 11;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const BF16: u32 = 30;
pub const TQ2_0: u32 = 35;
pub const Q1_0: u32 = 41;
pub const Q2_0: u32 = 42;

pub const QK_K: usize = 256;

/// (elements per block, bytes per block)
pub fn block_shape(ty: u32) -> (usize, usize) {
    match ty {
        F32 => (1, 4), F16 => (1, 2), BF16 => (1, 2),
        Q4_0 => (32, 18), Q8_0 => (32, 34),
        Q2_K => (256, 84), Q3_K => (256, 110), Q4_K => (256, 144), Q5_K => (256, 176), Q6_K => (256, 210),
        TQ2_0 => (256, 66), Q1_0 => (128, 18), Q2_0 => (64, 18),
        _ => panic!("unsupported ggml type {ty}"),
    }
}
pub fn supported(ty: u32) -> bool {
    matches!(ty, F32 | F16 | BF16 | Q4_0 | Q8_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | TQ2_0 | Q1_0 | Q2_0)
}
pub fn type_name(ty: u32) -> &'static str {
    match ty {
        F32 => "F32", F16 => "F16", BF16 => "BF16", Q4_0 => "Q4_0", Q8_0 => "Q8_0", Q2_K => "Q2_K",
        Q3_K => "Q3_K", Q4_K => "Q4_K", Q5_K => "Q5_K", Q6_K => "Q6_K", TQ2_0 => "TQ2_0", Q1_0 => "Q1_0",
        Q2_0 => "Q2_0", _ => "?",
    }
}
pub fn row_bytes(ty: u32, n: usize) -> usize {
    let (be, bb) = block_shape(ty);
    assert!(n % be == 0, "row length {n} not a multiple of block {be} for {}", type_name(ty));
    n / be * bb
}

#[inline] pub fn h(b: &[u8], o: usize) -> f32 { f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32() }

/// Q4_K / Q5_K 6-bit packed scales and mins (ggml get_scale_min_k4).
#[inline]
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 { (q[j] & 63, q[j + 4] & 63) } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Q3_K 6-bit scales, unpacked to signed (-32..31).
#[inline]
pub fn q3k_scales(s12: &[u8]) -> [i8; 16] {
    const KM1: u32 = 0x03030303; const KM2: u32 = 0x0f0f0f0f;
    let a0 = u32::from_le_bytes(s12[0..4].try_into().unwrap());
    let a1 = u32::from_le_bytes(s12[4..8].try_into().unwrap());
    let tmp = u32::from_le_bytes(s12[8..12].try_into().unwrap());
    let aux = [
        (a0 & KM2) | (((tmp >> 0) & KM1) << 4),
        (a1 & KM2) | (((tmp >> 2) & KM1) << 4),
        ((a0 >> 4) & KM2) | (((tmp >> 4) & KM1) << 4),
        ((a1 >> 4) & KM2) | (((tmp >> 6) & KM1) << 4),
    ];
    let mut out = [0i8; 16];
    for (i, a) in aux.iter().enumerate() { for k in 0..4 { out[i * 4 + k] = ((a >> (8 * k)) & 0xFF) as i8 - 32; } }
    out
}

/// Scalar reference dequantization of one row (n values). Mirrors ggml-quants.c dequantize_row_*.
pub fn dequant_row(ty: u32, src: &[u8], y: &mut [f32]) {
    let n = y.len();
    let (be, bb) = block_shape(ty);
    match ty {
        F32 => for i in 0..n { y[i] = f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap()); },
        F16 => for i in 0..n { y[i] = h(src, 2 * i); },
        BF16 => for i in 0..n { y[i] = f32::from_bits((u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as u32) << 16); },
        _ => for (bi, b) in src[..n / be * bb].chunks_exact(bb).enumerate() { dequant_block(ty, b, &mut y[bi * be..(bi + 1) * be]); },
    }
}

fn dequant_block(ty: u32, b: &[u8], y: &mut [f32]) {
    match ty {
        Q4_0 => { let d = h(b, 0); let qs = &b[2..18];
            for j in 0..16 { y[j] = ((qs[j] & 0xF) as i32 - 8) as f32 * d; y[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d; } }
        Q8_0 => { let d = h(b, 0); for j in 0..32 { y[j] = b[2 + j] as i8 as f32 * d; } }
        Q1_0 => { let d = h(b, 0); for j in 0..128 { y[j] = if (b[2 + j / 8] >> (j % 8)) & 1 != 0 { d } else { -d }; } }
        Q2_0 => { let d = h(b, 0); for j in 0..64 { let q = (b[2 + j / 4] >> (2 * (j % 4))) & 3; y[j] = (q as i32 - 1) as f32 * d; } }
        TQ2_0 => { let qs = &b[0..64]; let d = h(b, 64); let mut o = 0;
            for j in (0..64).step_by(32) { for l in 0..4 { for m in 0..32 {
                y[o] = (((qs[j + m] >> (l * 2)) & 3) as i32 - 1) as f32 * d; o += 1; } } } }
        Q2_K => { let sc = &b[0..16]; let qs = &b[16..80]; let d = h(b, 80); let dmin = h(b, 82);
            let mut o = 0; let mut is = 0;
            for n in 0..2 { let q = &qs[32 * n..]; for j in 0..4 { let sh = 2 * j;
                for half in 0..2 { let s = sc[is]; is += 1; let dl = d * (s & 0xF) as f32; let ml = dmin * (s >> 4) as f32;
                    for l in 0..16 { y[o] = dl * ((q[16 * half + l] >> sh) & 3) as f32 - ml; o += 1; } } } } }
        Q3_K => { let hm = &b[0..32]; let qs = &b[32..96]; let sc = q3k_scales(&b[96..108]); let d = h(b, 108);
            let mut o = 0; let mut is = 0; let mut m: u8 = 1;
            for n in 0..2 { let q = &qs[32 * n..]; for j in 0..4 { let sh = 2 * j;
                for half in 0..2 { let dl = d * sc[is] as f32; is += 1;
                    for l in 0..16 { let li = 16 * half + l;
                        let v = ((q[li] >> sh) & 3) as i32 - if hm[li] & m != 0 { 0 } else { 4 };
                        y[o] = dl * v as f32; o += 1; } }
                m = m.wrapping_shl(1); } } }
        Q4_K => { let d = h(b, 0); let dmin = h(b, 2); let sc = &b[4..16]; let qs = &b[16..144];
            for j in 0..4 { let (s1, m1) = scale_min_k4(2 * j, sc); let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                let (d1, mm1, d2, mm2) = (d * s1 as f32, dmin * m1 as f32, d * s2 as f32, dmin * m2 as f32);
                for l in 0..32 { let q = qs[32 * j + l];
                    y[64 * j + l] = d1 * (q & 0xF) as f32 - mm1; y[64 * j + 32 + l] = d2 * (q >> 4) as f32 - mm2; } } }
        Q5_K => { let d = h(b, 0); let dmin = h(b, 2); let sc = &b[4..16]; let qh = &b[16..48]; let qs = &b[48..176];
            for j in 0..4 { let (s1, m1) = scale_min_k4(2 * j, sc); let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
                for l in 0..32 { let q = qs[32 * j + l];
                    let lo = (q & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 };
                    let hi = (q >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                    y[64 * j + l] = d * s1 as f32 * lo as f32 - dmin * m1 as f32;
                    y[64 * j + 32 + l] = d * s2 as f32 * hi as f32 - dmin * m2 as f32; } } }
        Q6_K => { let ql = &b[0..128]; let qh = &b[128..192]; let sc = &b[192..208]; let d = h(b, 208);
            for n in 0..2 { let (ql, qh, sc, y) = (&ql[64 * n..], &qh[32 * n..], &sc[8 * n..], &mut y[128 * n..]);
                for l in 0..32 { let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32; } } }
        _ => panic!("dequant: unsupported type {ty}"),
    }
}

/// Activation layout a weight format's SIMD kernel wants (a fixed permutation inside each 256-value block,
/// applied once per matvec so the weight unpack can use whole-register shifts).
///
/// `Natural` is ggml's Q8_K activation format (one scale per 256, used for K-quants and TQ2_0); every other
/// layout uses ggml's Q8_0 activation format (one fp16-rounded scale per 32), as llama.cpp does for
/// Q8_0, Q4_0, Q2_0 and Q1_0 weights.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout { Natural, Nat32, Q4_0, Q2_0, Q1_0 }

pub fn layout_for(ty: u32) -> Layout {
    match ty { Q8_0 => Layout::Nat32, Q4_0 => Layout::Q4_0, Q2_0 => Layout::Q2_0, Q1_0 => Layout::Q1_0, _ => Layout::Natural }
}

/// natural index of permuted position p inside one 256-value block
#[inline]
pub fn perm_src(l: Layout, p: usize) -> usize {
    match l {
        Layout::Natural | Layout::Nat32 => p,
        // 4 regions of 64 = 2 Q4_0 blocks; lo vector [b0 0..16 | b1 0..16], hi vector [b0 16..32 | b1 16..32]
        Layout::Q4_0 => { let r = p / 64; let q = p % 64; let (v, lane, i) = (q / 32, (q % 32) / 16, q % 16);
            r * 64 + lane * 32 + v * 16 + i }
        // 2 regions of 128 = 2 Q2_0 blocks; vector j (shift 2j): lane L holds element L*64 + 4i + j
        Layout::Q2_0 => { let r = p / 128; let q = p % 128; let (j, lane, i) = (q / 32, (q % 32) / 16, q % 16);
            r * 128 + lane * 64 + 4 * i + j }
        // 1 region of 256 = 2 Q1_0 blocks; vector j (bit j): lane L holds element L*128 + 8i + j
        Layout::Q1_0 => { let (j, lane, i) = (p / 32, (p % 32) / 16, p % 16); lane * 128 + 8 * i + j }
    }
}

/// Quantized activation vector: int8 values (possibly permuted) with either one f32 scale per 256 and
/// natural-order sums of each 16 values (Q8_K), or one scale per 32 and per-32 sums (Q8_0).
pub struct ActQ {
    pub n: usize,
    pub layout: Layout,
    pub d: Vec<f32>,
    pub qs: Vec<i8>,
    pub bsums: Vec<i16>,
    pub d32: Vec<f32>,
    pub s32: Vec<i32>,
}

impl ActQ {
    pub fn new(n: usize) -> Self {
        assert!(n % QK_K == 0);
        ActQ { n, layout: Layout::Natural, d: vec![0.0; n / QK_K], qs: vec![0; n], bsums: vec![0; n / 16],
               d32: vec![0.0; n / 32], s32: vec![0; n / 32] }
    }
    /// ggml quantize_row_q8_K_ref (Natural) or the x86 quantize_row_q8_0 (other layouts), then permute.
    pub fn quantize(&mut self, x: &[f32], layout: Layout) {
        assert_eq!(x.len(), self.n);
        self.layout = layout;
        unsafe { self.raw().quantize_blocks(x, layout, 0, self.n / QK_K) }
    }
    /// raw view for filling disjoint 256-blocks from several threads
    pub fn raw(&mut self) -> ActRaw {
        ActRaw { d: self.d.as_mut_ptr(), qs: self.qs.as_mut_ptr(), bsums: self.bsums.as_mut_ptr(), d32: self.d32.as_mut_ptr(), s32: self.s32.as_mut_ptr() }
    }
    /// re-permute an already quantized vector (cheap; used when one input feeds weights of different layouts
    /// with the same activation format)
    pub fn relayout(&self, layout: Layout, out: &mut ActQ) {
        assert_eq!(self.layout == Layout::Natural, layout == Layout::Natural);
        out.layout = layout; out.d.copy_from_slice(&self.d); out.bsums.copy_from_slice(&self.bsums);
        out.d32.copy_from_slice(&self.d32); out.s32.copy_from_slice(&self.s32);
        let mut nat = [0i8; QK_K];
        for bi in 0..self.n / QK_K {
            let src = &self.qs[bi * QK_K..(bi + 1) * QK_K];
            if self.layout == Layout::Natural { nat.copy_from_slice(src) } else { for p in 0..QK_K { nat[perm_src(self.layout, p)] = src[p]; } }
            let dst = &mut out.qs[bi * QK_K..(bi + 1) * QK_K];
            if layout == Layout::Natural { dst.copy_from_slice(&nat) } else { for p in 0..QK_K { dst[p] = nat[perm_src(layout, p)]; } }
        }
    }
    /// scale of natural element i
    #[inline]
    pub fn scale_of(&self, i: usize) -> f32 { if self.layout == Layout::Natural { self.d[i / QK_K] } else { self.d32[i / 32] } }
}

#[derive(Clone, Copy)]
pub struct ActRaw { d: *mut f32, qs: *mut i8, bsums: *mut i16, d32: *mut f32, s32: *mut i32 }
unsafe impl Send for ActRaw {}
unsafe impl Sync for ActRaw {}

impl ActRaw {
    /// quantize 256-blocks [b0, b1) of x. Safety: callers on different threads use disjoint block ranges.
    pub unsafe fn quantize_blocks(&self, x: &[f32], layout: Layout, b0: usize, b1: usize) {
        let mut tmp = [0i8; QK_K];
        for bi in b0..b1 {
            let xb = &x[bi * QK_K..(bi + 1) * QK_K];
            if layout != Layout::Natural {
                for g in 0..8 {
                    let xs = &xb[32 * g..32 * g + 32];
                    let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
                    let mut s = 0i32;
                    for j in 0..32 { let q = nearest_int(xs[j] * id) as i8; tmp[32 * g + j] = q; s += q as i32; }
                    *self.d32.add(bi * 8 + g) = half::f16::from_f32(amax / 127.0).to_f32();
                    *self.s32.add(bi * 8 + g) = s;
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if avx2() { q8k_block_avx2(xb, &mut tmp, self.d.add(bi), self.bsums.add(bi * 16)); }
                else { self.q8k_block_scalar(xb, &mut tmp, bi); }
                #[cfg(not(target_arch = "x86_64"))]
                self.q8k_block_scalar(xb, &mut tmp, bi);
            }
            let dst = std::slice::from_raw_parts_mut(self.qs.add(bi * QK_K), QK_K);
            if layout == Layout::Natural || layout == Layout::Nat32 { dst.copy_from_slice(&tmp); } else {
                for p in 0..QK_K { dst[p] = tmp[perm_src(layout, p)]; }
            }
        }
    }
    /// Q8_K of one 256-block (ggml quantize_row_q8_K): scale from the largest-magnitude value, round half to even
    unsafe fn q8k_block_scalar(&self, xb: &[f32], tmp: &mut [i8; QK_K], bi: usize) {
        {
            {
                let (mut amax, mut max) = (0f32, 0f32);
                for &v in xb { if v.abs() > amax { amax = v.abs(); max = v; } }
                if amax == 0.0 { *self.d.add(bi) = 0.0; *tmp = [0; QK_K]; } else {
                    let iscale = -127.0 / max;
                    for j in 0..QK_K { tmp[j] = nearest_int(iscale * xb[j]).min(127) as i8; }
                    *self.d.add(bi) = 1.0 / iscale;
                }
                for g in 0..16 { *self.bsums.add(bi * 16 + g) = tmp[16 * g..16 * g + 16].iter().map(|&v| v as i16).sum(); }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("LFM3_SCALAR").is_none() && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

/// AVX2 Q8_K block: the scalar result, except that a block whose largest |x| occurs with both signs may take the
/// other sign for its scale (q and d both negate, so every dot product is unchanged)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8k_block_avx2(xb: &[f32], tmp: &mut [i8; QK_K], d: *mut f32, bsums: *mut i16) {
    use std::arch::x86_64::*;
    let p = xb.as_ptr();
    let (mut vmax, mut vmin) = (_mm256_set1_ps(f32::MIN), _mm256_set1_ps(f32::MAX));
    for j in (0..QK_K).step_by(8) { let v = _mm256_loadu_ps(p.add(j)); vmax = _mm256_max_ps(vmax, v); vmin = _mm256_min_ps(vmin, v); }
    let hmax = |v: __m256| { let m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); let m = _mm_max_ps(m, _mm_movehl_ps(m, m)); _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m))) };
    let hmin = |v: __m256| { let m = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); let m = _mm_min_ps(m, _mm_movehl_ps(m, m)); _mm_cvtss_f32(_mm_min_ss(m, _mm_movehdup_ps(m))) };
    let (mx, mn) = (hmax(vmax), hmin(vmin));
    let max = if mx >= -mn { mx } else { mn };
    if max == 0.0 { *d = 0.0; *tmp = [0; QK_K]; for g in 0..16 { *bsums.add(g) = 0; } return; }
    let iscale = -127.0 / max;
    let sc = _mm256_set1_ps(iscale); let c127 = _mm256_set1_epi32(127); let ones = _mm256_set1_epi16(1);
    for g in 0..16 {
        let a = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(16 * g)), sc)), c127);
        let b = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(16 * g + 8)), sc)), c127);
        let w = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0b11_01_10_00); // 16 i16 in order
        let q = _mm_packs_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
        _mm_storeu_si128(tmp.as_mut_ptr().add(16 * g) as *mut __m128i, q);
        let s = _mm256_madd_epi16(w, ones);
        let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        *bsums.add(g) = _mm_cvtsi128_si32(s) as i16;
    }
    *d = 1.0 / iscale;
}

/// round half to even (ggml nearest_int, 1.5*2^23 trick; also what _mm256_round_ps nearest gives), |f| < 2^22
#[inline]
fn nearest_int(f: f32) -> i32 {
    // ggml nearest_int: round half to even via the 1.5*2^23 trick
    let val = f + 12582912.0;
    (val.to_bits() & 0x007fffff) as i32 - 0x00400000
}
