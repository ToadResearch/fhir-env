//! CPU attention over the f16 KV cache, shared by `Model::step` and `Model::forward`.
//!
//! A work unit is (run of consecutive items of one sequence, KV head, position split). It holds every query
//! that reads that KV head: the GQA group of heads for each token of the run (4 for LFM3), so each K/V row is
//! read once per unit instead of once per query head. Positions go by in tiles of `TILE` with an online
//! softmax. Per tile:
//! - scores come from a 4-query x 2-position register-blocked kernel (one f16->f32 conversion of each K chunk
//!   feeds 4 queries);
//! - exponentials are vectorized;
//! - values are accumulated dimension-chunk outer, position inner, so each query's accumulator chunk stays in a
//!   register across the tile.
//!
//! When there are fewer units than threads (decode of one or two sequences), the run's position span is split
//! (split-K) and the partial (max, sum, acc) of each split are merged afterwards.
//! Results equal the two-pass softmax up to float rounding order.
use crate::pool::Pool;
use half::f16;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const TILE: usize = 64;
const NEG: f32 = -3.0e38;
/// minimum positions per split: below this, splitting costs more in merges than it gains in threads
const MIN_SPLIT: usize = 256;

/// items t0..t1 (indices into the batch) are consecutive tokens of one sequence whose K/V cache rows are at
/// kc / vc ([position][n_kv * head_dim] f16), already holding every position up to the run's last item
pub struct Run { pub t0: usize, pub t1: usize, pub kc: *const f16, pub vc: *const f16 }
unsafe impl Send for Run {}
unsafe impl Sync for Run {}

pub struct Shape { pub n_head: usize, pub n_kv: usize, pub head_dim: usize, pub window: usize, pub scale: f32 }

#[derive(Clone, Copy)]
struct P<T>(*mut T);
unsafe impl<T> Send for P<T> {}
unsafe impl<T> Sync for P<T> {}
impl<T> P<T> { #[inline] fn at(&self, i: usize) -> *mut T { unsafe { self.0.add(i) } } }

#[inline]
fn win_lo(qp: usize, window: usize) -> usize { if window > 0 { (qp + 1).saturating_sub(window) } else { 0 } }

/// out[t * nh * hd + h * hd ..] = sigmoid(g[t * nh + h]) * softmax(q_t,h . K) V for every item t and head h.
/// q: [n][n_head * head_dim], g: [n][n_head], pos: position of each item.
pub fn attention(pool: &Pool, sh: &Shape, q: &[f32], g: &[f32], pos: &[usize], runs: &[Run], out: &mut [f32]) {
    let (nh, nkv, hd) = (sh.n_head, sh.n_kv, sh.head_dim);
    let grp = nh / nkv;
    assert!(hd % 8 == 0 && nh % nkv == 0);
    let n = pos.len();
    let nth = pool.n;
    // splits per run: enough units to occupy the threads twice over, at least MIN_SPLIT positions each
    let spans: Vec<(usize, usize)> = runs.iter().map(|r| (win_lo(pos[r.t0], sh.window), pos[r.t1 - 1] + 1)).collect();
    let base = runs.len() * nkv;
    let want = (2 * nth).div_ceil(base.max(1));
    let splits: Vec<usize> = spans.iter().map(|&(lo, hi)| want.min((hi - lo).div_ceil(MIN_SPLIT)).clamp(1, 64)).collect();
    let smax = *splits.iter().max().unwrap_or(&1);
    // units: (run, kv head, split, c0, c1)
    let mut units = vec![];
    for (ri, &(lo, hi)) in spans.iter().enumerate() {
        let s = splits[ri];
        let csz = (hi - lo).div_ceil(s).div_ceil(TILE) * TILE;
        for kh in 0..nkv { for sp in 0..s { let c0 = lo + sp * csz; let c1 = (c0 + csz).min(hi); if c0 < c1 || sp == 0 { units.push((ri, kh, sp, c0, c1.max(c0))); } } }
    }
    // partials per (split, item, head): max, sum, acc[hd]
    let nq_all = n * nh;
    let mut pm = vec![NEG; smax * nq_all]; let mut pl = vec![0f32; smax * nq_all]; let mut pa = vec![0f32; smax * nq_all * hd];
    let (pmp, plp, pap) = (P(pm.as_mut_ptr()), P(pl.as_mut_ptr()), P(pa.as_mut_ptr()));
    let next = AtomicUsize::new(0);
    let simd = simd_on();
    pool.run(|_, _| {
        let mut sc = vec![0f32; grp * TILE];
        loop {
            let u = next.fetch_add(1, Ordering::Relaxed);
            if u >= units.len() { break; }
            let (ri, kh, sp, c0, c1) = units[u];
            let r = &runs[ri];
            let kvd = nkv * hd;
            for t in r.t0..r.t1 {
                let qp = pos[t]; let lo = win_lo(qp, sh.window).max(c0); let hi = (qp + 1).min(c1);
                if lo >= hi { continue; }
                let h0 = kh * grp;
                let qrow = |j: usize| unsafe { q.as_ptr().add((t * nh + h0 + j) * hd) };
                let pidx = |j: usize| sp * nq_all + t * nh + h0 + j;
                let mut m = [NEG; 8]; let mut l = [0f32; 8];
                let mut p0 = lo;
                while p0 < hi {
                    let tp = (hi - p0).min(TILE);
                    // scores: grp x tp
                    unsafe {
                        let kb = r.kc.add(p0 * kvd + kh * hd) as *const u16;
                        let mut j = 0;
                        while j < grp {
                            let nj = (grp - j).min(4);
                            let qs = [qrow(j), qrow(j + 1.min(nj - 1)), qrow(j + 2.min(nj - 1)), qrow(j + 3.min(nj - 1))];
                            scores4(simd, qs, kb, kvd, tp, hd, sh.scale, &mut sc[j * TILE..], nj);
                            j += 4;
                        }
                    }
                    // online softmax per query
                    let mut alpha = [1f32; 8];
                    for j in 0..grp {
                        let s = &mut sc[j * TILE..j * TILE + tp];
                        let mx = s.iter().fold(NEG, |a, &b| a.max(b));
                        let mn = m[j].max(mx);
                        alpha[j] = if m[j] <= NEG { 0.0 } else { (m[j] - mn).exp() };
                        let sum = exp_sub(simd, s, mn);
                        l[j] = l[j] * alpha[j] + sum; m[j] = mn;
                    }
                    // values
                    unsafe {
                        let vb = r.vc.add(p0 * kvd + kh * hd) as *const u16;
                        let mut j = 0;
                        while j < grp {
                            let nj = (grp - j).min(4);
                            let accs = [pap.at(pidx(j) * hd), pap.at(pidx(j + 1.min(nj - 1)) * hd), pap.at(pidx(j + 2.min(nj - 1)) * hd), pap.at(pidx(j + 3.min(nj - 1)) * hd)];
                            let al = [alpha[j], alpha[j + 1.min(nj - 1)], alpha[j + 2.min(nj - 1)], alpha[j + 3.min(nj - 1)]];
                            values4(simd, accs, al, &sc[j * TILE..], vb, kvd, tp, hd, nj);
                            j += 4;
                        }
                    }
                    p0 += tp;
                }
                for j in 0..grp { unsafe { *pmp.at(pidx(j)) = m[j]; *plp.at(pidx(j)) = l[j]; } }
            }
        }
    });
    // merge the splits, normalize, gate
    let op = P(out.as_mut_ptr());
    let item_run: Vec<usize> = { let mut v = vec![0; n]; for (ri, r) in runs.iter().enumerate() { for t in r.t0..r.t1 { v[t] = ri; } } v };
    let (pm, pl, pa) = (&pm, &pl, &pa);
    pool.run(|tid, nth| {
        let mut i = tid;
        while i < nq_all {
            let s_n = splits[item_run[i / nh]];
            let mx = (0..s_n).map(|s| pm[s * nq_all + i]).fold(NEG, f32::max);
            let mut den = 0f32; let mut w = [0f32; 64];
            for s in 0..s_n { let ms = pm[s * nq_all + i]; w[s] = if ms <= NEG { 0.0 } else { (ms - mx).exp() }; den += w[s] * pl[s * nq_all + i]; }
            let gs = 1.0 / (1.0 + (-g[i]).exp());
            let f = if den > 0.0 { gs / den } else { 0.0 };
            for d in 0..hd {
                let mut a = 0f32;
                for s in 0..s_n { a += w[s] * pa[(s * nq_all + i) * hd + d]; }
                unsafe { *op.at(i * hd + d) = a * f; }
            }
            i += nth;
        }
    });
}

fn simd_on() -> bool {
    #[cfg(target_arch = "x86_64")]
    { crate::kernels::avx2_on() }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// s[j * TILE + p] = scale * q_j . K[p] for p < tp, j < nj (q pointers past nj repeat the last one)
#[inline]
unsafe fn scores4(simd: bool, qs: [*const f32; 4], kb: *const u16, kstride: usize, tp: usize, hd: usize, scale: f32, s: &mut [f32], nj: usize) {
    #[cfg(target_arch = "x86_64")]
    if simd { return avx2::scores4(qs, kb, kstride, tp, hd, scale, s, nj); }
    let _ = simd;
    for p in 0..tp {
        let k = std::slice::from_raw_parts(kb.add(p * kstride) as *const f16, hd);
        for j in 0..nj {
            let qv = std::slice::from_raw_parts(qs[j], hd);
            s[j * TILE + p] = scale * qv.iter().zip(k).map(|(a, b)| a * b.to_f32()).sum::<f32>();
        }
    }
}

/// s[p] = exp(s[p] - m) in place, returns the sum
#[inline]
fn exp_sub(simd: bool, s: &mut [f32], m: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd { return unsafe { avx2::exp_sub(s, m) }; }
    let _ = simd;
    let mut sum = 0f32; for x in s.iter_mut() { *x = (*x - m).exp(); sum += *x; } sum
}

/// acc_j = acc_j * alpha_j + sum_p e[j * TILE + p] * V[p]
#[inline]
unsafe fn values4(simd: bool, accs: [*mut f32; 4], alpha: [f32; 4], e: &[f32], vb: *const u16, vstride: usize, tp: usize, hd: usize, nj: usize) {
    #[cfg(target_arch = "x86_64")]
    if simd { return avx2::values4(accs, alpha, e, vb, vstride, tp, hd, nj); }
    let _ = simd;
    for j in 0..nj {
        let a = std::slice::from_raw_parts_mut(accs[j], hd);
        for x in a.iter_mut() { *x *= alpha[j]; }
        for p in 0..tp {
            let v = std::slice::from_raw_parts(vb.add(p * vstride) as *const f16, hd);
            let w = e[j * TILE + p];
            for (x, y) in a.iter_mut().zip(v) { *x += w * y.to_f32(); }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::TILE;
    use std::arch::x86_64::*;

    /// 8 vectors -> one vector of their 8 horizontal sums (in input order)
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum8(v: [__m256; 8]) -> __m256 {
        let t0 = _mm256_hadd_ps(v[0], v[1]); let t1 = _mm256_hadd_ps(v[2], v[3]);
        let t2 = _mm256_hadd_ps(v[4], v[5]); let t3 = _mm256_hadd_ps(v[6], v[7]);
        let u0 = _mm256_hadd_ps(t0, t1); let u1 = _mm256_hadd_ps(t2, t3);
        _mm256_add_ps(_mm256_permute2f128_ps(u0, u1, 0x20), _mm256_permute2f128_ps(u0, u1, 0x31))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn scores4(qs: [*const f32; 4], kb: *const u16, ks: usize, tp: usize, hd: usize, scale: f32, s: &mut [f32], nj: usize) {
        let sv = _mm256_set1_ps(scale);
        let mut p = 0;
        let mut out = [0f32; 8];
        while p < tp {
            let two = p + 1 < tp;
            let k0 = kb.add(p * ks); let k1 = if two { kb.add((p + 1) * ks) } else { k0 };
            let mut a = [_mm256_setzero_ps(); 8];
            let mut i = 0;
            while i < hd {
                let x0 = _mm256_cvtph_ps(_mm_loadu_si128(k0.add(i) as *const __m128i));
                let x1 = _mm256_cvtph_ps(_mm_loadu_si128(k1.add(i) as *const __m128i));
                for j in 0..4 {
                    let qv = _mm256_loadu_ps(qs[j].add(i));
                    a[j] = _mm256_fmadd_ps(qv, x0, a[j]);
                    a[4 + j] = _mm256_fmadd_ps(qv, x1, a[4 + j]);
                }
                i += 8;
            }
            _mm256_storeu_ps(out.as_mut_ptr(), _mm256_mul_ps(hsum8(a), sv));
            for j in 0..nj { s[j * TILE + p] = out[j]; if two { s[j * TILE + p + 1] = out[4 + j]; } }
            p += 2;
        }
    }

    /// exp(x) for x <= 0 (Cephes expf polynomial, ~1 ulp); x below -87 gives 0
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn exp_neg(x: __m256) -> __m256 {
        let under = _mm256_cmp_ps(x, _mm256_set1_ps(-87.0), _CMP_LT_OQ);
        let x = _mm256_max_ps(x, _mm256_set1_ps(-87.0));
        let fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.121_944_4e-4), r);
        let mut y = _mm256_set1_ps(1.987_569_1e-4);
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.398_199_9e-3));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.333_452e-3));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.166_579_6e-2));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(0.166_666_65));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(0.5));
        y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0)));
        let e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
        _mm256_andnot_ps(under, _mm256_mul_ps(y, _mm256_castsi256_ps(e)))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn exp_sub(s: &mut [f32], m: f32) -> f32 {
        let mv = _mm256_set1_ps(m);
        let n = s.len(); let mut i = 0; let mut acc = _mm256_setzero_ps();
        while i + 8 <= n {
            let p = s.as_mut_ptr().add(i);
            let e = exp_neg(_mm256_sub_ps(_mm256_loadu_ps(p), mv));
            _mm256_storeu_ps(p, e); acc = _mm256_add_ps(acc, e); i += 8;
        }
        let mut t = [0f32; 8]; _mm256_storeu_ps(t.as_mut_ptr(), acc);
        let mut sum: f32 = t.iter().sum();
        while i < n { let e = (s[i] - m).exp(); let e = if s[i] - m < -87.0 { 0.0 } else { e }; s[i] = e; sum += e; i += 1; }
        sum
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn values4(accs: [*mut f32; 4], alpha: [f32; 4], e: &[f32], vb: *const u16, vs: usize, tp: usize, hd: usize, nj: usize) {
        let al = [_mm256_set1_ps(alpha[0]), _mm256_set1_ps(alpha[1]), _mm256_set1_ps(alpha[2]), _mm256_set1_ps(alpha[3])];
        let mut c = 0;
        while c < hd {
            let mut a = [_mm256_setzero_ps(); 4];
            for j in 0..nj { a[j] = _mm256_mul_ps(_mm256_loadu_ps(accs[j].add(c)), al[j]); }
            for p in 0..tp {
                let v = _mm256_cvtph_ps(_mm_loadu_si128(vb.add(p * vs + c) as *const __m128i));
                for j in 0..nj { a[j] = _mm256_fmadd_ps(_mm256_set1_ps(*e.get_unchecked(j * TILE + p)), v, a[j]); }
            }
            for j in 0..nj { _mm256_storeu_ps(accs[j].add(c), a[j]); }
            c += 8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(state: &mut u64) -> f32 { *state ^= *state << 13; *state ^= *state >> 7; *state ^= *state << 17; ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }

    /// new attention vs a two-pass f64 reference: decode runs, a prefill run, full and sliding windows
    #[test]
    fn matches_reference() {
        let (nh, nkv, hd) = (16, 4, 128); let kvd = nkv * hd;
        let mut s = 0x1234_5678_9abc_def0u64;
        for &window in &[0usize, 256] {
            for threads in [1usize, 3, 8] {
                let pool = Pool::new(threads);
                // three sequences: lengths after this batch 1, 700 (a 32-token prefill run), 2900 (decode)
                let lens = [1usize, 700, 2900]; let counts = [1usize, 32, 1];
                let caches: Vec<(Vec<f16>, Vec<f16>)> = lens.iter().map(|&l| ((0..l * kvd).map(|_| f16::from_f32(rnd(&mut s) * 3.0)).collect(), (0..l * kvd).map(|_| f16::from_f32(rnd(&mut s))).collect())).collect();
                let mut pos = vec![]; let mut runs = vec![];
                for (si, (&l, &c)) in lens.iter().zip(&counts).enumerate() {
                    let t0 = pos.len(); for k in 0..c { pos.push(l - c + k); }
                    runs.push(Run { t0, t1: pos.len(), kc: caches[si].0.as_ptr(), vc: caches[si].1.as_ptr() });
                }
                let n = pos.len();
                let q: Vec<f32> = (0..n * nh * hd).map(|_| rnd(&mut s)).collect(); let g: Vec<f32> = (0..n * nh).map(|_| rnd(&mut s)).collect();
                let mut out = vec![0f32; n * nh * hd];
                let sh = Shape { n_head: nh, n_kv: nkv, head_dim: hd, window, scale: 1.0 / (hd as f32).sqrt() };
                attention(&pool, &sh, &q, &g, &pos, &runs, &mut out);
                let mut worst = 0f64;
                for (ri, r) in runs.iter().enumerate() { for t in r.t0..r.t1 { for h in 0..nh {
                    let (kc, vc) = &caches[ri]; let kh = h / (nh / nkv); let qp = pos[t]; let lo = win_lo(qp, window);
                    let qv = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                    let sc: Vec<f64> = (lo..=qp).map(|p| (0..hd).map(|d| qv[d] as f64 * kc[p * kvd + kh * hd + d].to_f32() as f64).sum::<f64>() * sh.scale as f64).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max); let w: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect(); let den: f64 = w.iter().sum();
                    let gs = 1.0 / (1.0 + (-g[t * nh + h] as f64).exp());
                    for d in 0..hd {
                        let r: f64 = (lo..=qp).zip(&w).map(|(p, wi)| wi * vc[p * kvd + kh * hd + d].to_f32() as f64).sum::<f64>() / den * gs;
                        worst = worst.max((r - out[(t * nh + h) * hd + d] as f64).abs());
                    }
                } } }
                assert!(worst < 2e-5, "window {window} threads {threads}: max abs error {worst}");
            }
        }
    }
}
