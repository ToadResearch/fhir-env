// Tiled split-K attention (flash-attention with an online softmax). One workgroup per
// (KV head, group of TG tokens, split): its Q = TG * (NH / NKV) queries share every K/V tile, which is
// loaded into workgroup memory once instead of once per (token, head). The causal span of the group
// is cut into NS chunks so long contexts fill the GPU; each chunk writes an unnormalized partial
// (acc, running max, running sum) that attn_merge.wgsl combines. Empty chunks write zeros.
struct Step { pos: u32, nt: u32, generated: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> Q: array<vec4<f32>>;
// KV cache: 4 f16 values per vec2<u32>
@group(0) @binding(1) var<storage, read> KC: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> VC: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> PO: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> PML: array<vec2<f32>>;
@group(0) @binding(15) var<uniform> st: Step;
fn h4(p: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y)); }

const G: u32 = NH / NKV;
const NQ: u32 = TG * G;
const TILE: u32 = 16u;
const D4: u32 = HD / 4u;
const LANES: u32 = HD / D4;          // threads sharing one dim vec4 in the value pass
const QPT: u32 = (NQ + LANES - 1u) / LANES;
const NEG: f32 = -3.0e38;
// prefill (32 queries x 16 positions = 4 scores per thread): register-blocked score phase
const BLOCKED: bool = NQ * TILE == 4u * HD;

var<workgroup> kt: array<vec2<u32>, TILE * D4>;
var<workgroup> vt: array<vec2<u32>, TILE * D4>;
var<workgroup> sc: array<f32, NQ * TILE>;
var<workgroup> rm: array<f32, NQ>;
var<workgroup> rl: array<f32, NQ>;
var<workgroup> ra: array<f32, NQ>;

fn win_lo(qp: u32) -> u32 { if (SWA > 0u && qp + 1u > SWA) { return qp + 1u - SWA; } return 0u; }

@compute @workgroup_size(HD)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let kh = wg.x % NKV; let r = wg.x / NKV; let tg = r % NTG; let sp = r / NTG;
    let t0 = tg * TG;
    if (t0 >= st.nt) { return; }
    let t1 = min(t0 + TG, st.nt);
    let lo = win_lo(st.pos + t0); let hi = st.pos + t1;
    let csz = ((hi - lo + NS - 1u) / NS + TILE - 1u) / TILE * TILE;
    let c0 = lo + sp * csz; let c1 = min(c0 + csz, hi);
    if (i < NQ) { rm[i] = NEG; rl[i] = 0.0; }
    let dq = i % D4; let qg = i / D4;
    var acc: array<vec4<f32>, QPT>;
    for (var p0 = c0; p0 < c1; p0 += TILE) {
        workgroupBarrier();
        for (var w = i; w < TILE * D4; w += HD) {
            let p = p0 + w / D4;
            if (p < c1) { let a = (p * KVD + kh * HD) / 4u + w % D4; kt[w] = KC[a]; vt[w] = VC[a]; }
            else { kt[w] = vec2<u32>(0u); vt[w] = vec2<u32>(0u); }
        }
        workgroupBarrier();
        if (BLOCKED) {
            // one 2-query x 2-position block per thread (NQ * TILE == 4 * HD): each loaded Q and K vec4 feeds two dots
            let qa = (i / (TILE / 2u)) * 2u; let pa = (i % (TILE / 2u)) * 2u;
            var d00 = 0.0; var d01 = 0.0; var d10 = 0.0; var d11 = 0.0;
            let ta = t0 + qa / G; let tb = t0 + (qa + 1u) / G;
            let qb0 = (ta * NH + kh * G + qa % G) * D4; let qb1 = (tb * NH + kh * G + (qa + 1u) % G) * D4;
            let k0 = pa * D4; let k1 = (pa + 1u) * D4;
            for (var k = 0u; k < D4; k++) {
                let x0 = Q[qb0 + k]; let x1 = Q[qb1 + k]; let y0 = h4(kt[k0 + k]); let y1 = h4(kt[k1 + k]);
                d00 += dot(x0, y0); d01 += dot(x0, y1); d10 += dot(x1, y0); d11 += dot(x1, y1);
            }
            for (var e = 0u; e < 4u; e++) {
                let q = qa + e / 2u; let pj = pa + e % 2u; let p = p0 + pj;
                let t = t0 + q / G; let qp = st.pos + t;
                let d = select(select(d00, d01, e == 1u), select(d10, d11, e == 3u), e >= 2u);
                sc[q * TILE + pj] = select(NEG, d * SCALE, t < t1 && p < c1 && p <= qp && p >= win_lo(qp));
            }
        } else {
        for (var w = i; w < NQ * TILE; w += HD) {
            let q = w / TILE; let pj = w % TILE; let p = p0 + pj;
            let t = t0 + q / G; let h = kh * G + q % G; let qp = st.pos + t;
            var s = NEG;
            if (t < t1 && p < c1 && p <= qp && p >= win_lo(qp)) {
                let qb = (t * NH + h) * D4; let kb = pj * D4;
                var d = 0.0;
                for (var k = 0u; k < D4; k++) { d += dot(Q[qb + k], h4(kt[kb + k])); }
                s = d * SCALE;
            }
            sc[w] = s;
        }
        }
        workgroupBarrier();
        if (i < NQ) {
            let mo = rm[i];
            var m = mo;
            for (var pj = 0u; pj < TILE; pj++) { m = max(m, sc[i * TILE + pj]); }
            var l = 0.0;
            for (var pj = 0u; pj < TILE; pj++) {
                let s = sc[i * TILE + pj];
                let e = select(0.0, exp(s - m), s > -1.0e38);
                sc[i * TILE + pj] = e; l += e;
            }
            let a = exp(mo - m);
            ra[i] = a; rl[i] = rl[i] * a + l; rm[i] = m;
        }
        workgroupBarrier();
        for (var k = 0u; k < QPT; k++) {
            let q = qg + LANES * k;
            if (q < NQ) {
                var a = acc[k] * ra[q];
                for (var pj = 0u; pj < TILE; pj++) { a += sc[q * TILE + pj] * h4(vt[pj * D4 + dq]); }
                acc[k] = a;
            }
        }
    }
    workgroupBarrier();
    for (var k = 0u; k < QPT; k++) {
        let q = qg + LANES * k;
        let t = t0 + q / G;
        if (q < NQ && t < t1) {
            let pidx = (sp * MB + t) * NH + kh * G + q % G;
            PO[pidx * D4 + dq] = acc[k];
            if (dq == 0u) { PML[pidx] = vec2<f32>(rm[q], rl[q]); }
        }
    }
}
