// per head: RMSNorm over HD then NEOX RoPE (pairs i, i + NROT/2; optional freq factors).
// Workgroups 0..NH-1 handle q heads in place; NH..NH+NKV-1 handle k heads and append k and v to the caches at pos.
// One workgroup per (head, token): heads 0..NH-1 are q heads (normalized and rotated in place),
// NH..NH+NKV-1 are k heads (normalized, rotated and appended with v to the f16 KV cache at pos + t).
struct Step { pos: u32, nt: u32, generated: u32, pad: u32 }
@group(0) @binding(0) var<storage, read_write> Q: array<f32>;
// Q, Kin and Vin are disjoint ranges of one q|k|v|gate buffer; all bound writable so their usages match.
@group(0) @binding(1) var<storage, read_write> Kin: array<f32>;
@group(0) @binding(2) var<storage, read_write> Vin: array<f32>;
// P = q_norm[HD] | k_norm[HD] | rope freq factors[NROT/2] (ones when the layer has none)
@group(0) @binding(3) var<storage, read> P: array<f32>;
// KV cache entries are f16 pairs (pack2x16float)
@group(0) @binding(4) var<storage, read_write> KC: array<u32>;
@group(0) @binding(5) var<storage, read_write> VC: array<u32>;
@group(0) @binding(15) var<uniform> st: Step;
var<workgroup> red: array<f32, HD>;
var<workgroup> v: array<f32, HD>;
var<workgroup> yv: array<f32, HD>;
@compute @workgroup_size(HD)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let t = wg.x / (NH + NKV); let h = wg.x % (NH + NKV);
    if (t >= st.nt) { return; }
    let pos = st.pos + t;
    let isq = h < NH;
    let kh = h - select(NH, 0u, isq);
    let qb = t * NH * HD; let kb = t * KVD;
    var x: f32;
    if (isq) { x = Q[qb + h * HD + i]; } else { x = Kin[kb + kh * HD + i]; }
    red[i] = x * x; workgroupBarrier();
    for (var s = HD / 2u; s > 0u; s >>= 1u) { if (i < s) { red[i] += red[i + s]; } workgroupBarrier(); }
    let r = inverseSqrt(red[0] / f32(HD) + EPS);
    v[i] = x * r * select(P[HD + i], P[i], isq);
    workgroupBarrier();
    var y = v[i];
    let half = NROT / 2u;
    if (i < NROT) {
        let j = i % half;
        var theta = f32(pos) * pow(BASE, -2.0 * f32(j) / f32(NROT));
        if (HAS_FF) { theta = theta / P[2u * HD + j]; }
        let cs = cos(theta); let sn = sin(theta);
        if (i < half) { y = v[i] * cs - v[i + half] * sn; } else { y = v[i - half] * sn + v[i] * cs; }
    }
    yv[i] = y;
    workgroupBarrier();
    if (isq) { Q[qb + h * HD + i] = y; }
    else if (i < HD / 2u) {
        let o = (pos * KVD + kh * HD) / 2u + i;
        KC[o] = pack2x16float(vec2<f32>(yv[2u * i], yv[2u * i + 1u]));
        VC[o] = pack2x16float(vec2<f32>(Vin[kb + kh * HD + 2u * i], Vin[kb + kh * HD + 2u * i + 1u]));
    }
}
