// Sampler stage 1, one workgroup per 256-entry vocabulary tile: apply min_tokens, repetition, frequency and
// presence (vLLM order) to the logits, sort the tile descending (bitonic) and keep its top 64.
// The host prepends: const V (vocab), NTILE (ceil(V / 256)), W (bitmap words).
// SP: u32 words. [0..32) header (see Params in lib.rs), [32, 32+W) seen bitmap (prompt + output),
// [32+W, 32+W+V) output-token counts.
@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read> SP: array<u32>;
@group(0) @binding(2) var<storage, read_write> CV: array<f32>;
@group(0) @binding(3) var<storage, read_write> CI: array<u32>;
var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;
fn adjust(i: u32, x: f32) -> f32 {
    var v = x;
    let flags = SP[7];
    if ((flags & 1u) != 0u) { // min_tokens: stop ids masked until enough tokens
        if (SP[6] < SP[10]) { for (var k = 0u; k < min(SP[11], 4u); k++) { if (SP[12u + k] == i) { v = -3.0e38; } } }
    }
    if ((flags & 2u) != 0u) { // repetition over prompt + output
        if (((SP[32u + i / 32u] >> (i % 32u)) & 1u) != 0u) {
            let r = bitcast<f32>(SP[0]);
            v = select(v * r, v / r, v > 0.0);
        }
    }
    if ((flags & 4u) != 0u) { // frequency and presence over this reply
        let c = f32(SP[32u + W + i]);
        v = v - bitcast<f32>(SP[8]) * c - select(0.0, bitcast<f32>(SP[9]), c > 0.0);
    }
    return v;
}
// true when (a, ia) ranks above (b, ib): larger value, ties to the lower id
fn above(a: f32, ia: u32, b: f32, ib: u32) -> bool { return a > b || (a == b && ia < ib); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = wg.x * 256u + li;
    if (i < V) { sv[li] = adjust(i, L[i]); si[li] = i; } else { sv[li] = -3.4e38; si[li] = 0xffffffffu; }
    workgroupBarrier();
    for (var k = 2u; k <= 256u; k <<= 1u) {
        for (var j = k >> 1u; j > 0u; j >>= 1u) {
            let p = li ^ j;
            if (p > li) {
                let desc = (li & k) == 0u;
                let swap = select(above(sv[li], si[li], sv[p], si[p]), above(sv[p], si[p], sv[li], si[li]), desc);
                if (swap) { let tv = sv[li]; sv[li] = sv[p]; sv[p] = tv; let ti = si[li]; si[li] = si[p]; si[p] = ti; }
            }
            workgroupBarrier();
        }
    }
    if (li < 64u) { CV[wg.x * 64u + li] = sv[li]; CI[wg.x * 64u + li] = si[li]; }
}
