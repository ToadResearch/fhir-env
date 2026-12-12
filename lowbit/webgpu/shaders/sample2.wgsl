// Sampler stage 2, one workgroup: merge the NTILE sorted top-64 lists into the exact global top 64, then
// pick on thread 0 (temperature -> min_p -> top_k -> top_p -> draw, as vLLM; temperature 0 = greedy). The
// token goes to TOK[0] (the next step's embedding input) and OUT[slot]; the step advances on the GPU.
struct Step { pos: u32, nt: u32, generated: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> CV: array<f32>;
@group(0) @binding(1) var<storage, read> CI: array<u32>;
@group(0) @binding(2) var<storage, read_write> SP: array<u32>;
@group(0) @binding(3) var<storage, read_write> TOK: array<u32>;
@group(0) @binding(4) var<storage, read_write> st: Step;
var<workgroup> head: array<u32, 512>;
var<workgroup> rv: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;
var<workgroup> rl: array<u32, 256>;
var<workgroup> tv: array<f32, 64>;
var<workgroup> ti: array<u32, 64>;
fn above(a: f32, ia: u32, b: f32, ib: u32) -> bool { return a > b || (a == b && ia < ib); }
fn pcg(x: u32) -> u32 { let s = x * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    for (var l = li; l < 512u; l += 256u) { head[l] = 0u; }
    workgroupBarrier();
    for (var j = 0u; j < 64u; j++) {
        var bv = -3.4e38; var bi = 0xffffffffu; var bl = 0u;
        for (var l = li; l < NTILE; l += 256u) {
            if (head[l] < 64u) { let v = CV[l * 64u + head[l]]; let id = CI[l * 64u + head[l]];
                if (above(v, id, bv, bi)) { bv = v; bi = id; bl = l; } }
        }
        rv[li] = bv; ri[li] = bi; rl[li] = bl; workgroupBarrier();
        for (var s = 128u; s > 0u; s >>= 1u) {
            if (li < s && above(rv[li + s], ri[li + s], rv[li], ri[li])) { rv[li] = rv[li + s]; ri[li] = ri[li + s]; rl[li] = rl[li + s]; }
            workgroupBarrier();
        }
        if (li == 0u) { tv[j] = rv[0]; ti[j] = ri[0]; head[rl[0]] += 1u; }
        workgroupBarrier();
    }
    if (li != 0u) { return; }
    let temp = bitcast<f32>(SP[2]);
    var k = SP[1]; if (k == 0u || k > 64u) { k = 64u; }
    var tok = ti[0];
    if (temp > 0.0 && k > 1u) {
        var p: array<f32, 64>;
        var sum = 0.0;
        for (var j = 0u; j < k; j++) { p[j] = exp((tv[j] - tv[0]) / temp); sum += p[j]; }
        for (var j = 0u; j < k; j++) { p[j] = p[j] / sum; }
        // min_p: drop p < min_p * p_max; top_p: keep the smallest top set reaching top_p
        let min_p = bitcast<f32>(SP[4]); let top_p = bitcast<f32>(SP[3]);
        var keep = k;
        if (min_p > 0.0) { for (var j = 1u; j < keep; j++) { if (p[j] < min_p * p[0]) { keep = j; break; } } }
        if (top_p > 0.0 && top_p < 1.0) {
            var acc = 0.0; for (var j = 0u; j < keep; j++) { acc += p[j]; if (acc >= top_p) { keep = j + 1u; break; } }
        }
        var tot = 0.0; for (var j = 0u; j < keep; j++) { tot += p[j]; }
        let u = f32(pcg(SP[5] ^ pcg(SP[6] + 0x9e3779b9u)) >> 8u) / 16777216.0 * tot;
        var c = 0.0; tok = ti[keep - 1u];
        for (var j = 0u; j < keep; j++) { c += p[j]; if (u < c) { tok = ti[j]; break; } }
    }
    TOK[0] = tok;
    st.pos = st.pos + st.nt; st.nt = 1u; st.generated = st.generated + 1u;
    SP[6] = SP[6] + 1u;
    SP[32u + tok / 32u] = SP[32u + tok / 32u] | (1u << (tok % 32u));
    SP[32u + W + tok] = SP[32u + W + tok] + 1u;
}
