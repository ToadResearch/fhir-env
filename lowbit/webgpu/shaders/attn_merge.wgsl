// Combine the NS split-K partials of attn_tile.wgsl for one (token, head) per workgroup, normalize,
// and apply the per-head sigmoid output gate.
struct Step { pos: u32, nt: u32, generated: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> PO: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> PML: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<vec4<f32>>;
@group(0) @binding(15) var<uniform> st: Step;
const D4: u32 = HD / 4u;

@compute @workgroup_size(D4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let t = wg.x / NH; let h = wg.x % NH;
    if (t >= st.nt) { return; }
    var m = -3.0e38;
    for (var s = 0u; s < NS; s++) { m = max(m, PML[(s * MB + t) * NH + h].x); }
    var l = 0.0; var o = vec4<f32>(0.0);
    for (var s = 0u; s < NS; s++) {
        let idx = (s * MB + t) * NH + h;
        let ml = PML[idx];
        let w = exp(ml.x - m);
        l += ml.y * w; o += PO[idx * D4 + i] * w;
    }
    O[(t * NH + h) * D4 + i] = o / l / (1.0 + exp(-G[t * NH + h]));
}
