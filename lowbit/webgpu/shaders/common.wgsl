// Shared helpers with no weight-buffer access.
const SH = vec4<u32>(0u, 8u, 16u, 24u);
fn sum4(v: vec4<f32>) -> f32 { return v.x + v.y + v.z + v.w; }
fn f16lo(w: u32) -> f32 { return unpack2x16float(w).x; }
// word offset of the current token's row of X (vec4 units); set by batched kernels before chunk_dot
var<private> xoff: u32 = 0u;
// per-pass state: decode position of token 0 and the number of tokens in this pass (prefill chunk or 1)
struct Step { pos: u32, nt: u32, generated: u32, pad: u32 }
