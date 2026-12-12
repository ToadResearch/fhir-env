// TQ2_0 (ternary, BitNet-style): 256 weights per block, repacked 66 -> 68 bytes (17 words): qs[64], d (+2 pad).
// w = (q - 1) * d with q 2-bit; weight 128*h + 32*l + m sits in bits 2l of byte 32*h + m. 2.06 bpw in the file.
fn chunk_dot(row: u32, c: u32) -> f32 {
    let base = (row * BPR + (c >> 3u)) * 17u;
    let cc = c & 7u; let hf = cc >> 2u; let l = cc & 3u;
    var acc = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let q = vec4<f32>((vec4<u32>(W[base + 8u * hf + k]) >> (SH + 2u * l)) & vec4<u32>(3u));
        acc += dot(q - 1.0, X[xoff + c * 8u + k]);
    }
    return f16lo(W[base + 16u]) * acc;
}
fn wval(row: u32, i: u32) -> f32 {
    let base = (row * BPR + i / 256u) * 17u; let e = i % 256u;
    let hf = e / 128u; let l = (e % 128u) / 32u; let m = e % 32u;
    return f16lo(W[base + 16u]) * (f32((bt(base, 32u * hf + m) >> (2u * l)) & 3u) - 1.0);
}
fn chunk_deq(row: u32, c: u32) -> array<vec4<f32>, 8> {
    let base = (row * BPR + (c >> 3u)) * 17u;
    let cc = c & 7u; let hf = cc >> 2u; let l = cc & 3u;
    let d = f16lo(W[base + 16u]);
    var o: array<vec4<f32>, 8>;
    for (var k = 0u; k < 8u; k++) { o[k] = d * (vec4<f32>((vec4<u32>(W[base + 8u * hf + k]) >> (SH + 2u * l)) & vec4<u32>(3u)) - 1.0); }
    return o;
}
