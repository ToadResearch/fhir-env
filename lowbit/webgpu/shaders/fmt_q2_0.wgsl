// Q2_0 (PrismML): 64 weights per block, w = (q - 1) * d, q in 0..3 (2 bits, little-endian within each byte).
// SoA: W holds 4 code words per block (16 weights per word), S holds the f16 scales in pairs. 2.25 bpw.
fn chunk_dot(row: u32, c: u32) -> f32 {
    let bi = row * BPR + (c >> 1u);
    let wb = bi * 4u + (c & 1u) * 2u;
    var acc = 0.0; var sx = 0.0;
    for (var h = 0u; h < 2u; h++) {
        let w = vec4<u32>(W[wb + h]);
        for (var k = 0u; k < 4u; k++) {
            let xv = X[xoff + c * 8u + h * 4u + k];
            let q = vec4<f32>((w >> (vec4<u32>(0u, 2u, 4u, 6u) + 8u * k)) & vec4<u32>(3u));
            acc += dot(q, xv); sx += sum4(xv);
        }
    }
    return soa_scale(bi) * (acc - sx);
}
fn wval(row: u32, i: u32) -> f32 {
    let bi = row * BPR + i / 64u; let e = i % 64u;
    let q = (W[bi * 4u + e / 16u] >> (2u * (e % 16u))) & 3u;
    return soa_scale(bi) * (f32(q) - 1.0);
}
// the chunk's 32 weights, decoded once (prefill reuses them for every token of the pass)
fn chunk_deq(row: u32, c: u32) -> array<vec4<f32>, 8> {
    let bi = row * BPR + (c >> 1u);
    let wb = bi * 4u + (c & 1u) * 2u; let d = soa_scale(bi);
    var o: array<vec4<f32>, 8>;
    for (var h = 0u; h < 2u; h++) {
        let w = vec4<u32>(W[wb + h]);
        for (var k = 0u; k < 4u; k++) { o[h * 4u + k] = (vec4<f32>((w >> (vec4<u32>(0u, 2u, 4u, 6u) + 8u * k)) & vec4<u32>(3u)) - 1.0) * d; }
    }
    return o;
}
