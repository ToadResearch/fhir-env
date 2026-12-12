// Q1_0 (PrismML): 128 weights per block, w = bit ? d : -d. SoA: 4 code words per block (32 weights per word),
// S holds the f16 scales in pairs. 1.125 bpw.
fn chunk_dot(row: u32, c: u32) -> f32 {
    let bi = row * BPR + (c >> 2u);
    let w = vec4<u32>(W[bi * 4u + (c & 3u)]);
    var acc = 0.0; var sx = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let xv = X[xoff + c * 8u + k];
        let b = vec4<f32>((w >> (vec4<u32>(0u, 1u, 2u, 3u) + 4u * k)) & vec4<u32>(1u));
        acc += dot(b, xv); sx += sum4(xv);
    }
    return soa_scale(bi) * (2.0 * acc - sx);
}
fn wval(row: u32, i: u32) -> f32 {
    let bi = row * BPR + i / 128u; let e = i % 128u;
    let b = (W[bi * 4u + e / 32u] >> (e % 32u)) & 1u;
    let d = soa_scale(bi);
    return select(-d, d, b == 1u);
}
fn chunk_deq(row: u32, c: u32) -> array<vec4<f32>, 8> {
    let bi = row * BPR + (c >> 2u);
    let w = vec4<u32>(W[bi * 4u + (c & 3u)]); let d = soa_scale(bi);
    var o: array<vec4<f32>, 8>;
    for (var k = 0u; k < 8u; k++) { o[k] = (2.0 * vec4<f32>((w >> (vec4<u32>(0u, 1u, 2u, 3u) + 4u * k)) & vec4<u32>(1u)) - 1.0) * d; }
    return o;
}
