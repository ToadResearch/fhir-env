// Q8_0: 32 weights per block, w = q * d, q int8. SoA: 8 code words per block (4 weights per word), then the
// f16 scales in pairs from word SOFF. 8.5 bpw.
fn i8x4(w: u32) -> vec4<f32> { return vec4<f32>(bitcast<vec4<i32>>(vec4<u32>(w) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u)); }
fn chunk_dot(row: u32, c: u32) -> f32 {
    let bi = row * BPR + c;
    var acc = 0.0;
    for (var k = 0u; k < 8u; k++) { acc += dot(i8x4(W[bi * 8u + k]), X[xoff + c * 8u + k]); }
    return soa_scale(bi) * acc;
}
fn wval(row: u32, i: u32) -> f32 {
    let bi = row * BPR + i / 32u; let e = i % 32u;
    let q = bitcast<i32>(W[bi * 8u + e / 4u] << (24u - 8u * (e % 4u))) >> 24u;
    return soa_scale(bi) * f32(q);
}
fn chunk_deq(row: u32, c: u32) -> array<vec4<f32>, 8> {
    let bi = row * BPR + c; let d = soa_scale(bi);
    var o: array<vec4<f32>, 8>;
    for (var k = 0u; k < 8u; k++) { o[k] = d * i8x4(W[bi * 8u + k]); }
    return o;
}
