// Q3_K: 256 weights per block, repacked 110 -> 116 bytes (29 words): hmask[32], qs[64], the 16 six-bit scales
// unpacked to one byte each (sc + 32), d (+2 pad). w = d * (sc6 - 32) * (q2 | hbit << 2) - 4 offset). 3.63 bpw in
// VRAM (3.44 in the file).
fn sc3(base: u32, is: u32) -> f32 { return f32(i32(bt(base, 96u + is)) - 32); }
fn chunk_dot(row: u32, c: u32) -> f32 {
    let base = (row * BPR + (c >> 3u)) * 29u;
    let cc = c & 7u; let n = cc >> 2u; let j = cc & 3u;
    let d = f16lo(W[base + 28u]);
    var r = 0.0;
    for (var h = 0u; h < 2u; h++) {
        var qx = 0.0;
        for (var k = 0u; k < 4u; k++) {
            let q = vec4<f32>((vec4<u32>(W[base + 8u + 8u * n + 4u * h + k]) >> (SH + 2u * j)) & vec4<u32>(3u));
            let hb = vec4<f32>((vec4<u32>(W[base + 4u * h + k]) >> (SH + 4u * n + j)) & vec4<u32>(1u));
            qx += dot(q - 4.0 * (1.0 - hb), X[xoff + c * 8u + 4u * h + k]);
        }
        r += d * sc3(base, 8u * n + 2u * j + h) * qx;
    }
    return r;
}
fn wval(row: u32, i: u32) -> f32 {
    let base = (row * BPR + i / 256u) * 29u; let e = i % 256u;
    let n = e / 128u; let r = e % 128u; let j = r / 32u; let l = r % 32u;
    let q = (bt(base, 32u + 32u * n + l) >> (2u * j)) & 3u;
    let hb = (bt(base, l) >> (4u * n + j)) & 1u;
    return f16lo(W[base + 28u]) * sc3(base, 8u * n + 2u * j + l / 16u) * (f32(q) - select(4.0, 0.0, hb == 1u));
}
fn chunk_deq(row: u32, c: u32) -> array<vec4<f32>, 8> {
    let base = (row * BPR + (c >> 3u)) * 29u;
    let cc = c & 7u; let n = cc >> 2u; let j = cc & 3u;
    let d = f16lo(W[base + 28u]);
    var o: array<vec4<f32>, 8>;
    for (var h = 0u; h < 2u; h++) {
        let s = d * sc3(base, 8u * n + 2u * j + h);
        for (var k = 0u; k < 4u; k++) {
            let q = vec4<f32>((vec4<u32>(W[base + 8u + 8u * n + 4u * h + k]) >> (SH + 2u * j)) & vec4<u32>(3u));
            let hb = vec4<f32>((vec4<u32>(W[base + 4u * h + k]) >> (SH + 4u * n + j)) & vec4<u32>(1u));
            o[4u * h + k] = s * (q - 4.0 * (1.0 - hb));
        }
    }
    return o;
}
