// Q2_K: 256 weights per block (84 bytes = 21 words): scales[16] (4-bit scale | 4-bit min), qs[64], d, dmin.
// w = d * sc * q - dmin * m, q 2-bit. 2.625 bpw.
fn chunk_dot(row: u32, c: u32) -> f32 {
    let base = (row * BPR + (c >> 3u)) * 21u;
    let cc = c & 7u; let n = cc >> 2u; let j = cc & 3u;
    let dm = unpack2x16float(W[base + 20u]);
    var r = 0.0;
    for (var h = 0u; h < 2u; h++) {
        let sc = bt(base, 8u * n + 2u * j + h);
        var qx = 0.0; var sx = 0.0;
        for (var k = 0u; k < 4u; k++) {
            let q = vec4<f32>((vec4<u32>(W[base + 4u + 8u * n + 4u * h + k]) >> (SH + 2u * j)) & vec4<u32>(3u));
            let xv = X[xoff + c * 8u + 4u * h + k];
            qx += dot(q, xv); sx += sum4(xv);
        }
        r += dm.x * f32(sc & 0xFu) * qx - dm.y * f32(sc >> 4u) * sx;
    }
    return r;
}
fn wval(row: u32, i: u32) -> f32 {
    let base = (row * BPR + i / 256u) * 21u; let e = i % 256u;
    let n = e / 128u; let r = e % 128u; let j = r / 32u; let l = r % 32u;
    let q = (bt(base, 16u + 32u * n + l) >> (2u * j)) & 3u;
    let sc = bt(base, 8u * n + 2u * j + l / 16u);
    let dm = unpack2x16float(W[base + 20u]);
    return dm.x * f32(sc & 0xFu) * f32(q) - dm.y * f32(sc >> 4u);
}
fn chunk_deq(row: u32, c: u32) -> array<vec4<f32>, 8> {
    let base = (row * BPR + (c >> 3u)) * 21u;
    let cc = c & 7u; let n = cc >> 2u; let j = cc & 3u;
    let dm = unpack2x16float(W[base + 20u]);
    var o: array<vec4<f32>, 8>;
    for (var h = 0u; h < 2u; h++) {
        let sc = bt(base, 8u * n + 2u * j + h);
        let dl = dm.x * f32(sc & 0xFu); let ml = dm.y * f32(sc >> 4u);
        for (var k = 0u; k < 4u; k++) {
            o[4u * h + k] = dl * vec4<f32>((vec4<u32>(W[base + 4u + 8u * n + 4u * h + k]) >> (SH + 2u * j)) & vec4<u32>(3u)) - ml;
        }
    }
    return o;
}
