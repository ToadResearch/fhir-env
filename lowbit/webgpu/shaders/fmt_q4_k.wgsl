// Q4_K: 256 weights per block (144 bytes = 36 words): d, dmin, scales[12] (6-bit scale/min x 8), qs[128]. 4.5 bpw.
fn smk(base: u32, j: u32) -> vec2<f32> {
    if (j < 4u) { return vec2<f32>(f32(bt(base, 4u + j) & 63u), f32(bt(base, 8u + j) & 63u)); }
    return vec2<f32>(f32((bt(base, 8u + j) & 0xFu) | ((bt(base, j) >> 6u) << 4u)),
                     f32((bt(base, 8u + j) >> 4u) | ((bt(base, 4u + j) >> 6u) << 4u)));
}
fn chunk_dot(row: u32, c: u32) -> f32 {
    let base = (row * BPR + (c >> 3u)) * 36u;
    let cc = c & 7u; let jj = cc >> 1u; let hi = (cc & 1u) * 4u;
    let dm = unpack2x16float(W[base]); let sm = smk(base, cc);
    var qx = 0.0; var sx = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let q = vec4<f32>((vec4<u32>(W[base + 4u + 8u * jj + k]) >> (SH + hi)) & vec4<u32>(0xFu));
        let xv = X[xoff + c * 8u + k];
        qx += dot(q, xv); sx += sum4(xv);
    }
    return dm.x * sm.x * qx - dm.y * sm.y * sx;
}
fn wval(row: u32, i: u32) -> f32 {
    let base = (row * BPR + i / 256u) * 36u; let e = i % 256u;
    let jj = e / 64u; let hi = (e % 64u) / 32u; let l = e % 32u;
    let q = (bt(base, 16u + 32u * jj + l) >> (4u * hi)) & 0xFu;
    let dm = unpack2x16float(W[base]); let sm = smk(base, 2u * jj + hi);
    return dm.x * sm.x * f32(q) - dm.y * sm.y;
}
fn chunk_deq(row: u32, c: u32) -> array<vec4<f32>, 8> {
    let base = (row * BPR + (c >> 3u)) * 36u;
    let cc = c & 7u; let jj = cc >> 1u; let hi = (cc & 1u) * 4u;
    let dm = unpack2x16float(W[base]); let sm = smk(base, cc);
    let a = dm.x * sm.x; let b = dm.y * sm.y;
    var o: array<vec4<f32>, 8>;
    for (var k = 0u; k < 8u; k++) { o[k] = a * vec4<f32>((vec4<u32>(W[base + 4u + 8u * jj + k]) >> (SH + hi)) & vec4<u32>(0xFu)) - b; }
    return o;
}
