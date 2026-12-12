// Q6_K: 256 weights per block, repacked 210 -> 212 bytes (53 words): ql[128], qh[64], scales[16] (i8), d.
// w = d * sc * ((ql nibble | qh 2 bits << 4) - 32). 6.6 bpw.
fn sc6(base: u32, g: u32) -> f32 { return f32(bitcast<i32>(bt(base, 192u + g) << 24u) >> 24u); }
fn chunk_dot(row: u32, c: u32) -> f32 {
    let base = (row * BPR + (c >> 3u)) * 53u;
    let cc = c & 7u; let n = cc >> 2u; let k = cc & 3u;
    let d = f16lo(W[base + 52u]);
    var r = 0.0;
    for (var h = 0u; h < 2u; h++) {
        var qx = 0.0;
        for (var t = 0u; t < 4u; t++) {
            let kk = 4u * h + t;
            let nib = (vec4<u32>(W[base + 16u * n + 8u * (k & 1u) + kk]) >> (SH + 4u * (k >> 1u))) & vec4<u32>(0xFu);
            let hb = (vec4<u32>(W[base + 32u + 8u * n + kk]) >> (SH + 2u * k)) & vec4<u32>(3u);
            qx += dot(vec4<f32>(nib | (hb << vec4<u32>(4u))) - 32.0, X[xoff + c * 8u + kk]);
        }
        r += d * sc6(base, 8u * n + 2u * k + h) * qx;
    }
    return r;
}
fn wval(row: u32, i: u32) -> f32 {
    let base = (row * BPR + i / 256u) * 53u; let e = i % 256u;
    let n = e / 128u; let r = e % 128u; let k = r / 32u; let l = r % 32u;
    let nib = (bt(base, 64u * n + 32u * (k & 1u) + l) >> (4u * (k >> 1u))) & 0xFu;
    let hb = (bt(base, 128u + 32u * n + l) >> (2u * k)) & 3u;
    return f16lo(W[base + 52u]) * sc6(base, 8u * n + 2u * k + l / 16u) * (f32(nib | (hb << 4u)) - 32.0);
}
fn chunk_deq(row: u32, c: u32) -> array<vec4<f32>, 8> {
    let base = (row * BPR + (c >> 3u)) * 53u;
    let cc = c & 7u; let n = cc >> 2u; let k = cc & 3u;
    let d = f16lo(W[base + 52u]);
    var o: array<vec4<f32>, 8>;
    for (var h = 0u; h < 2u; h++) {
        let s = d * sc6(base, 8u * n + 2u * k + h);
        for (var t = 0u; t < 4u; t++) {
            let kk = 4u * h + t;
            let nib = (vec4<u32>(W[base + 16u * n + 8u * (k & 1u) + kk]) >> (SH + 4u * (k >> 1u))) & vec4<u32>(0xFu);
            let hb = (vec4<u32>(W[base + 32u + 8u * n + kk]) >> (SH + 2u * k)) & vec4<u32>(3u);
            o[kk] = s * (vec4<f32>(nib | (hb << vec4<u32>(4u))) - 32.0);
        }
    }
    return o;
}
