//! Every generated kernel must parse and validate (naga, the WGSL front end wgpu and Firefox use).
use lfm3_gpu::wgsl::{self, Seg, Tokens};
use lfm3_rs::quant::*;

fn check(label: &str, src: &str) {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32 | naga::valid::Capabilities::SHADER_FLOAT16)
        .validate(&m).unwrap_or_else(|e| panic!("{label}: {e:?}"));
}

const FMTS: [u32; 9] = [Q1_0, Q2_0, TQ2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0];

#[test]
fn kernels_validate() {
    for &ty in &FMTS {
        let s = |rows, cols| Seg { ty, rows, cols, soff: 0 };
        let qkvg = [s(2048, 2048), s(512, 2048), s(512, 2048), s(16, 2048)];
        let n = type_name(ty);
        for bn in [32, 64] {
            check(&format!("nat{bn} {n}"), &wgsl::gemm_nat(&qkvg, &[0, 1, 2, 3], &[2048, 512, 512, 16], false, bn, 1, 1, 0).unwrap().0);
            check(&format!("nat{bn}-glu {n}"), &wgsl::gemm_nat(&[s(7680, 2048), s(7680, 2048)], &[0, 0], &[0, 0], true, bn, 1, 1, 0).unwrap().0);
            check(&format!("nat{bn}-split {n}"), &wgsl::gemm_nat(&[s(2048, 7680)], &[0], &[2048], false, bn, 4, 2, 128 * 2048).unwrap().0);
            check(&format!("nat{bn}w {n}"), &wgsl::gemm_nat_w(&qkvg, &[0, 1, 2, 3], &[2048, 512, 512, 16], false, bn, 1, 1, 0, true).unwrap().0);
            check(&format!("nat{bn}w-glu {n}"), &wgsl::gemm_nat_w(&[s(7680, 2048), s(7680, 2048)], &[0, 0], &[0, 0], true, bn, 1, 1, 0, true).unwrap().0);
            for (nm, segs_, offs_, ys_, glu_) in [("h", &qkvg[..], &[0usize, 1, 2, 3][..], &[2048usize, 512, 512, 16][..], false), ("h-glu", &[s(7680, 2048), s(7680, 2048)][..], &[0usize, 0][..], &[0usize, 0][..], true)] {
                check(&format!("nat{bn}{nm} {n}"), &wgsl::gemm_nat_x(segs_, offs_, ys_, glu_, bn, 1, 1, 0, false, true).unwrap().0);
            }
            check(&format!("nat{bn}h-split {n}"), &wgsl::gemm_nat_x(&[s(2048, 7680)], &[0], &[2048], false, bn, 4, 2, 128 * 2048, false, true).unwrap().0);
            check(&format!("nat{bn}w-split {n}"), &wgsl::gemm_nat_w(&[s(2048, 7680)], &[0], &[2048], false, bn, 4, 2, 128 * 2048, true).unwrap().0);
        }
        for (bn, kc) in [(32, 1), (64, 1), (32, 2), (64, 2)] {
            check(&format!("tile{bn}x{kc} {n}"), &wgsl::gemm_tile(&qkvg, &[0, 1, 2, 3], &[2048, 512, 512, 16], false, bn, kc).unwrap().0);
            check(&format!("tile{bn}x{kc}-glu {n}"), &wgsl::gemm_tile(&[s(7680, 2048), s(7680, 2048)], &[0, 0], &[0, 0], true, bn, kc).unwrap().0);
            check(&format!("tile{bn}x{kc}-down {n}"), &wgsl::gemm_tile(&[s(2048, 7680)], &[0], &[2048], false, bn, kc).unwrap().0);
            check(&format!("tile{bn}x{kc}-split {n}"), &wgsl::gemm_tile_split(&[s(2048, 7680)], &[0], &[2048], false, bn, kc, 4, 2, 128 * 2048, false).unwrap().0);
            check(&format!("tile{bn}x{kc}w {n}"), &wgsl::gemm_tile_split(&qkvg, &[0, 1, 2, 3], &[2048, 512, 512, 16], false, bn, kc, 1, 1, 0, true).unwrap().0);
            check(&format!("tile{bn}x{kc}w-glu {n}"), &wgsl::gemm_tile_split(&[s(7680, 2048), s(7680, 2048)], &[0, 0], &[0, 0], true, bn, kc, 1, 1, 0, true).unwrap().0);
        }
        check(&format!("rows {n}"), &wgsl::gemm_rows(&qkvg, &[0, 1, 2, 3], &[2048, 512, 512, 16], false, 16).unwrap().0);
        check(&format!("rows-glu {n}"), &wgsl::gemm_rows(&[s(7680, 2048), s(7680, 2048)], &[0, 0], &[0, 0], true, 8).unwrap().0);
        check(&format!("rows-split {n}"), &wgsl::gemm_rows_split(&[s(2048, 7680)], &[0], &[2048], false, 4, 8, 128 * 2048, 4).unwrap().0);
        check(&format!("embednorm2 {n}"), &wgsl::embednorm(&[s(65536, 2048), s(62464, 2048)], 1e-5).unwrap());
        check(&format!("head2 {n}"), &wgsl::gemv(&[s(65536, 2048), s(62464, 2048)], &[0, 65536], Tokens::Last).unwrap());
        check(&format!("gemv {n}"), &wgsl::gemv(&qkvg, &[0, 1, 2, 3], Tokens::Batch(32)).unwrap());
        check(&format!("glu {n}"), &wgsl::glu(&s(7680, 2048), &s(7680, 2048), 1).unwrap());
    }
    check("conv", &wgsl::conv(2048, 7));
    check("silu_mul", &wgsl::silu_mul(7680, 128 * 7680));
    check("postnorm4", &wgsl::postnorm_parts(2048, 1e-5, true, 4, 128 * 2048));
    for (tg, ns, mb) in [(8usize, 16usize, 32usize), (1, 32, 1)] {
        let c = format!("const NH: u32 = 16u;\nconst NKV: u32 = 4u;\nconst HD: u32 = 128u;\nconst KVD: u32 = 512u;\nconst SWA: u32 = 256u;\nconst TG: u32 = {tg}u;\nconst NS: u32 = {ns}u;\nconst MB: u32 = {mb}u;\nconst NTG: u32 = {}u;\nconst SCALE: f32 = 0.088;\n", mb.div_ceil(tg));
        check("attn_tile", &format!("{c}{}", wgsl::ATTN_TILE));
        check("attn_merge", &format!("{c}{}", wgsl::ATTN_MERGE));
    }
}
