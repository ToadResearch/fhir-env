// Per weight matrix. The host renames W, BPR, SOFF and every function here and in the format file with a
// per-matrix suffix, so one kernel can read several matrices of different formats.
// W = the matrix's words: GGUF block bytes (4-byte padded per block where needed); for the
// structure-of-arrays formats (Q2_0, Q1_0) the codes come first and the f16 scale pairs start at word SOFF.
fn bt(base: u32, k: u32) -> u32 { return (W[base + (k >> 2u)] >> ((k & 3u) * 8u)) & 0xFFu; }
fn soa_scale(bi: u32) -> f32 { let v = unpack2x16float(W[SOFF + (bi >> 1u)]); return select(v.x, v.y, (bi & 1u) == 1u); }
