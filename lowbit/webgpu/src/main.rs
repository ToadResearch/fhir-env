//! Native harness for lfm3-gpu: per-format GEMV parity and bandwidth, prefill/decode benchmarks, logit parity
//! against the CPU runtime (lfm3-rs, itself checked against llama.cpp), and a prefix-reuse check.
use anyhow::Result;
use clap::{Parser, Subcommand};
use lfm3_gpu::{op, read_header, wgsl, FileFetch, Gpu, GpuModel, Params, B, GW};
use lfm3_rs::gguf::Gguf;
use lfm3_rs::model::{self as cpu, Mixer, Model, W};
use lfm3_rs::quant::*;
use pollster::block_on;
use std::time::Instant;

fn wait(g: &Gpu) { let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }); }

fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:"))
        .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))).map(|kb| kb / 1024.0).unwrap_or(0.0)
}

fn load(g: &Gpu, path: &str, max_ctx: usize) -> Result<(GpuModel, f64)> {
    let t0 = Instant::now();
    let len = std::fs::metadata(path)?.len();
    let mut f = FileFetch(std::fs::File::open(path)?);
    let hdr = block_on(read_header(&mut f, len))?;
    let m = block_on(GpuModel::load(g, &hdr, &mut f, max_ctx, &mut |_, _| {}))?;
    let tuned = block_on(m.tune(g))?;
    eprintln!("prefill kernel: {} (self-check max diff / pass ms: {tuned:?})", m.prefill_kernel());
    Ok((m, t0.elapsed().as_secs_f64()))
}

fn name(p: &str) -> String { std::path::Path::new(p).file_name().unwrap().to_string_lossy().into_owned() }

#[derive(Parser)]
struct Cli { #[command(subcommand)] cmd: Cmd }
#[derive(Subcommand)]
enum Cmd {
    /// GEMV parity (vs f64 dot of the llama.cpp-exact CPU dequantization) and VRAM bandwidth per format
    Gemv { model: String, #[arg(long, default_value_t = 50)] iters: usize },
    /// batched prefill and greedy decode tok/s
    Bench { model: String, #[arg(long, default_value_t = 512)] prompt: usize, #[arg(long, default_value_t = 128)] gen: usize,
            #[arg(long, default_value_t = 2)] reps: usize, #[arg(long)] json: Option<String>,
            /// tokens per decode submit
            #[arg(long, default_value_t = 8)] batch: usize, #[arg(long, default_value_t = 4096)] ctx: usize },
    /// logits vs the CPU runtime: every position (one-token passes), the last position after one batched
    /// prefill, and the greedy continuation
    Parity { model: String, tokens: String, #[arg(long, default_value_t = 32)] gen: usize, #[arg(short, long, default_value_t = 16)] threads: usize },
    /// two-call conversation check: the second call must reuse the first call's KV prefix and give the same
    /// tokens as a cold run
    Reuse { model: String, tokens: String, #[arg(long, default_value_t = 24)] gen: usize },
    /// Greedy agreement between two prefill kernels (load both with LFM3_GEMM=a,b) over chat prompts: one JSON
    /// object per line {messages, tools}. Rendered with the GGUF's template (thinking on) and tokenizer; prints a
    /// JSON line per prompt (match prefix, first divergence, whether it falls inside a tool call).
    Agree { model: String, prompts: String, #[arg(long, default_value = "nat64")] base: String,
            #[arg(long, default_value = "nat64h")] test: String, #[arg(long, default_value_t = 128)] max: usize,
            #[arg(long, default_value_t = 12288)] ctx: usize },
    /// generate from prompt ids (one per line or whitespace separated) with the browser test's sampling, print ids
    GenIds { model: String, ids: String, #[arg(long, default_value_t = 256)] max: usize, #[arg(long, default_value_t = 1.1)] rep: f32,
             #[arg(long)] stop: Vec<u32> },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let g = block_on(Gpu::new())?;
    eprintln!("adapter: {} ({:?}, {:?}) driver {}", g.info.name, g.info.backend, g.info.device_type, g.info.driver_info);
    match cli.cmd {
        Cmd::Gemv { model, iters } => {
            let gg = Gguf::open(&model)?; let m = Model::load(&gg)?;
            let mut seen = std::collections::BTreeMap::new();
            let mut all: Vec<&W> = vec![&m.tok_embd];
            for l in &m.layers { all.extend([&l.ffn_gate, &l.ffn_up, &l.ffn_down]);
                match &l.mixer { Mixer::Conv { in_proj, out_proj, .. } => all.extend([in_proj, out_proj]),
                                 Mixer::Attn { q, k, v, o, .. } => all.extend([q, k, v, o]) } }
            for w in all { seen.entry((w.ty, w.rows, w.cols)).or_insert(w); }
            let step = g.buf_usage(bytemuck::cast_slice(&[0u32, 1, 0, 0]), "step", wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            for (&(ty, rows, cols), w) in &seen {
                let (words, soff) = lfm3_gpu::repack(w.ty, w.data, w.rows, w.cols)?;
                let gw = GW { seg: wgsl::Seg { ty: w.ty, rows: w.rows, cols: w.cols, soff }, buf: g.buf(bytemuck::cast_slice(&words), "w"), bytes: words.len() * 4 };
                let x: Vec<f32> = (0..cols).map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0).collect();
                let xb = g.f32buf(&x, "x"); let yb = g.zeros(rows, "y");
                let o = op(&g, &wgsl::gemv(&[gw.seg], &[0], wgsl::Tokens::Batch(1))?, "gemv", &[B::All(&xb), B::All(&yb), B::All(&gw.buf)], Some(&step), rows / wgsl::rpw(cols));
                let run = |n: usize| { let mut e = g.device.create_command_encoder(&Default::default());
                    { let mut p = e.begin_compute_pass(&Default::default()); for _ in 0..n { p.set_pipeline(&o.pipe); p.set_bind_group(0, &o.bg, &[]); p.dispatch_workgroups(o.wg.0, o.wg.1, 1); } }
                    g.queue.submit([e.finish()]); wait(&g); };
                run(1);
                let y: Vec<f32> = bytemuck::cast_slice(&block_on(g.read(&yb, (rows * 4) as u64))).to_vec();
                let mut wf = vec![0f32; cols]; let mut maxrel = 0f64;
                for r in (0..rows).step_by((rows / 64).max(1)) {
                    w.dequant_row(r, &mut wf);
                    let refv: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let scale: f64 = wf.iter().zip(&x).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum::<f64>().max(1e-9);
                    maxrel = maxrel.max((y[r] as f64 - refv).abs() / scale);
                }
                let t0 = Instant::now(); run(iters); let dt = t0.elapsed().as_secs_f64() / iters as f64;
                println!("{{\"type\":\"{}\",\"rows\":{rows},\"cols\":{cols},\"max_err_rel_to_abs_sum\":{maxrel:.2e},\"us\":{:.1},\"vram_gb_s\":{:.1}}}",
                    type_name(ty), dt * 1e6, gw.bytes as f64 / dt / 1e9);
            }
        }
        Cmd::Bench { model, prompt, gen, reps, json, batch, ctx } => {
            let (gm, load_s) = load(&g, &model, ctx.max(prompt + gen + 8))?;
            let toks: Vec<u32> = (0..prompt as u32).map(|i| 1000 + (i * 37) % 30000).collect();
            let p = Params::default();
            let (mut best_pp, mut best_tg, mut tgs) = (0f64, 0f64, vec![]);
            for _ in 0..reps {
                gm.reset(&g);
                let r = block_on(gm.generate(&g, &toks, &p, gen, batch, &mut |_| true))?;
                let pp = toks.len() as f64 / (r.prefill_ms / 1e3);
                let tg = (r.tokens.len() - 1) as f64 / (r.decode_ms / 1e3);
                best_pp = best_pp.max(pp); best_tg = best_tg.max(tg); tgs.push((tg * 10.0).round() / 10.0);
            }
            let line = format!("{{\"model\":\"{}\",\"adapter\":\"{}\",\"batch\":{batch},\"prompt\":{},\"gen\":{},\"pp_tok_s\":{:.1},\"tg_tok_s\":{:.1},\"tg_all\":{:?},\"vram_weights_gb\":{:.3},\"vram_total_gb\":{:.3},\"vram_total_bytes\":{},\"max_buffer_bytes\":{},\"ctx\":{},\"prefill_kernel\":\"{}\",\"host_peak_rss_mb\":{:.0},\"load_s\":{:.1}}}",
                name(&model), g.info.name, prompt, gen, best_pp, best_tg, tgs, gm.vram_weights as f64 / 1e9, gm.vram_total as f64 / 1e9, gm.vram_total, g.max_buf.get(), gm.max_ctx, gm.prefill_kernel(), peak_rss_mb(), load_s);
            println!("{line}");
            for pf in [false, true] {
                if let Ok(p) = block_on(gm.profile(&g, pf)) {
                    let tot: f64 = p.iter().filter(|a| !a.0.starts_with('<')).map(|a| a.1).sum();
                    println!("{{\"profile\":\"{}\",\"us_per_pass\":{:.0},\"ops\":{},\"by_kernel\":[{}]}}", if pf { "prefill32" } else { "decode" }, tot, gm.n_ops(),
                        p.iter().map(|(l, us, k)| format!("[\"{l}\",{us:.0},{k}]")).collect::<Vec<_>>().join(","));
                }
            }
            if let Some(j) = json { use std::io::Write; let mut f = std::fs::OpenOptions::new().create(true).append(true).open(j)?; writeln!(f, "{line}")?; }
        }
        Cmd::Parity { model, tokens, gen, threads } => {
            let toks: Vec<u32> = std::fs::read_to_string(&tokens)?.split_whitespace().map(|s| s.parse().unwrap()).collect();
            let (gm, _) = load(&g, &model, toks.len() + gen + 8)?;
            let gg = Gguf::open(&model)?; let mut m = Model::load(&gg)?;
            let pool = lfm3_rs::pool::Pool::new(threads); m.place(&pool, &gg);
            let mut st = cpu::State::new(&m, toks.len() + gen + 8);
            let lsm = |v: &[f32]| -> Vec<f64> { let mx = v.iter().cloned().fold(f32::MIN, f32::max) as f64;
                let z = v.iter().map(|x| (*x as f64 - mx).exp()).sum::<f64>().ln(); v.iter().map(|x| *x as f64 - mx - z).collect() };
            let kl = |a: &[f32], b: &[f32]| -> f64 { let (a, b) = (lsm(a), lsm(b)); a.iter().zip(&b).map(|(x, y)| x.exp() * (x - y)).sum() };
            let greedy = Params::default();
            // 1) every position, one-token passes
            gm.reset(&g);
            let (mut kl_sum, mut kl_max, mut agree) = (0f64, 0f64, 0usize);
            for (pos, &t) in toks.iter().enumerate() {
                block_on(gm.prefill_raw(&g, &[t], pos, &greedy, false));
                let gl = block_on(gm.logits(&g));
                m.step(&pool, &mut st, t, true);
                let k = kl(&st.logits, &gl); kl_sum += k; kl_max = kl_max.max(k);
                if cpu::argmax(&st.logits) == cpu::argmax(&gl) { agree += 1; }
            }
            let cpu_last = st.logits.clone();
            // greedy continuation, each side on its own (GPU continues from its sampled token)
            let gfirst = block_on(gm.prefill_raw(&g, &toks, 0, &greedy, false));
            let gl_batched = block_on(gm.logits(&g));
            let mut gs = vec![gfirst]; gs.extend(block_on(gm.decode_raw(&g, gen - 1)));
            let mut cs = vec![]; let mut cnext = cpu::argmax(&st.logits) as u32;
            for _ in 0..gen { cs.push(cnext); m.step(&pool, &mut st, cnext, true); cnext = cpu::argmax(&st.logits) as u32; }
            let mt = gs.iter().zip(&cs).take_while(|(a, b)| a == b).count();
            println!("{{\"model\":\"{}\",\"positions\":{},\"kl_mean_cpu_vs_gpu\":{:.2e},\"kl_max\":{:.2e},\"top1_agree\":{:.4},\"kl_last_batched_prefill\":{:.2e},\"greedy_match\":\"{}/{}\"}}",
                name(&model), toks.len(), kl_sum / toks.len() as f64, kl_max, agree as f64 / toks.len() as f64, kl(&cpu_last, &gl_batched), mt, gen);
        }
        Cmd::GenIds { model, ids, max, rep, stop } => {
            let toks: Vec<u32> = std::fs::read_to_string(&ids)?.split_whitespace().map(|s| s.parse().unwrap()).collect();
            let (gm, _) = load(&g, &model, (toks.len() + max + 8).max(8192))?;
            let p = Params { repetition_penalty: rep, stop, ..Params::default() };
            let r = block_on(gm.generate(&g, &toks, &p, max, 8, &mut |_| true))?;
            println!("{}", r.tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        }
        Cmd::Agree { model, prompts, base, test, max, ctx } => {
            let (gm, _) = load(&g, &model, ctx)?;
            let len = std::fs::metadata(&model)?.len();
            let hdr = block_on(read_header(&mut FileFetch(std::fs::File::open(&model)?), len))?;
            let tok = lfm3_rs::text::Tokenizer::from_gguf(&hdr)?;
            let tmpl = lfm3_rs::text::ChatTemplate::from_gguf(&hdr)?;
            let tc = tok.id("<|tool_call_start|>");
            let p = Params::default(); // greedy
            let (mut n_eq, mut n) = (0, 0);
            for (i, line) in std::fs::read_to_string(&prompts)?.lines().enumerate() {
                let v: serde_json::Value = serde_json::from_str(line)?;
                let text = tmpl.render(&v["messages"], v.get("tools").filter(|t| !t.is_null()), true, true)?;
                let ids = tok.encode(&text);
                if ids.len() + max + 8 > ctx { continue; }
                let mut outs = vec![];
                for k in [&base, &test] {
                    if !gm.set_prefill_kernel(k) { anyhow::bail!("kernel {k} not loaded (set LFM3_GEMM={base},{test})"); }
                    gm.reset(&g);
                    outs.push(block_on(gm.generate(&g, &ids, &p, max, 8, &mut |_| true))?.tokens);
                }
                let (a, b) = (&outs[0], &outs[1]);
                let div = a.iter().zip(b).position(|(x, y)| x != y).or(if a.len() != b.len() { Some(a.len().min(b.len())) } else { None });
                // the first token at which the base output's text contains a tool-call opener (token or text form)
                let tool_at = tc.and_then(|t| a.iter().position(|&x| x == t)).or_else(|| {
                    let full = tok.decode(a, false);
                    let at = full.find("<tool_call>")?;
                    (1..=a.len()).find(|&k| tok.decode(&a[..k], false).len() > at).map(|k| k - 1)
                });
                n += 1; if div.is_none() { n_eq += 1; }
                println!("{}", serde_json::json!({"i": i, "prompt_tokens": ids.len(), "gen": a.len(), "identical": div.is_none(),
                    "first_divergence": div, "tool_call_starts_at": tool_at,
                    "diverges_after_tool_call_start": matches!((div, tool_at), (Some(d), Some(t)) if d >= t),
                    "base_around": div.map(|d| tok.decode(&a[d.saturating_sub(40)..(d + 20).min(a.len())], false)),
                    "test_around": div.map(|d| tok.decode(&b[d.saturating_sub(40)..(d + 20).min(b.len())], false)),
                    "base_text": tok.decode(a, false).chars().take(300).collect::<String>(),
                    "test_text": tok.decode(b, false).chars().take(300).collect::<String>()}));
            }
            eprintln!("identical {n_eq} / {n}");
        }
        Cmd::Reuse { model, tokens, gen } => {
            let toks: Vec<u32> = std::fs::read_to_string(&tokens)?.split_whitespace().map(|s| s.parse().unwrap()).collect();
            let (gm, _) = load(&g, &model, 4096)?;
            let p = Params { stop: vec![], ..Params::default() };
            // turn 1: the prompt; turn 2: prompt + turn-1 output + a follow-up (a cut of the prompt) — like an agent turn
            let r1 = block_on(gm.generate(&g, &toks, &p, gen, 8, &mut |_| true))?;
            let mut t2: Vec<u32> = toks.clone(); t2.extend(&r1.tokens); t2.extend(&toks[toks.len() / 2..]);
            let r2 = block_on(gm.generate(&g, &t2, &p, gen, 8, &mut |_| true))?;
            // turn 3: rewind inside turn 2's prompt (a different last message), served from a checkpoint
            let mut t3: Vec<u32> = t2[..toks.len() + 3].to_vec(); t3.extend(&toks[..10]);
            let r3 = block_on(gm.generate(&g, &t3, &p, gen, 8, &mut |_| true))?;
            // cold references
            gm.reset(&g); let c2 = block_on(gm.generate(&g, &t2, &p, gen, 8, &mut |_| true))?;
            gm.reset(&g); let c3 = block_on(gm.generate(&g, &t3, &p, gen, 8, &mut |_| true))?;
            println!("{{\"model\":\"{}\",\"turn2_prompt\":{},\"turn2_cached\":{},\"turn2_same_as_cold\":{},\"turn3_prompt\":{},\"turn3_cached\":{},\"turn3_same_as_cold\":{},\"turn2_prefill_ms\":{:.0},\"cold2_prefill_ms\":{:.0}}}",
                name(&model), t2.len(), r2.cached_tokens, r2.tokens == c2.tokens, t3.len(), r3.cached_tokens, r3.tokens == c3.tokens, r2.prefill_ms, c2.prefill_ms);
        }
    }
    Ok(())
}
