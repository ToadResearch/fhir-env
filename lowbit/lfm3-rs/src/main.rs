use lfm3_rs::{gguf, kernels, model, pool, quant};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "LFM3 GGUF CPU runtime")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// OpenAI-compatible chat server, llama-server flags: -m M --host H --port P [--alias A] [-t N] [--parallel S]
    /// [-c CTX | --kv-unified-per-slot CTX] [--temp T --top-k K --top-p P --min-p P -n N --repeat-penalty R
    /// --repeat-last-n N] [--think on|off]; GPU-only flags (-ngl, -fa, -tb, --jinja, ...) are accepted and ignored
    #[command(disable_help_flag = true)]
    Serve { #[arg(trailing_var_arg = true, allow_hyphen_values = true)] args: Vec<String> },
    /// Print config, tensor types and weight bytes
    Info { model: String },
    /// SIMD kernel vs scalar reference on real weight rows (and per-type GEMV speed)
    Kcheck { model: String, #[arg(long, default_value_t = 8)] rows: usize },
    /// Write one tensor dequantized to f32 (row-major [rows][cols])
    Dequant { model: String, tensor: String, out: String },
    /// Batched prefill vs one token at a time: last-position logits (max |diff|) and greedy continuations
    Batchcheck { model: String, tokens: String, #[arg(long, default_value_t = 16)] gen: usize,
                 #[arg(short, long, default_value_t = 16)] threads: usize },
    /// Logits for every position of a token-id file (one decode step per token), then greedy-generate
    Logits { model: String, tokens: String, out: String, #[arg(long, default_value_t = 0)] gen: usize,
             #[arg(short, long, default_value_t = 16)] threads: usize },
    /// Decode benchmark: n_prompt tokens fed one by one, then n_gen greedy tokens
    Bench { model: String, #[arg(long, default_value_t = 64)] prompt: usize, #[arg(long, default_value_t = 128)] gen: usize,
            #[arg(short, long, default_value_t = 16)] threads: usize, #[arg(long, default_value_t = 3)] reps: usize,
            #[arg(long)] tokens: Option<String>, #[arg(long)] json: Option<String>,
            /// also decode N sequences at once through the batched `forward` (as `serve` does with N busy slots),
            /// after a step-by-step and a forward(1) baseline at the same depth; prints ms per pass (and the
            /// LFM3_PROFILE phase split)
            #[arg(long, default_value_t = 0)] seqs: usize },
    /// Text parity: GGUF-built tokenizer vs tokenizer.json, chat template vs reference renders, tool-call round trips
    Textcheck { model: String, tokenizer_json: String, cases: String, #[arg(long)] dump_ids: Option<String> },
    /// Chat: generate a reply to a prompt (tokenizer from the GGUF unless --tokenizer gives a tokenizer.json)
    Run { model: String, #[arg(long)] tokenizer: Option<String>, #[arg(short, long)] prompt: String,
          #[arg(short, long, default_value_t = 256)] n: usize, #[arg(short, long, default_value_t = 16)] threads: usize,
          #[arg(long, default_value_t = 0.0)] temp: f32, #[arg(long, default_value_t = 1.0)] rep_penalty: f32 },
}

/// peak resident memory of this process (MB)
fn peak_rss_mb() -> f64 {
    #[cfg(unix)]
    unsafe { let mut u: libc::rusage = std::mem::zeroed(); libc::getrusage(libc::RUSAGE_SELF, &mut u);
        return u.ru_maxrss as f64 / if cfg!(target_os = "macos") { 1048576.0 } else { 1024.0 }; }
    #[allow(unreachable_code)] 0.0
}
/// current resident memory (MB, Linux)
fn rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/statm").ok().and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))
        .map(|p| p * 4096.0 / 1048576.0).unwrap_or(0.0)
}

/// NUMA placement of the weights (default on; LFM3_PLACE=0 to compute straight from the mmap)
fn place_on() -> bool { std::env::var("LFM3_PLACE").map(|v| v != "0").unwrap_or(true) }

fn read_tokens(p: &str) -> Result<Vec<u32>> {
    Ok(std::fs::read_to_string(p)?.split_whitespace().map(|s| s.parse().unwrap()).collect())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Info { model } => {
            let g = gguf::Gguf::open(&model)?;
            let m = model::Model::load(&g)?;
            let c = &m.cfg;
            println!("layers {} embd {} ff {} heads {} hd {} vocab {} eps {} l_cache {} swa {} rot {} simd {}",
                c.n_layer, c.n_embd, c.n_ff, c.n_head, c.head_dim, c.n_vocab, c.eps, c.l_cache, c.n_swa, c.n_rot, kernels::simd_level());
            let mut by: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
            for t in &g.tensors { let e = by.entry(quant::type_name(t.ty)).or_default(); e.0 += 1;
                e.1 += quant::row_bytes(t.ty, t.dims[0] as usize) * t.dims[1..].iter().product::<u64>() as usize; }
            for (k, (n, b)) in by { println!("{k:6} {n:4} tensors {:9.1} MB", b as f64 / 1e6); }
            println!("weights touched per token: {:.1} MB", m.weight_bytes() as f64 / 1e6);
        }
        Cmd::Kcheck { model, rows } => {
            let g = gguf::Gguf::open(&model)?;
            println!("simd {}", kernels::simd_level());
            let mut worst: std::collections::BTreeMap<&str, f64> = Default::default();
            let mut seed = 0x1234_5678_9abc_def0u64;
            let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 11) as f64 / (1u64 << 53) as f64 };
            for t in &g.tensors {
                if t.dims.len() < 2 || !quant::supported(t.ty) || t.dims[0] % 256 != 0 { continue; }
                let cols = t.dims[0] as usize; let nrows = t.dims[1] as usize;
                let rb = quant::row_bytes(t.ty, cols); let data = g.bytes(t);
                let mut x = vec![0f32; cols];
                for v in x.iter_mut() { let u = rnd(); *v = ((u - 0.5) * 2.0) as f32 * if rnd() < 0.01 { 20.0 } else { 1.0 }; }
                let mut p = kernels::Prepared::new(cols); p.prepare(&x, &[t.ty]);
                for k in 0..rows {
                    let r = (k * 7919) % nrows; let row = &data[r * rb..(r + 1) * rb];
                    let fast = kernels::dot(t.ty, row, &p) as f64;
                    let refv = kernels::scalar_dot(t.ty, row, &p) as f64;
                    // also vs the exact float dot of dequantized weights and unquantized x (int8 activation error only)
                    let e = (fast - refv).abs() / refv.abs().max(1e-3);
                    let w = worst.entry(quant::type_name(t.ty)).or_insert(0.0); if e > *w { *w = e; }
                }
            }
            for (k, v) in &worst { println!("{k:6} max rel err simd vs scalar {v:.2e}"); }
            // single-thread GEMV speed per type over the largest tensor of each type
            let mut seen = std::collections::HashSet::new();
            for t in &g.tensors {
                if t.dims.len() < 2 || !quant::supported(t.ty) || t.dims[0] % 256 != 0 || !seen.insert(t.ty) { continue; }
                let big = g.tensors.iter().filter(|u| u.ty == t.ty && u.dims.len() == 2 && u.dims[0] % 256 == 0)
                    .max_by_key(|u| u.dims[0] * u.dims[1]).unwrap();
                let cols = big.dims[0] as usize; let nrows = (big.dims[1] as usize).min(8192);
                let rb = quant::row_bytes(big.ty, cols); let data = g.bytes(big);
                let x = vec![0.5f32; cols]; let mut p = kernels::Prepared::new(cols); p.prepare(&x, &[big.ty]);
                let mut s = 0f32;
                for r in 0..nrows { s += kernels::dot(big.ty, &data[r * rb..(r + 1) * rb], &p); }
                let t0 = Instant::now();
                for _ in 0..3 { for r in 0..nrows { s += kernels::dot(big.ty, &data[r * rb..(r + 1) * rb], &p); } }
                let dt = t0.elapsed().as_secs_f64() / 3.0;
                println!("{:6} {} [{}x{}] 1 thread: {:.2} GB/s, {:.2} Gweights/s ({s:.1})", quant::type_name(big.ty), big.name,
                    cols, nrows, (rb * nrows) as f64 / dt / 1e9, (cols * nrows) as f64 / dt / 1e9);
            }
        }
        Cmd::Dequant { model, tensor, out } => {
            let g = gguf::Gguf::open(&model)?;
            let t = g.tensor(&tensor).context("no such tensor")?;
            let cols = t.dims[0] as usize; let n: usize = t.dims.iter().product::<u64>() as usize;
            let mut y = vec![0f32; n];
            quant::dequant_row(t.ty, g.bytes(t), &mut y);
            let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
            for v in &y { f.write_all(&v.to_le_bytes())?; }
            println!("{} {} {} values ({} per row)", tensor, quant::type_name(t.ty), n, cols);
        }
        Cmd::Batchcheck { model, tokens, gen, threads } => {
            let g = gguf::Gguf::open(&model)?;
            let mut m = model::Model::load(&g)?;
            let toks = read_tokens(&tokens)?;
            let pool = pool::Pool::new(threads);
            if place_on() { m.place(&pool, &g); }
            let run = |batched: bool| -> (Vec<f32>, Vec<u32>, f64) {
                let mut st = model::State::new(&m, toks.len() + gen + 8);
                let t0 = Instant::now();
                if batched { m.prefill(&pool, &mut st, &toks, true); }
                else { for (i, &t) in toks.iter().enumerate() { m.step(&pool, &mut st, t, i + 1 == toks.len()); } }
                let dt = t0.elapsed().as_secs_f64();
                let last = st.logits.clone();
                let mut out = vec![]; let mut cur = model::argmax(&st.logits) as u32;
                for _ in 0..gen { out.push(cur); m.step(&pool, &mut st, cur, true); cur = model::argmax(&st.logits) as u32; }
                (last, out, dt)
            };
            let (a, ga, ta) = run(false); let (b, gb, tb) = run(true);
            let md = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let same = ga.iter().zip(&gb).filter(|(x, y)| x == y).count();
            println!("{{\"model\":\"{}\",\"tokens\":{},\"max_abs_diff\":{md:e},\"greedy_match\":\"{same}/{gen}\",\"seq_tok_s\":{:.1},\"batch_tok_s\":{:.1}}}",
                std::path::Path::new(&model).file_name().unwrap().to_string_lossy(), toks.len(), toks.len() as f64 / ta, toks.len() as f64 / tb);
        }
        Cmd::Logits { model, tokens, out, gen, threads } => {
            let g = gguf::Gguf::open(&model)?;
            let mut m = model::Model::load(&g)?;
            let toks = read_tokens(&tokens)?;
            let pool = pool::Pool::new(threads);
            if place_on() { m.place(&pool, &g); }
            let mut st = model::State::new(&m, toks.len() + gen + 8);
            let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
            for &t in &toks { m.step(&pool, &mut st, t, true); for v in &st.logits { f.write_all(&v.to_le_bytes())?; } }
            let mut cur = model::argmax(&st.logits) as u32;
            print!("gen:");
            for _ in 0..gen { print!(" {cur}"); m.step(&pool, &mut st, cur, true); cur = model::argmax(&st.logits) as u32; }
            println!();
        }
        Cmd::Bench { model, prompt, gen, threads, reps, tokens, json, seqs } => {
            let g = gguf::Gguf::open(&model)?;
            let mut m = model::Model::load(&g)?;
            let toks: Vec<u32> = match tokens { Some(p) => read_tokens(&p)?.into_iter().take(prompt).collect(),
                None => (0..prompt as u32).map(|i| 1000 + (i * 37) % 30000).collect() };
            let pool = pool::Pool::new(threads);
            let t_place = Instant::now();
            if place_on() { m.place(&pool, &g); }
            let place_s = t_place.elapsed().as_secs_f64();
            let mut st = model::State::new(&m, toks.len() + gen + 8);
            // warm-up (page in the mmap)
            for &t in toks.iter().take(4) { m.step(&pool, &mut st, t, true); }
            let mut best_pp = 0f64; let mut best_tg = 0f64; let mut tgs = vec![];
            for _ in 0..reps {
                st.reset();
                let t0 = Instant::now();
                m.prefill(&pool, &mut st, &toks, true);
                let pp = toks.len() as f64 / t0.elapsed().as_secs_f64();
                let mut cur = model::argmax(&st.logits) as u32;
                let t1 = Instant::now();
                for _ in 0..gen { m.step(&pool, &mut st, cur, true); cur = model::argmax(&st.logits) as u32; }
                let tg = gen as f64 / t1.elapsed().as_secs_f64();
                best_pp = best_pp.max(pp); best_tg = best_tg.max(tg); tgs.push(tg);
            }
            let wb = m.weight_bytes() as f64;
            let line = format!("{{\"model\":\"{}\",\"batched\":{},\"threads\":{},\"prompt\":{},\"gen\":{},\"pp_tok_s\":{:.2},\"tg_tok_s\":{:.2},\"tg_all\":{:?},\"weight_gb\":{:.3},\"eff_gb_s\":{:.1},\"simd\":\"{}\",\"placed\":{},\"place_s\":{:.2},\"peak_rss_mb\":{:.0},\"rss_mb\":{:.0}}}",
                std::path::Path::new(&model).file_name().unwrap().to_string_lossy(), model::batch_on(), threads, toks.len(), gen, best_pp, best_tg,
                tgs.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(), wb / 1e9, wb * best_tg / 1e9, kernels::simd_level(), place_on(), place_s, peak_rss_mb(), rss_mb());
            println!("{line}");
            if model::prof::on() { println!("{}", model::prof::report()); }
            if let Some(j) = json { let mut f = std::fs::OpenOptions::new().create(true).append(true).open(j)?; writeln!(f, "{line}")?; }
            if seqs > 0 {
                // seqs sequences prefilled to the same depth, then decoded together; ms per pass vs per step
                let mut sts: Vec<model::State> = (0..seqs).map(|_| model::State::new(&m, toks.len() + 8 * gen + 8)).collect();
                for s in sts.iter_mut() { m.prefill(&pool, s, &toks, true); }
                let mut b = m.scratch();
                let mut cur: Vec<u32> = sts.iter().map(|s| model::argmax(&s.logits) as u32).collect();
                let mut run = |label: &str, n: usize, sts: &mut [model::State], cur: &mut [u32], use_step: bool| {
                    model::prof::reset();
                    let t = Instant::now();
                    for _ in 0..gen {
                        if use_step { m.step(&pool, &mut sts[0], cur[0], true); cur[0] = model::argmax(&sts[0].logits) as u32; continue; }
                        let items: Vec<(usize, u32)> = (0..n).map(|i| (i, cur[i])).collect();
                        let want: Vec<usize> = (0..n).collect();
                        let mut refs: Vec<&mut model::State> = sts[..n].iter_mut().collect();
                        m.forward(&pool, &mut b, &mut refs, &items, &want);
                        for i in 0..n { cur[i] = model::argmax(&sts[i].logits) as u32; }
                    }
                    let ms = t.elapsed().as_secs_f64() * 1e3 / gen as f64;
                    println!("{{\"mode\":\"{label}\",\"seqs\":{n},\"depth\":{},\"ms_per_pass\":{ms:.1},\"agg_tok_s\":{:.1}}}", toks.len(), n as f64 * 1e3 / ms);
                    if model::prof::on() { println!("  {}", model::prof::report()); }
                };
                run("step", 1, &mut sts, &mut cur, true);
                let mut n = 1;
                while n <= seqs { run("forward", n, &mut sts, &mut cur, false); n *= 2; }
            }
        }
        Cmd::Serve { args } => {
            let mut o = lfm3_rs::server::Opts { model: String::new(), host: "127.0.0.1".into(), port: 8080, alias: None,
                threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8), slots: 1, ctx: 16384,
                temp: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, max_tokens: 4096, repeat_penalty: 1.0, repeat_last_n: 64, thinking: None };
            let mut it = args.iter();
            let mut per_slot = None;
            while let Some(a) = it.next() {
                let mut val = || it.next().cloned().unwrap_or_default();
                match a.as_str() {
                    "-m" | "--model" => o.model = val(),
                    "--host" => o.host = val(),
                    "--port" => o.port = val().parse()?,
                    "--alias" | "-a" => o.alias = Some(val()),
                    "-t" | "--threads" => o.threads = val().parse()?,
                    "-np" | "--parallel" => o.slots = val().parse()?,
                    "-c" | "--ctx-size" => o.ctx = val().parse()?,
                    "--kv-unified-per-slot" => per_slot = Some(val().parse::<usize>()?),
                    "--temp" => o.temp = val().parse()?,
                    "--top-k" => o.top_k = val().parse()?,
                    "--top-p" => o.top_p = val().parse()?,
                    "--min-p" => o.min_p = val().parse()?,
                    "-n" | "--n-predict" => o.max_tokens = val().parse()?,
                    "--repeat-penalty" => o.repeat_penalty = val().parse()?,
                    "--repeat-last-n" => o.repeat_last_n = val().parse()?,
                    "--think" => o.thinking = Some(val() == "on"),
                    // value-taking flags that do not apply on the CPU
                    "-ngl" | "--n-gpu-layers" | "-tb" | "--threads-batch" | "-fa" | "--flash-attn" | "--reasoning-format" | "-b" | "-ub" => { val(); }
                    _ => {} // switches such as --jinja, --kv-unified, --no-webui, --metrics
                }
            }
            if let Some(c) = per_slot { o.ctx = c; } else if o.slots > 1 && o.ctx % o.slots == 0 && o.ctx > 16384 { o.ctx /= o.slots; }
            if o.model.is_empty() { anyhow::bail!("serve: -m MODEL is required"); }
            if !place_on() { std::env::set_var("LFM3_NO_PLACE", "1"); }
            lfm3_rs::server::run(o)?;
        }
        Cmd::Textcheck { model, tokenizer_json, cases, dump_ids } => {
            if !lfm3_rs::text::check::run(&model, &tokenizer_json, &cases, dump_ids.as_deref())? { std::process::exit(1); }
        }
        Cmd::Run { model, tokenizer, prompt, n, threads, temp, rep_penalty } => {
            let g = gguf::Gguf::open(&model)?;
            let mut m = model::Model::load(&g)?;
            let tk = match tokenizer { Some(p) => tokenizers::Tokenizer::from_file(&p).map_err(|e| anyhow::anyhow!("{e}"))?,
                None => lfm3_rs::text::Tokenizer::from_gguf(&g)?.hf };
            let text = format!("<|startoftext|><|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
            let ids: Vec<u32> = tk.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
            let pool = pool::Pool::new(threads);
            if place_on() { m.place(&pool, &g); }
            let mut st = model::State::new(&m, ids.len() + n + 8);
            let t0 = Instant::now();
            m.prefill(&pool, &mut st, &ids, true);
            let tp = t0.elapsed().as_secs_f64();
            let mut out: Vec<u32> = vec![]; let mut seed = 42u64;
            let t1 = Instant::now();
            for _ in 0..n {
                if rep_penalty != 1.0 { for &t in ids.iter().chain(out.iter()) { let l = &mut st.logits[t as usize]; *l = if *l > 0.0 { *l / rep_penalty } else { *l * rep_penalty }; } }
                let next = if temp <= 0.0 { model::argmax(&st.logits) as u32 } else {
                    let mx = st.logits.iter().cloned().fold(f32::MIN, f32::max);
                    let ps: Vec<f32> = st.logits.iter().map(|l| ((l - mx) / temp).exp()).collect();
                    let s: f32 = ps.iter().sum(); seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                    let mut u = (seed >> 11) as f32 / (1u64 << 53) as f32 * s; let mut k = 0;
                    while k + 1 < ps.len() && u > ps[k] { u -= ps[k]; k += 1; } k as u32 };
                if next == m.cfg.eos || tk.id_to_token(next).as_deref() == Some("<|im_end|>") { break; }
                out.push(next);
                m.step(&pool, &mut st, next, true);
            }
            let tg = t1.elapsed().as_secs_f64();
            println!("{}", tk.decode(&out, true).map_err(|e| anyhow::anyhow!("{e}"))?);
            eprintln!("[prompt {} tok {:.1} tok/s | gen {} tok {:.1} tok/s]", ids.len(), ids.len() as f64 / tp, out.len(), out.len() as f64 / tg);
        }
    }
    Ok(())
}
