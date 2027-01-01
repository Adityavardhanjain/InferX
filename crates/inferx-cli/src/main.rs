//! `inferx` — Minimal CLI for inspecting HuggingFace Safetensors models and running
//! streaming autoregressive generation on `CpuRefBackend`.

use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use inferx_core::{BumpArena, ComputeBackend, CpuRefBackend};
use inferx_kernels::CpuSimdBackend;
use inferx_model::{LlamaModel, Sampler, SamplerConfig};
use inferx_runtime::InferenceEngine;
use inferx_tokenizer::{ByteLevelBpeTokenizer, StreamingDecoder};

fn print_usage() {
    eprintln!(
        "InferX CLI (Milestone 2 — Minimal Inference Runtime)\n\
         \n\
         USAGE:\n\
         \x20 inferx inspect <model_dir>\n\
         \x20 inferx generate <model_dir> --prompt <TEXT> [OPTIONS]\n\
         \n\
         GENERATE OPTIONS:\n\
         \x20 --prompt <TEXT>        Input prompt string (required)\n\
         \x20 --max-tokens <N>       Maximum tokens to generate (default: 32)\n\
         \x20 --temperature <F>      Sampling temperature; 0.0 = greedy (default: 0.0)\n\
         \x20 --top-k <N>            Top-K filter; 0 = disabled (default: 0)\n\
         \x20 --top-p <F>            Nucleus Top-P threshold (default: 1.0)\n\
         \x20 --seed <U64>           Deterministic PRNG seed (default: 42)\n\
         \x20 --no-bos               Do not prepend model BOS token ID"
    );
}

fn cmd_inspect(model_dir: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let model = LlamaModel::load(&model_dir)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let cfg = model.config();

    println!("=== InferX Model Inspection ===");
    println!("Directory:           {}", model_dir.display());
    println!("Load time (mmap):    {load_ms:.2} ms");
    println!(
        "Checkpoint size:     {:.2} MiB ({} tensors, dtype={})",
        model.checkpoint_bytes() as f64 / (1024.0 * 1024.0),
        model.num_tensors(),
        model.dtype()
    );
    println!(
        "Architecture:        type={:?}, layers={}, hidden={}, intermediate={}",
        cfg.model_type.as_deref().unwrap_or("llama"),
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.intermediate_size
    );
    println!(
        "Attention (GQA):     q_heads={}, kv_heads={} ({}:1), head_dim={}",
        cfg.num_attention_heads,
        cfg.num_kv_heads(),
        cfg.num_attention_heads / cfg.num_kv_heads(),
        cfg.head_dim()
    );
    println!(
        "RoPE / Norm:         theta={}, rms_eps={:.1e}, max_pos={}",
        cfg.rope_theta, cfg.rms_norm_eps, cfg.max_position_embeddings
    );
    println!(
        "Vocabulary:          vocab_size={}, tie_word_embeddings={}, bos={:?}, eos={:?}",
        cfg.vocab_size, cfg.tie_word_embeddings, cfg.bos_token_id, cfg.eos_token_id
    );
    Ok(())
}

struct GenerateArgs {
    model_dir: PathBuf,
    prompt: String,
    max_tokens: usize,
    sampler_cfg: SamplerConfig,
    add_bos: bool,
    use_kv_cache: bool,
    use_simd: bool,
}

fn parse_generate_args(args: &[String]) -> Result<GenerateArgs, String> {
    if args.is_empty() {
        return Err("missing <model_dir>".into());
    }
    let model_dir = PathBuf::from(&args[0]);
    let mut prompt: Option<String> = None;
    let mut max_tokens = 32usize;
    let mut sampler_cfg = SamplerConfig::default();
    let mut add_bos = true;
    let mut use_kv_cache = true;
    let mut use_simd = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                i += 1;
                prompt = Some(
                    args.get(i)
                        .ok_or_else(|| "--prompt requires a value".to_string())?
                        .clone(),
                );
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .ok_or_else(|| "--max-tokens requires a value".to_string())?
                    .parse()
                    .map_err(|_| "invalid integer for --max-tokens".to_string())?;
            }
            "--temperature" => {
                i += 1;
                sampler_cfg.temperature = args
                    .get(i)
                    .ok_or_else(|| "--temperature requires a value".to_string())?
                    .parse()
                    .map_err(|_| "invalid float for --temperature".to_string())?;
            }
            "--top-k" => {
                i += 1;
                sampler_cfg.top_k = args
                    .get(i)
                    .ok_or_else(|| "--top-k requires a value".to_string())?
                    .parse()
                    .map_err(|_| "invalid integer for --top-k".to_string())?;
            }
            "--top-p" => {
                i += 1;
                sampler_cfg.top_p = args
                    .get(i)
                    .ok_or_else(|| "--top-p requires a value".to_string())?
                    .parse()
                    .map_err(|_| "invalid float for --top-p".to_string())?;
            }
            "--seed" => {
                i += 1;
                sampler_cfg.seed = args
                    .get(i)
                    .ok_or_else(|| "--seed requires a value".to_string())?
                    .parse()
                    .map_err(|_| "invalid u64 for --seed".to_string())?;
            }
            "--no-bos" => add_bos = false,
            "--no-kv-cache" => use_kv_cache = false,
            "--backend" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("simd") => use_simd = true,
                    Some("ref") => use_simd = false,
                    _ => return Err("--backend must be 'simd' or 'ref'".into()),
                }
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let prompt = prompt.ok_or_else(|| "missing required --prompt <TEXT>".to_string())?;
    Ok(GenerateArgs {
        model_dir,
        prompt,
        max_tokens,
        sampler_cfg,
        add_bos,
        use_kv_cache,
        use_simd,
    })
}

fn cmd_generate(opts: GenerateArgs) -> Result<(), Box<dyn std::error::Error>> {
    let t_load = Instant::now();
    let model = LlamaModel::load(&opts.model_dir)?;
    let tokenizer = ByteLevelBpeTokenizer::from_file(opts.model_dir.join("tokenizer.json"))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let mut token_ids = Vec::new();
    if opts.add_bos {
        if let Some(bos) = model.config().bos_token_id {
            token_ids.push(bos);
        }
    }
    token_ids.extend(tokenizer.encode(&opts.prompt));
    if token_ids.is_empty() {
        return Err("encoded prompt produced 0 tokens".into());
    }

    let prompt_len = token_ids.len();
    let max_seq = prompt_len + opts.max_tokens;
    let simd_backend = CpuSimdBackend::new();
    let ref_backend = CpuRefBackend::new();
    let backend: &dyn ComputeBackend = if opts.use_simd {
        &simd_backend
    } else {
        &ref_backend
    };
    let mut decoder = StreamingDecoder::new();

    print!("{}", opts.prompt);
    io::stdout().flush()?;

    if opts.use_kv_cache {
        let mut engine = InferenceEngine::new(&model, max_seq, prompt_len)?;
        let (_, metrics) = engine.generate(
            &model,
            backend,
            &token_ids,
            opts.max_tokens,
            opts.sampler_cfg,
            |next_id| {
                if !model.config().is_eos(next_id) {
                    let piece = decoder.push_token(&tokenizer, next_id, true);
                    if !piece.is_empty() {
                        print!("{piece}");
                        let _ = io::stdout().flush();
                    }
                }
            },
        )?;
        let tail = decoder.flush_lossy();
        if !tail.is_empty() {
            print!("{tail}");
        }
        println!();
        eprintln!(
            "\n[inferx] backend={} | mode=kv-cached | load={load_ms:.1}ms | prompt_toks={} | gen_toks={} | \
             TTFT={:.1}ms | TPOT={:.2}ms | decode={:.1} tok/s | kv={:.1} KiB | peak_arena={:.1} KiB",
            backend.name(),
            metrics.prompt_tokens,
            metrics.generated_tokens,
            metrics.ttft_ms,
            metrics.tpot_ms,
            metrics.decode_tok_per_s,
            metrics.kv_cache_bytes as f64 / 1024.0,
            metrics.peak_arena_bytes as f64 / 1024.0,
        );
        return Ok(());
    }

    let mut arena = BumpArena::with_capacity(model.recommended_arena_bytes(max_seq))?;
    let mut sampler = Sampler::new(opts.sampler_cfg);

    let t_gen = Instant::now();
    let mut ttft_ms = 0.0_f64;
    let mut generated = 0usize;

    for step in 0..opts.max_tokens {
        let logits_buf = model.forward_last_logits(backend, &token_ids, &mut arena)?;
        let next_id = sampler.sample(&logits_buf.to_f32_vec());

        if step == 0 {
            ttft_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
        }
        token_ids.push(next_id);
        generated += 1;

        if model.config().is_eos(next_id) {
            break;
        }
        let piece = decoder.push_token(&tokenizer, next_id, true);
        if !piece.is_empty() {
            print!("{piece}");
            io::stdout().flush()?;
        }
    }
    let tail = decoder.flush_lossy();
    if !tail.is_empty() {
        print!("{tail}");
    }
    println!();

    let total_gen_s = t_gen.elapsed().as_secs_f64();
    let tok_per_s = if total_gen_s > 0.0 {
        generated as f64 / total_gen_s
    } else {
        0.0
    };
    let tpot_ms = if generated > 1 {
        ((total_gen_s * 1000.0) - ttft_ms) / ((generated - 1) as f64)
    } else {
        ttft_ms
    };

    eprintln!(
        "\n[inferx] load={load_ms:.1}ms | prompt_toks={prompt_len} | gen_toks={generated} | \
         TTFT={ttft_ms:.1}ms | TPOT={tpot_ms:.1}ms | speed={tok_per_s:.2} tok/s | \
         peak_arena={:.2} KiB",
        arena.peak_used_bytes() as f64 / 1024.0
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(1);
    }

    let result = match args[0].as_str() {
        "inspect" => {
            if args.len() != 2 {
                print_usage();
                process::exit(1);
            }
            cmd_inspect(PathBuf::from(&args[1]))
        }
        "generate" => match parse_generate_args(&args[1..]) {
            Ok(opts) => cmd_generate(opts),
            Err(msg) => {
                eprintln!("error: {msg}\n");
                print_usage();
                process::exit(1);
            }
        },
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => {
            eprintln!("error: unknown subcommand '{other}'\n");
            print_usage();
            process::exit(1);
        }
    };

    if let Err(err) = result {
        eprintln!("fatal: {err}");
        process::exit(1);
    }
}
