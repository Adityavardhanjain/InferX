//! Milestone 7 — PagedAttention KV-Cache Parity, Fragmentation & CoW Prefix Caching Tests.

use std::path::Path;

use inferx_core::CpuRefBackend;
use inferx_model::{DecodeWorkspace, LlamaModel, Sampler, SamplerConfig};
use inferx_runtime::{ContiguousKvCache, KvBlockPool, PagedKvSequence};
use inferx_tokenizer::ByteLevelBpeTokenizer;

#[test]
fn test_paged_kv_bit_exact_parity_and_cow_prefix_sharing() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fixtures")
        .join("m02_mini_llama")
        .join("tied_f32");

    let model = LlamaModel::load(&model_dir).unwrap();
    let tok = ByteLevelBpeTokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();
    let backend = CpuRefBackend::new();

    let mut prompt = vec![model.config().bos_token_id.unwrap()];
    prompt.extend(tok.encode("hello world! InferX"));
    let gen_steps = 16usize;

    // 1. Ground truth: ContiguousKvCache
    let mut contig_kv = ContiguousKvCache::for_model(&model, 64).unwrap();
    let mut contig_ws = DecodeWorkspace::new(&model, prompt.len()).unwrap();
    let mut contig_sampler = Sampler::new(SamplerConfig::default());
    let mut contig_tokens = Vec::new();
    let mut contig_logits = Vec::new();

    for step in 0..gen_steps {
        let inp: &[u32] = if step == 0 {
            &prompt
        } else {
            &contig_tokens[step - 1..step]
        };
        model
            .forward_cached_into(&backend, inp, &mut contig_kv, &mut contig_ws)
            .unwrap();
        contig_logits.push(contig_ws.logits_f32().to_vec());
        contig_tokens.push(contig_sampler.sample(contig_ws.logits_f32()));
    }

    // 2. PagedAttention KV-cache with small block_size=4 (forces 6 physical blocks!)
    // Deliberately interleave a dummy sequence's allocations so physical block IDs are
    // strictly NON-CONTIGUOUS in memory!
    let mut pool = KvBlockPool::for_model(&model, 32, 4).unwrap();
    let dummy_block = pool.alloc_block().unwrap();
    let mut paged_seq = PagedKvSequence::new(&pool, 64).unwrap();
    let mut paged_ws = DecodeWorkspace::new(&model, prompt.len()).unwrap();
    let mut paged_sampler = Sampler::new(SamplerConfig::default());
    let mut paged_tokens = Vec::new();
    let mut max_diff = 0.0_f32;

    for (step, exp_l) in contig_logits.iter().enumerate() {
        let inp: &[u32] = if step == 0 {
            &prompt
        } else {
            &paged_tokens[step - 1..step]
        };
        {
            let mut handle = paged_seq.bind(&mut pool);
            model
                .forward_cached_into(&backend, inp, &mut handle, &mut paged_ws)
                .unwrap();
        }
        for (&a, &b) in paged_ws.logits_f32().iter().zip(exp_l.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        paged_tokens.push(paged_sampler.sample(paged_ws.logits_f32()));
    }

    assert_eq!(paged_tokens, contig_tokens, "Paged KV tokens diverged!");
    assert_eq!(
        max_diff, 0.0,
        "Paged KV should be bit-exact 0.0 vs Contiguous KV"
    );
    assert_eq!(
        paged_seq.block_table().len(),
        (prompt.len() + gen_steps - 1).div_ceil(4)
    );

    // 3. Test Zero-Copy Copy-on-Write (CoW) Prefix Sharing!
    let mut prefix_seq = PagedKvSequence::new(&pool, 64).unwrap();
    {
        let mut handle = prefix_seq.bind(&mut pool);
        model
            .forward_cached_into(&backend, &prompt, &mut handle, &mut paged_ws)
            .unwrap();
    }
    // Prompt has 5 tokens -> 2 physical blocks (block 0 full [0..4], block 1 has 1 token [4..5]).
    let shared_blocks = prefix_seq.block_table().to_vec();
    assert_eq!(shared_blocks.len(), 2);

    let alloc_before_fork = pool.allocated_blocks();
    let mut child_seq = prefix_seq.fork_prefix(&mut pool).unwrap();
    // Zero new physical blocks allocated on fork; ref_count incremented to 2!
    assert_eq!(pool.allocated_blocks(), alloc_before_fork);
    assert_eq!(pool.ref_count(shared_blocks[0]), 2);
    assert_eq!(pool.ref_count(shared_blocks[1]), 2);

    // Append 1 diverging token into `child_seq` -> triggers CoW ONLY on tail block 1!
    let cow_before = pool.cow_copies_total();
    {
        let mut handle = child_seq.bind(&mut pool);
        model
            .forward_cached_into(&backend, &[42], &mut handle, &mut paged_ws)
            .unwrap();
    }
    assert_eq!(pool.cow_copies_total(), cow_before + 1);
    assert_eq!(pool.ref_count(shared_blocks[0]), 2); // Full prefix block 0 STILL shared!
    assert_eq!(pool.ref_count(shared_blocks[1]), 1); // Tail block 1 unshared via CoW!
    assert_ne!(child_seq.block_table()[1], prefix_seq.block_table()[1]);

    // Cleanly release everything and verify ZERO leaked physical blocks!
    paged_seq.release_all(&mut pool);
    prefix_seq.release_all(&mut pool);
    child_seq.release_all(&mut pool);
    pool.release_block(dummy_block);
    assert_eq!(
        pool.allocated_blocks(),
        0,
        "physical KV block leak detected!"
    );
    assert_eq!(pool.free_blocks(), pool.total_blocks());

    println!(
        "  [PAGED-KV]  16/16 tokens BIT-EXACT (max_diff={max_diff:.3e}) | CoW prefix sharing & 0-leak free verified"
    );
}
