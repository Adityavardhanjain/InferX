//! Milestone 3 — AC-2: Zero-Heap-Allocation Decode Gate.
//!
//! Wraps Rust's `System` allocator in an atomic counting `#[global_allocator]` and proves
//! that once `ContiguousKvCache` and `DecodeWorkspace` are pre-allocated, running 16
//! autoregressive decode steps (`forward_cached_into` + greedy `Sampler::sample`) performs
//! **strictly 0 heap allocations (`malloc` / `realloc`)**.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use inferx_core::CpuRefBackend;
use inferx_model::{DecodeWorkspace, LlamaModel, Sampler, SamplerConfig};
use inferx_runtime::ContiguousKvCache;

struct CountingAlloc;

static RECORDING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while incrementing atomic counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if RECORDING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Forwarded unchanged to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded unchanged to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if RECORDING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: Forwarded unchanged to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn test_zero_heap_allocations_during_cached_decode() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fixtures")
        .join("m02_mini_llama")
        .join("tied_f32");

    let model = LlamaModel::load(&model_dir).unwrap();
    let backend = CpuRefBackend::new();
    let prompt = [271_u32, 259, 264, 33, 270];
    let decode_steps = 16usize;

    let mut kv = ContiguousKvCache::for_model(&model, prompt.len() + decode_steps).unwrap();
    let mut ws = DecodeWorkspace::new(&model, prompt.len()).unwrap();
    let mut sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });

    // Warmup prefill (populates KV-cache[0..5])
    model
        .forward_cached_into(&backend, &prompt, &mut kv, &mut ws)
        .unwrap();
    let mut next_tok = sampler.sample(ws.logits_f32());

    // Arm allocation counter and run 16 consecutive autoregressive decode steps!
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    RECORDING.store(true, Ordering::SeqCst);

    for _ in 0..decode_steps {
        let step_in = [next_tok];
        model
            .forward_cached_into(&backend, &step_in, &mut kv, &mut ws)
            .unwrap();
        next_tok = sampler.sample(ws.logits_f32());
    }

    RECORDING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);

    println!(
        "  [ZERO-ALLOC-GATE] {decode_steps} decode steps completed with {allocs} heap allocations ({bytes} bytes)"
    );
    assert_eq!(
        allocs, 0,
        "Decode hot path performed {allocs} hidden heap allocations ({bytes} bytes)!"
    );
}
