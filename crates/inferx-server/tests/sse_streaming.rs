//! Milestone 6 — Concurrent 4-Client HTTP/SSE Continuous-Batching Integration Test.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::thread;

use inferx_kernels::CpuSimdBackend;
use inferx_model::{LlamaModel, SamplerConfig};
use inferx_runtime::{InferenceEngine, SchedulerConfig};
use inferx_server::ServerHandle;
use inferx_tokenizer::ByteLevelBpeTokenizer;
use serde::Deserialize;

#[derive(Deserialize)]
struct SseEvent {
    token_id: u32,
}

fn send_http(addr: std::net::SocketAddr, raw_req: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(raw_req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    resp
}

#[test]
fn test_concurrent_sse_streaming_matches_reference() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fixtures")
        .join("m02_mini_llama")
        .join("tied_f32");

    // Compute ground-truth 8-token greedy sequence via single-request InferenceEngine
    let model = LlamaModel::load(&model_dir).unwrap();
    let tok = ByteLevelBpeTokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();
    let mut prompt_ids = vec![model.config().bos_token_id.unwrap()];
    prompt_ids.extend(tok.encode("hello world! InferX"));
    let mut eng = InferenceEngine::new(&model, prompt_ids.len() + 16, prompt_ids.len()).unwrap();
    let (expected_tokens, _) = eng
        .generate(
            &model,
            &CpuSimdBackend::new(),
            &prompt_ids,
            8,
            SamplerConfig::default(),
            |_| {},
        )
        .unwrap();

    // Start live HTTP/SSE server on ephemeral loopback port with max_batch=2 (forcing queueing
    // + slot recycling across 4 concurrent clients!) and chunked prefill=2!
    let server = ServerHandle::start(
        "127.0.0.1:0",
        model_dir,
        SchedulerConfig {
            max_batch_size: 2,
            max_seq_len: 64,
            max_prefill_chunk: 2,
        },
    )
    .unwrap();
    let addr = server.local_addr();

    // 1. Check GET /health
    let health = send_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(health.contains("200 OK"), "unexpected health: {health}");
    assert!(health.contains("\"backend\":\"cpu-simd\""));

    // 2. Fire 4 concurrent SSE streaming clients simultaneously
    let mut handles = Vec::new();
    for _ in 0..4 {
        let exp = expected_tokens.clone();
        handles.push(thread::spawn(move || {
            let body = r#"{"prompt":"hello world! InferX","max_tokens":8,"temperature":0.0,"stream":true}"#;
            let req = format!(
                "POST /v1/generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let resp = send_http(addr, &req);
            assert!(resp.contains("text/event-stream"), "missing SSE header: {resp}");
            assert!(resp.contains("data: [DONE]"), "missing [DONE] sentinel: {resp}");

            let mut received_ids = Vec::new();
            for line in resp.lines() {
                if let Some(json_str) = line.strip_prefix("data: ") {
                    if json_str == "[DONE]" {
                        break;
                    }
                    let ev: SseEvent = serde_json::from_str(json_str).unwrap();
                    received_ids.push(ev.token_id);
                }
            }
            assert_eq!(received_ids, exp, "SSE streamed token IDs diverged!");
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    server.shutdown();
}
