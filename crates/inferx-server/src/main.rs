//! Standalone `inferx-server` HTTP/SSE continuous-batching server binary.

use std::env;
use std::path::PathBuf;
use std::process;
use std::thread;
use std::time::Duration;

use inferx_runtime::SchedulerConfig;
use inferx_server::ServerHandle;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: inferx-server <model_dir> [--addr 127.0.0.1:8080] [--max-batch 8]");
        process::exit(1);
    }

    let model_dir = PathBuf::from(&args[0]);
    let mut addr = "127.0.0.1:8080".to_string();
    let mut max_batch = 8usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--addr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    addr = v.clone();
                }
            }
            "--max-batch" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    max_batch = v.parse().unwrap_or(8);
                }
            }
            _ => {}
        }
        i += 1;
    }

    let cfg = SchedulerConfig {
        max_batch_size: max_batch,
        ..Default::default()
    };
    let handle = match ServerHandle::start(&addr, model_dir, cfg) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("fatal: failed to start inferx-server: {e}");
            process::exit(1);
        }
    };

    println!(
        "[inferx-server] Listening on http://{} (max_batch={max_batch}, endpoints: GET /health, POST /v1/generate)",
        handle.local_addr()
    );

    loop {
        thread::sleep(Duration::from_secs(60));
    }
}
