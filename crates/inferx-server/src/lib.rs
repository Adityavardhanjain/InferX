//! Zero-dependency-bloat HTTP/1.1 + Server-Sent Events (SSE) streaming inference server.
//!
//! Architecture:
//! - One dedicated synchronous engine thread owns `LlamaModel`, `CpuSimdBackend`,
//!   `ByteLevelBpeTokenizer`, and `ContinuousBatchScheduler`, stepping continuously whenever
//!   work is queued.
//! - Concurrent HTTP worker threads parse `GET /health` and `POST /v1/generate`, submit
//!   requests to the engine channel, and stream tokens immediately via `text/event-stream` SSE.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use inferx_core::ComputeBackend;
use inferx_kernels::CpuSimdBackend;
use inferx_model::{LlamaModel, SamplerConfig};
use inferx_runtime::{ContinuousBatchScheduler, RequestId, SchedulerConfig};
use inferx_tokenizer::{ByteLevelBpeTokenizer, StreamingDecoder};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
struct GenerateRequest {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    temperature: f32,
    #[serde(default)]
    top_k: usize,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default = "default_stream")]
    stream: bool,
}

fn default_max_tokens() -> usize {
    32
}
fn default_top_p() -> f32 {
    1.0
}
fn default_seed() -> u64 {
    42
}
fn default_stream() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    backend: &'static str,
    active_requests: usize,
    waiting_requests: usize,
    completed_total: u64,
}

#[derive(Debug, Serialize)]
struct SseTokenChunk {
    token_id: u32,
    text: String,
}

#[derive(Debug)]
enum StreamMsg {
    Token { id: u32, text: String },
    Done,
    Error(String),
}

enum EngineCmd {
    Submit {
        prompt: String,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
        tx: mpsc::Sender<StreamMsg>,
    },
    Health {
        reply: mpsc::Sender<HealthResponse>,
    },
    Shutdown,
}

/// Running inference server handle supporting clean shutdown in tests and binaries.
#[derive(Debug)]
pub struct ServerHandle {
    local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    engine_tx: mpsc::Sender<EngineCmd>,
    accept_thread: Option<JoinHandle<()>>,
    engine_thread: Option<JoinHandle<()>>,
}

impl ServerHandle {
    /// Bind an HTTP/SSE inference server on `bind_addr` (pass `"127.0.0.1:0"` for ephemeral port).
    pub fn start(
        bind_addr: &str,
        model_dir: PathBuf,
        sched_cfg: SchedulerConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let model = LlamaModel::load(&model_dir)?;
        let tokenizer = ByteLevelBpeTokenizer::from_file(model_dir.join("tokenizer.json"))?;
        let scheduler = ContinuousBatchScheduler::new(&model, sched_cfg)?;

        let listener = TcpListener::bind(bind_addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;

        let (engine_tx, engine_rx) = mpsc::channel::<EngineCmd>();
        let shutdown = Arc::new(AtomicBool::new(false));

        let engine_thread = thread::spawn(move || {
            run_engine_loop(model, tokenizer, scheduler, engine_rx);
        });

        let accept_tx = engine_tx.clone();
        let accept_stop = Arc::clone(&shutdown);
        let accept_thread = thread::spawn(move || {
            while !accept_stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let tx = accept_tx.clone();
                        thread::spawn(move || {
                            let _ = handle_connection(stream, tx);
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            local_addr,
            shutdown,
            engine_tx,
            accept_thread: Some(accept_thread),
            engine_thread: Some(engine_thread),
        })
    }

    /// Bound TCP socket address (useful when binding `127.0.0.1:0`).
    #[inline]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Stop accepting connections and shut down the engine thread cleanly.
    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = self.engine_tx.send(EngineCmd::Shutdown);
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.engine_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = self.engine_tx.send(EngineCmd::Shutdown);
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.engine_thread.take() {
            let _ = h.join();
        }
    }
}

struct ClientSink {
    tx: mpsc::Sender<StreamMsg>,
    decoder: StreamingDecoder,
}

fn run_engine_loop(
    model: LlamaModel,
    tokenizer: ByteLevelBpeTokenizer,
    mut scheduler: ContinuousBatchScheduler,
    rx: mpsc::Receiver<EngineCmd>,
) {
    let backend = CpuSimdBackend::new();
    let mut sinks: HashMap<RequestId, ClientSink> = HashMap::new();

    loop {
        // Block when idle; poll non-blocking while continuous batch has active/waiting work.
        let next_cmd = if scheduler.has_work() {
            rx.try_recv().ok()
        } else {
            match rx.recv() {
                Ok(c) => Some(c),
                Err(_) => break,
            }
        };

        if let Some(cmd) = next_cmd {
            match cmd {
                EngineCmd::Shutdown => break,
                EngineCmd::Health { reply } => {
                    let _ = reply.send(HealthResponse {
                        status: "ok",
                        backend: backend.name(),
                        active_requests: scheduler.active_count(),
                        waiting_requests: scheduler.waiting_count(),
                        completed_total: scheduler.completed_total(),
                    });
                }
                EngineCmd::Submit {
                    prompt,
                    max_tokens,
                    sampler_cfg,
                    tx,
                } => {
                    let mut ids = Vec::new();
                    if let Some(bos) = model.config().bos_token_id {
                        ids.push(bos);
                    }
                    ids.extend(tokenizer.encode(&prompt));
                    let req_id = scheduler.submit(ids, max_tokens, sampler_cfg);
                    sinks.insert(
                        req_id,
                        ClientSink {
                            tx,
                            decoder: StreamingDecoder::new(),
                        },
                    );
                }
            }
            // Drain any additional queued submissions so simultaneous arrivals batch together!
            while let Ok(more) = rx.try_recv() {
                match more {
                    EngineCmd::Shutdown => return,
                    EngineCmd::Health { reply } => {
                        let _ = reply.send(HealthResponse {
                            status: "ok",
                            backend: backend.name(),
                            active_requests: scheduler.active_count(),
                            waiting_requests: scheduler.waiting_count(),
                            completed_total: scheduler.completed_total(),
                        });
                    }
                    EngineCmd::Submit {
                        prompt,
                        max_tokens,
                        sampler_cfg,
                        tx,
                    } => {
                        let mut ids = Vec::new();
                        if let Some(bos) = model.config().bos_token_id {
                            ids.push(bos);
                        }
                        ids.extend(tokenizer.encode(&prompt));
                        let req_id = scheduler.submit(ids, max_tokens, sampler_cfg);
                        sinks.insert(
                            req_id,
                            ClientSink {
                                tx,
                                decoder: StreamingDecoder::new(),
                            },
                        );
                    }
                }
            }
        }

        if !scheduler.has_work() {
            continue;
        }

        match scheduler.step(&model, &backend) {
            Ok(events) => {
                for ev in events {
                    let mut client_disconnected = false;
                    if let Some(sink) = sinks.get_mut(&ev.request_id) {
                        if let Some(tok_id) = ev.token_id {
                            if !model.config().is_eos(tok_id) {
                                let text = sink.decoder.push_token(&tokenizer, tok_id, true);
                                if sink.tx.send(StreamMsg::Token { id: tok_id, text }).is_err() {
                                    client_disconnected = true;
                                }
                            }
                        }
                        if ev.finished.is_some() {
                            let tail = sink.decoder.flush_lossy();
                            if !tail.is_empty() {
                                let _ = sink.tx.send(StreamMsg::Token { id: 0, text: tail });
                            }
                            let _ = sink.tx.send(StreamMsg::Done);
                            sinks.remove(&ev.request_id);
                        }
                    }
                    if client_disconnected {
                        scheduler.cancel(ev.request_id);
                        sinks.remove(&ev.request_id);
                    }
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for (_, sink) in sinks.drain() {
                    let _ = sink.tx.send(StreamMsg::Error(msg.clone()));
                }
            }
        }
    }
}

fn handle_connection(
    mut stream: TcpStream,
    engine_tx: mpsc::Sender<EngineCmd>,
) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    let mut reader = BufReader::new(stream.try_clone()?);

    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(&mut stream, "400 Bad Request", r#"{"error":"bad request"}"#);
    }
    let (method, path) = (parts[0], parts[1]);

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    match (method, path) {
        ("GET", "/health") => {
            let (tx, rx) = mpsc::channel();
            if engine_tx.send(EngineCmd::Health { reply: tx }).is_ok() {
                if let Ok(resp) = rx.recv() {
                    let body = serde_json::to_string(&resp).unwrap_or_default();
                    return write_json(&mut stream, "200 OK", &body);
                }
            }
            write_json(
                &mut stream,
                "503 Service Unavailable",
                r#"{"status":"down"}"#,
            )
        }
        ("POST", "/v1/generate") => {
            let mut body_bytes = vec![0u8; content_length];
            reader.read_exact(&mut body_bytes)?;
            let req: GenerateRequest = match serde_json::from_slice(&body_bytes) {
                Ok(r) => r,
                Err(e) => {
                    let err_json = format!(r#"{{"error":"invalid JSON: {e}"}}"#);
                    return write_json(&mut stream, "400 Bad Request", &err_json);
                }
            };

            let (tx, rx) = mpsc::channel();
            let sampler_cfg = SamplerConfig {
                temperature: req.temperature,
                top_k: req.top_k,
                top_p: req.top_p,
                seed: req.seed,
            };
            if engine_tx
                .send(EngineCmd::Submit {
                    prompt: req.prompt,
                    max_tokens: req.max_tokens,
                    sampler_cfg,
                    tx,
                })
                .is_err()
            {
                return write_json(
                    &mut stream,
                    "503 Service Unavailable",
                    r#"{"error":"engine stopped"}"#,
                );
            }

            if req.stream {
                stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
                )?;
                stream.flush()?;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        StreamMsg::Token { id, text } => {
                            let payload =
                                serde_json::to_string(&SseTokenChunk { token_id: id, text })
                                    .unwrap_or_default();
                            write!(stream, "data: {payload}\n\n")?;
                            stream.flush()?;
                        }
                        StreamMsg::Done => {
                            stream.write_all(b"data: [DONE]\n\n")?;
                            stream.flush()?;
                            break;
                        }
                        StreamMsg::Error(e) => {
                            write!(stream, "event: error\ndata: {e}\n\n")?;
                            stream.flush()?;
                            break;
                        }
                    }
                }
                Ok(())
            } else {
                let mut full_text = String::new();
                let mut token_ids = Vec::new();
                while let Ok(msg) = rx.recv() {
                    match msg {
                        StreamMsg::Token { id, text } => {
                            token_ids.push(id);
                            full_text.push_str(&text);
                        }
                        StreamMsg::Done => break,
                        StreamMsg::Error(e) => {
                            return write_json(
                                &mut stream,
                                "500 Internal Server Error",
                                &format!(r#"{{"error":"{e}"}}"#),
                            );
                        }
                    }
                }
                let body = serde_json::json!({
                    "text": full_text,
                    "token_ids": token_ids,
                })
                .to_string();
                write_json(&mut stream, "200 OK", &body)
            }
        }
        _ => write_json(&mut stream, "404 Not Found", r#"{"error":"not found"}"#),
    }
}

fn write_json(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    stream.flush()
}
