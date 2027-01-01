# Milestone 6: Production-Oriented Inference (Continuous Batching & Streaming)

- **Phase:** 6 of 7
- **Prerequisites:** Completed Milestone 3 (`ContiguousKvCache`) & Milestone 4 (`CpuSimdBackend`)

---

## 1. Key Serving Systems Concepts

1. **Iteration-Level Continuous Batching (Orca — Yu et al., 2022):**
   - Static batching wastes compute whenever one sequence finishes early while waiting for the longest sequence in the batch.
   - `ContinuousBatchScheduler` schedules at **iteration granularity**: the moment any sequence emits `EOS` or hits `max_tokens`, its KV-cache slot is cleared in $O(1)$ and immediately reassigned to the next waiting request on the very next iteration.
2. **Chunked Prefill (Sarathi-Serve — Agrawal et al., 2024):**
   - A 2048-token prompt prefill would stall every ongoing decode request's TPOT if processed monolithically. Splitting prefills into `max_prefill_chunk` slices interleaves prompt ingestion with low-latency decode steps.
3. **Synchronous Core, Concurrent HTTP/SSE Edge:**
   - The core scheduler runs deterministically on a single dedicated engine thread while `inferx-server` serves concurrent HTTP/1.1 clients over `std::net::TcpListener` and streams tokens via Server-Sent Events (`text/event-stream`) with zero async-runtime crate bloat.

---

## 2. Exact Modules Created

| Path | Responsibility |
| :--- | :--- |
| `crates/inferx-runtime/src/scheduler.rs` | `ContinuousBatchScheduler`, chunked prefill state machine, KV-slot pooling, and cancellation. |
| `crates/inferx-server/src/lib.rs` | Concurrent HTTP/1.1 + SSE (`GET /health`, `POST /v1/generate`) streaming server backed by `ContinuousBatchScheduler` + `CpuSimdBackend`. |
| `crates/inferx-server/src/main.rs` | `inferx-server` standalone serving binary. |
| `crates/inferx-server/tests/sse_streaming.rs` | Concurrent 4-client loopback HTTP/SSE integration test verifying exact token parity and clean shutdown. |

---

## 3. Acceptance Criteria

- [x] **AC-1:** `ContinuousBatchScheduler` supports admission control, chunked prefill, iteration-level slot recycling, and cancellation with zero KV leaks.
- [x] **AC-2:** `inferx-server` streams real-time SSE tokens to 4 concurrent clients on loopback matching single-sequence reference output identically.
- [x] **AC-3:** All lints and tests pass offline in CI.
