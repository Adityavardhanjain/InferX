#ifndef INFERX_THREAD_POOL_HPP
#define INFERX_THREAD_POOL_HPP

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

namespace inferx {

/* Persistent thread pool with atomic dynamic tile stealing.
 *
 * Why dynamic stealing matters on Intel Alder Lake (2 P-cores + 8 E-cores):
 * Static equal chunking leaves fast P-cores idle waiting for slower E-cores.
 * Pulling small tiles via `next_tile.fetch_add(tile_size)` lets P-cores consume
 * proportionally more tiles so all physical cores finish simultaneously.
 */
class DynamicThreadPool {
public:
    using TaskFn = void (*)(void* ctx, size_t start, size_t end);

    static DynamicThreadPool& instance() {
        static DynamicThreadPool pool;
        return pool;
    }

    size_t max_workers() const noexcept {
        return workers_.size() + 1;
    }

    void parallel_for(
        size_t total_items,
        size_t tile_size,
        size_t requested_threads,
        TaskFn fn,
        void* ctx
    ) noexcept {
        if (total_items == 0) {
            return;
        }
        if (tile_size == 0) {
            tile_size = 1;
        }

        size_t n_threads = requested_threads == 0 ? max_workers() : requested_threads;
        if (n_threads > max_workers()) {
            n_threads = max_workers();
        }
        // Avoid wakeup overhead when work fits in a single tile or single thread requested.
        if (n_threads <= 1 || total_items <= tile_size) {
            fn(ctx, 0, total_items);
            return;
        }

        size_t active_workers = n_threads - 1;
        {
            std::lock_guard<std::mutex> lock(dispatch_mutex_);
            current_fn_ = fn;
            current_ctx_ = ctx;
            total_items_ = total_items;
            tile_size_ = tile_size;
            active_workers_.store(active_workers, std::memory_order_relaxed);
            next_item_.store(0, std::memory_order_relaxed);
            workers_done_.store(0, std::memory_order_relaxed);
            generation_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();

        // Main thread participates directly as worker 0 (zero idle main-thread overhead).
        run_stealing_loop(fn, ctx, total_items, tile_size);

        // Wait for active worker threads to finish their final tile.
        if (workers_done_.load(std::memory_order_acquire) < active_workers) {
            std::unique_lock<std::mutex> lock(done_mutex_);
            cv_done_.wait(lock, [this, active_workers]() {
                return workers_done_.load(std::memory_order_acquire) >= active_workers;
            });
        }
    }

private:
    DynamicThreadPool() {
        unsigned int hw = std::thread::hardware_concurrency();
        size_t num_workers = hw > 1 ? static_cast<size_t>(hw - 1) : 0;
        workers_.reserve(num_workers);
        for (size_t id = 0; id < num_workers; ++id) {
            workers_.emplace_back([this, id]() { worker_main(id); });
        }
    }

    ~DynamicThreadPool() {
        {
            std::lock_guard<std::mutex> lock(dispatch_mutex_);
            shutdown_.store(true, std::memory_order_release);
            generation_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    void run_stealing_loop(TaskFn fn, void* ctx, size_t total, size_t tile) noexcept {
        for (;;) {
            size_t start = next_item_.fetch_add(tile, std::memory_order_relaxed);
            if (start >= total) {
                break;
            }
            size_t end = start + tile;
            if (end > total) {
                end = total;
            }
            fn(ctx, start, end);
        }
    }

    void worker_main(size_t worker_idx) {
        uint64_t seen_gen = 0;
        for (;;) {
            uint64_t next_gen = seen_gen + 1;
            {
                std::unique_lock<std::mutex> lock(dispatch_mutex_);
                cv_work_.wait(lock, [this, next_gen]() {
                    return generation_.load(std::memory_order_acquire) >= next_gen ||
                           shutdown_.load(std::memory_order_acquire);
                });
                if (shutdown_.load(std::memory_order_acquire)) {
                    return;
                }
                seen_gen = generation_.load(std::memory_order_acquire);
            }

            size_t active = active_workers_.load(std::memory_order_acquire);
            if (worker_idx < active) {
                run_stealing_loop(current_fn_, current_ctx_, total_items_, tile_size_);
                size_t finished = workers_done_.fetch_add(1, std::memory_order_acq_rel) + 1;
                if (finished == active) {
                    std::lock_guard<std::mutex> lock(done_mutex_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex dispatch_mutex_;
    std::condition_variable cv_work_;
    std::mutex done_mutex_;
    std::condition_variable cv_done_;

    TaskFn current_fn_ = nullptr;
    void* current_ctx_ = nullptr;
    size_t total_items_ = 0;
    size_t tile_size_ = 1;

    std::atomic<uint64_t> generation_{0};
    std::atomic<size_t> active_workers_{0};
    std::atomic<size_t> next_item_{0};
    std::atomic<size_t> workers_done_{0};
    std::atomic<bool> shutdown_{false};
};

} // namespace inferx

#endif /* INFERX_THREAD_POOL_HPP */
