// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#ifndef LIB_JPEGLI_SCOPED_THREAD_POOL_H_
#define LIB_JPEGLI_SCOPED_THREAD_POOL_H_

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
#include <immintrin.h>
#endif

namespace jpegli {

inline void CpuPause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
  _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

// Sense-reversing atomic barrier for low-latency multi-phase loops.
class SpinBarrier {
 public:
  explicit SpinBarrier(size_t count)
      : count_(count), waiting_(count), sense_(0) {}

  void ArriveAndWait(size_t& local_sense) {
    if (count_ <= 1) return;
    local_sense ^= 1;
    if (waiting_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      waiting_.store(count_, std::memory_order_relaxed);
      sense_.store(local_sense, std::memory_order_release);
    } else {
      int spins = 0;
      while (sense_.load(std::memory_order_acquire) != local_sense) {
        if (++spins > 256) {
          std::this_thread::yield();
          spins = 0;
        } else {
          CpuPause();
        }
      }
    }
  }

 private:
  size_t count_;
  std::atomic<size_t> waiting_;
  std::atomic<size_t> sense_;
};

// Lightweight thread pool with short hybrid spin-then-sleep wakeup and
// atomic (epoch, stop, active_threads) state packing so active counts can
// change freely between consecutive RunN calls without torn reads.
class ScopedThreadPool {
 public:
  explicit ScopedThreadPool(size_t num_threads)
      : num_threads_(std::min<size_t>(std::max<size_t>(1, num_threads),
                                      kActiveMask)) {
    if (num_threads_ > 1) {
      workers_.reserve(num_threads_ - 1);
      for (size_t tid = 1; tid < num_threads_; ++tid) {
        workers_.emplace_back([this, tid]() { WorkerLoop(tid); });
      }
    }
  }

  ~ScopedThreadPool() {
    if (!workers_.empty()) {
      const uint64_t next_epoch = ++host_epoch_;
      state_.store((next_epoch << 16) | kStopBit | num_threads_,
                   std::memory_order_seq_cst);
      {
        std::lock_guard<std::mutex> lock(mu_);
        cv_.notify_all();
      }
      for (auto& w : workers_) {
        w.join();
      }
    }
  }

  ScopedThreadPool(const ScopedThreadPool&) = delete;
  ScopedThreadPool& operator=(const ScopedThreadPool&) = delete;

  size_t NumThreads() const { return num_threads_; }

  template <typename Fn>
  void Run(Fn&& fn) {
    RunN(num_threads_, std::forward<Fn>(fn));
  }

  template <typename Fn>
  void RunN(size_t max_active, Fn&& fn) {
    const size_t active =
        std::min(num_threads_, std::max<size_t>(1, max_active));
    if (active <= 1) {
      fn(0, 1);
      return;
    }
    std::function<void(size_t, size_t)> task(std::forward<Fn>(fn));
    task_ = &task;
    remaining_.store(active - 1, std::memory_order_release);
    const uint64_t next_epoch = ++host_epoch_;
    state_.store((next_epoch << 16) | static_cast<uint64_t>(active),
                 std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lock(mu_);
      cv_.notify_all();
    }
    task(0, active);
    for (int spin = 0; spin < 256; ++spin) {
      if (remaining_.load(std::memory_order_acquire) == 0) break;
      CpuPause();
    }
    if (remaining_.load(std::memory_order_acquire) != 0) {
      std::unique_lock<std::mutex> lock(mu_);
      done_cv_.wait(lock, [this]() {
        return remaining_.load(std::memory_order_acquire) == 0;
      });
    }
    task_ = nullptr;
  }

 private:
  static constexpr uint64_t kStopBit = 1ULL << 15;
  static constexpr uint64_t kActiveMask = 0x7FFFULL;

  void WorkerLoop(size_t tid) {
    uint64_t seen_epoch = 0;
    for (;;) {
      size_t cur_active = 0;
      bool woken = false;
      for (int spin = 0; spin < 128; ++spin) {
        const uint64_t s = state_.load(std::memory_order_acquire);
        const uint64_t ep = s >> 16;
        if (ep != seen_epoch) {
          seen_epoch = ep;
          if (s & kStopBit) return;
          cur_active = static_cast<size_t>(s & kActiveMask);
          if (tid < cur_active) {
            woken = true;
            break;
          }
        }
        CpuPause();
      }
      if (!woken) {
        std::unique_lock<std::mutex> lock(mu_);
        sleeping_.fetch_add(1, std::memory_order_seq_cst);
        bool should_stop = false;
        cv_.wait(lock, [this, tid, &seen_epoch, &cur_active, &should_stop]() {
          const uint64_t s = state_.load(std::memory_order_seq_cst);
          const uint64_t ep = s >> 16;
          if (ep == seen_epoch) return false;
          seen_epoch = ep;
          if (s & kStopBit) {
            should_stop = true;
            return true;
          }
          cur_active = static_cast<size_t>(s & kActiveMask);
          return tid < cur_active;
        });
        sleeping_.fetch_sub(1, std::memory_order_relaxed);
        if (should_stop) return;
      }
      (*task_)(tid, cur_active);
      if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(mu_);
        done_cv_.notify_one();
      }
    }
  }

  size_t num_threads_;
  uint64_t host_epoch_ = 0;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::function<void(size_t, size_t)>* task_ = nullptr;
  std::atomic<uint64_t> state_{0};
  std::atomic<size_t> remaining_{0};
  std::atomic<size_t> sleeping_{0};
  std::vector<std::thread> workers_;
};

}  // namespace jpegli

#endif  // LIB_JPEGLI_SCOPED_THREAD_POOL_H_
