// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#ifndef LIB_JPEGLI_SCOPED_THREAD_POOL_H_
#define LIB_JPEGLI_SCOPED_THREAD_POOL_H_

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace jpegli {

// Lightweight scoped thread pool that reuses a fixed set of worker threads
// across multiple parallel sections and joins cleanly on destruction.
class ScopedThreadPool {
 public:
  explicit ScopedThreadPool(size_t num_threads)
      : num_threads_(std::max<size_t>(1, num_threads)) {
    if (num_threads_ > 1) {
      workers_.reserve(num_threads_ - 1);
      for (size_t tid = 1; tid < num_threads_; ++tid) {
        workers_.emplace_back([this, tid]() { WorkerLoop(tid); });
      }
    }
  }

  ~ScopedThreadPool() {
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
        ++epoch_;
      }
      cv_.notify_all();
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
    if (num_threads_ <= 1) {
      fn(0, 1);
      return;
    }
    std::function<void(size_t, size_t)> task(std::forward<Fn>(fn));
    {
      std::lock_guard<std::mutex> lock(mu_);
      task_ = &task;
      remaining_ = num_threads_ - 1;
      ++epoch_;
    }
    cv_.notify_all();
    task(0, num_threads_);
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this]() { return remaining_ == 0; });
    task_ = nullptr;
  }

 private:
  void WorkerLoop(size_t tid) {
    uint64_t seen_epoch = 0;
    for (;;) {
      std::function<void(size_t, size_t)>* cur_task = nullptr;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this, seen_epoch]() { return epoch_ != seen_epoch; });
        seen_epoch = epoch_;
        if (stop_) return;
        cur_task = task_;
      }
      (*cur_task)(tid, num_threads_);
      bool last = false;
      {
        std::lock_guard<std::mutex> lock(mu_);
        last = (--remaining_ == 0);
      }
      if (last) {
        done_cv_.notify_one();
      }
    }
  }

  size_t num_threads_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::function<void(size_t, size_t)>* task_ = nullptr;
  uint64_t epoch_ = 0;
  size_t remaining_ = 0;
  bool stop_ = false;
  std::vector<std::thread> workers_;
};

}  // namespace jpegli

#endif  // LIB_JPEGLI_SCOPED_THREAD_POOL_H_
