// Optional search progress callback: search(..., progress=fn, progress_every_s).
//
// The callback only observes. It receives a dict copied from the search state
// and its return value is ignored, so it cannot change the search. It runs on
// the search thread: a slow callback slows the search.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <pybind11/pybind11.h>

namespace progress {

namespace py = pybind11;
using clock = std::chrono::steady_clock;

// An environment may define progress() returning anything pybind11 can cast
// (a py::dict, a std::map<std::string, double>, ...). Its value is reported
// under "env". Environments without it report nothing extra.
template <class E, class = void> struct has_env_progress : std::false_type {};
template <class E>
struct has_env_progress<E, std::void_t<decltype(std::declval<E &>().progress())>>
    : std::true_type {};

template <class E> void add_env(py::dict &d, const char *key, E *env) {
  if constexpr (has_env_progress<E>::value)
    d[key] = env->progress(); // the accessor takes Python objects and STL values
}

class Timer {
public:
  // fn may be None (no reports). Call with the GIL held or not: only the
  // pointer is kept (no reference count change), and the caller keeps fn
  // alive for the whole search.
  void start(const py::object &fn, double every_s) {
    if (!(every_s >= 0)) // also refuses NaN
      throw std::invalid_argument("progress_every_s must be >= 0");
    fn_ = fn.is_none() ? nullptr : fn.ptr();
    // Capped at ~30 years so the count of clock ticks cannot overflow.
    every_ = std::chrono::duration_cast<clock::duration>(
                 std::chrono::duration<double>(std::min(every_s, 1e9)))
                 .count();
    t0_ = clock::now();
    next_.store(t0_.time_since_epoch().count() + every_);
  }
  void stop() { fn_ = nullptr; }
  bool on() const { return fn_ != nullptr; }
  double elapsed_s() const {
    return std::chrono::duration<double>(clock::now() - t0_).count();
  }
  // True once per interval, for exactly one caller, also when two search
  // threads ask at the same time.
  bool due() {
    if (!fn_)
      return false;
    const auto now = clock::now().time_since_epoch().count();
    auto next = next_.load();
    while (now >= next) {
      if (next_.compare_exchange_weak(next, now + every_))
        return true;
    }
    return false;
  }
  // Taken before a report copies the search state and held until fn returns,
  // so reports are delivered one at a time and in the order they were taken.
  // wait=false (a report during the search) gives up if another report is in
  // flight: that report is simply skipped.
  std::unique_lock<std::mutex> claim(bool wait) {
    std::unique_lock<std::mutex> lock(busy_, std::defer_lock);
    if (wait)
      lock.lock();
    else
      lock.try_lock();
    return lock;
  }
  // Call fn(d) with the GIL held; fill(d) builds the dict. A Python exception
  // raised by fn propagates as py::error_already_set.
  template <class Fill> void report(Fill &&fill) {
    py::gil_scoped_acquire gil; // a no-op if this thread holds it
    py::dict d;
    fill(d);
    const py::handle fn(fn_);
    fn(d);
  }

private:
  PyObject *fn_ = nullptr; // borrowed: the caller's argument outlives the search
  clock::rep every_ = 0;
  clock::time_point t0_;
  std::atomic<clock::rep> next_{0};
  std::mutex busy_;
};

// Clears the timer when search_adapter returns or throws, so a later search
// never calls a callback that no longer exists.
struct Scope {
  Timer &timer;
  ~Scope() { timer.stop(); }
};

} // namespace progress
