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

// An environment can define progress(): callable with no arguments, returning
// something pybind11 can convert (a std::map<std::string, long long>, a
// py::dict, ...). Its value is reported under "env". progress_counters.h has a
// ready-made counter, which every built-in environment uses. Without the hook
// the reports still arrive, with no "env" key, and search(..., progress=fn)
// warns (warn_if_no_env_progress), so a missing or misspelled hook is not
// silent.
template <class E, class = void> struct has_env_progress : std::false_type {};
template <class E>
struct has_env_progress<E, std::void_t<decltype(std::declval<E &>().progress())>>
    : std::bool_constant<!std::is_void_v<decltype(std::declval<E &>().progress())>> {};

template <class E> void add_env(py::dict &d, const char *key, E *env) {
  if constexpr (has_env_progress<E>::value)
    d[key] = env->progress(); // the accessor takes Python objects and STL values
}

// A Python UserWarning when E has no progress(). Python's warning filters
// apply: shown once per calling line by default, and it can be silenced or
// turned into an error (then it raises here).
template <class E> void warn_if_no_env_progress() {
  if constexpr (!has_env_progress<E>::value) {
    py::gil_scoped_acquire gil;
    if (PyErr_WarnEx(PyExc_UserWarning,
                     "IGHA*: this environment does not define progress(), so "
                     "the progress reports will not include its counters "
                     "(report[\"env\"]). Define progress() in the environment "
                     "to add them: see Environments/README.md (Search progress "
                     "callback) and Environments/include/progress_counters.h.",
                     1) < 0)
      throw py::error_already_set();
  }
}

class Timer {
public:
  // fn may be None (no reports). Call with the GIL held or not: only the
  // pointer is kept (no reference count change), and the caller keeps fn
  // alive for the whole search.
  void start(const py::object &fn, double every_s) {
    if (!(every_s >= 0)) // also refuses NaN
      throw std::invalid_argument("progress_every_s must be >= 0");
    fn_.store(fn.is_none() ? nullptr : fn.ptr());
    // Capped at ~30 years so the count of clock ticks cannot overflow.
    every_ = std::chrono::duration_cast<clock::duration>(
                 std::chrono::duration<double>(std::min(every_s, 1e9)))
                 .count();
    t0_ = clock::now();
    next_.store(t0_.time_since_epoch().count() + every_);
  }
  void stop() { fn_.store(nullptr); }
  bool on() const { return fn_.load() != nullptr; }
  double elapsed_s() const {
    return std::chrono::duration<double>(clock::now() - t0_).count();
  }
  // Cheap check in the search loop: has the interval passed? report() checks
  // again before it calls fn.
  bool due() const {
    return fn_.load() && clock::now().time_since_epoch().count() >=
                      next_.load(std::memory_order_relaxed);
  }
  // Call fn(d); fill(d) copies the search state into d. A Python exception
  // raised by fn propagates as py::error_already_set.
  // - One report at a time, in order: busy_ is held from the copy until fn
  //   returns. A report during the search gives up if another one holds it
  //   (in BiIGHAStar fast mode both threads can get here at once).
  // - The interval is counted from when fn is called: the time is checked
  //   again after the GIL is taken, which can wait on other Python threads,
  //   and the next report time is set after fill, which can take a varying
  //   time (an environment's progress()). So two calls during the search are
  //   at least every_s apart. The final report is always made.
  // - If fn raises, it is not called again: the timer forgets it before the
  //   exception leaves (busy_ still held). In BiIGHAStar fast mode the other
  //   search thread can reach a report before it sees that the search is
  //   ending. The check comes before the GIL is taken, so such a thread never
  //   waits for a GIL the joining thread holds.
  template <class Fill> void report(bool final, Fill &&fill) {
    std::unique_lock<std::mutex> lock(busy_, std::defer_lock);
    if (final)
      lock.lock();
    else if (!lock.try_lock())
      return;
    PyObject *const fn_ptr = fn_.load();
    if (!fn_ptr)
      return; // the callback raised earlier in this search
    py::gil_scoped_acquire gil; // a no-op if this thread holds it
    if (!final && clock::now().time_since_epoch().count() <
                      next_.load(std::memory_order_relaxed))
      return; // a report went out while this one waited
    py::dict d;
    fill(d);
    if (!final) // busy_ is held, so no other report runs between the check and here
      next_.store(clock::now().time_since_epoch().count() + every_,
                  std::memory_order_relaxed);
    const py::handle fn(fn_ptr);
    try {
      fn(d);
    } catch (...) {
      fn_.store(nullptr);
      throw;
    }
  }

private:
  // Borrowed: the caller's argument outlives the search. Atomic: due() reads
  // it on both search threads without busy_.
  std::atomic<PyObject *> fn_{nullptr};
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
