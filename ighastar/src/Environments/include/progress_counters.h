// Counters an environment reports through its required progress() method.
// search(..., progress=fn) adds what progress() returns under report["env"]
// (Environments/README.md, "Search progress callback").
//
// The built-in environments count, since the planner was created:
//   succ_calls  vertices expanded (a batch of M vertices counts M)
//   successors  successors returned for them
// The counters are atomics: in a BiIGHAStar fast search one direction's
// report reads the other direction's environment while it runs.
#pragma once

#include <atomic>
#include <map>
#include <string>

struct ProgressCounters {
  std::atomic<long long> succ_calls{0};
  std::atomic<long long> successors{0};

  void count(long long vertices, long long returned) {
    succ_calls.fetch_add(vertices, std::memory_order_relaxed);
    successors.fetch_add(returned, std::memory_order_relaxed);
  }

  std::map<std::string, long long> report() const {
    return {{"succ_calls", succ_calls.load(std::memory_order_relaxed)},
            {"successors", successors.load(std::memory_order_relaxed)}};
  }
};
