#include "op_profiler.h"

#if defined(OP_PROFILE) && OP_PROFILE

#include <stdio.h>
#include <string.h>

#include "perf.h"

void OpProfiler::Reset() {
  type_count_ = 0;
  event_count_ = 0;
}

int OpProfiler::TypeIndex(const char* tag) {
  for (int i = 0; i < type_count_; ++i) {
    if (type_tag_[i] == tag || strcmp(type_tag_[i], tag) == 0) return i;
  }
  if (type_count_ >= kMaxTypes) return -1;
  type_tag_[type_count_] = tag;
  type_cycles_[type_count_] = 0;
  type_calls_[type_count_] = 0;
  return type_count_++;
}

uint32_t OpProfiler::BeginEvent(const char* tag) {
  const uint32_t handle = event_count_;
  if (handle < kMaxEvents) {
    event_tag_[handle] = tag;
    event_cycles_[handle] = 0;
  }
  ++event_count_;
  // The counter is read last, so the profiler's own cost stays outside the measurement.
  if (handle < kMaxEvents) event_start_[handle] = perf_get_mcycle64();
  return handle;
}

void OpProfiler::EndEvent(uint32_t handle) {
  const uint64_t now = perf_get_mcycle64();
  if (handle >= kMaxEvents) return;
  const uint64_t cycles = now - event_start_[handle];
  event_cycles_[handle] = cycles;
  const int t = TypeIndex(event_tag_[handle]);
  if (t >= 0) {
    type_cycles_[t] += cycles;
    type_calls_[t] += 1;
  }
}

namespace {

// newlib-nano has neither %f nor %llu: the percentage is printed in tenths, with integers.
void print_permille(uint64_t part, uint64_t total) {
  const uint32_t pm = total ? (uint32_t)((part * 1000ULL) / total) : 0;
  printf("%3u.%u%%", (unsigned)(pm / 10), (unsigned)(pm % 10));
}

}  // namespace

void OpProfiler::Print(uint64_t total_cycles, const char* const* detail_filters,
                       int detail_filter_count) const {
  printf("\n=== Op profile (%u ops, %u types) ===\n", (unsigned)event_count_,
         (unsigned)type_count_);
  if (event_count_ > kMaxEvents) {
    printf("WARNING: %u events dropped (kMaxEvents=%d)\n",
           (unsigned)(event_count_ - kMaxEvents), kMaxEvents);
  }

  // Sort by decreasing cycles (selection sort, at most 32 types).
  int order[kMaxTypes];
  for (int i = 0; i < type_count_; ++i) order[i] = i;
  for (int i = 0; i < type_count_; ++i) {
    for (int j = i + 1; j < type_count_; ++j) {
      if (type_cycles_[order[j]] > type_cycles_[order[i]]) {
        const int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }
    }
  }

  uint64_t profiled = 0;
  printf("%-20s %6s  %s\n", "op", "calls", "cycles  share");
  for (int k = 0; k < type_count_; ++k) {
    const int i = order[k];
    profiled += type_cycles_[i];
    printf("%-20s %6u  ", type_tag_[i], (unsigned)type_calls_[i]);
    perf_print_cycles(type_cycles_[i]);
    printf("  ");
    print_permille(type_cycles_[i], total_cycles);
    printf("\n");
  }
  printf("profiled total: ");
  perf_print_cycles(profiled);
  printf("  (");
  print_permille(profiled, total_cycles);
  printf(" of Invoke)\n");

  if (detail_filters == nullptr || detail_filter_count <= 0) return;
  const uint32_t n = event_count_ < (uint32_t)kMaxEvents ? event_count_ : kMaxEvents;
  printf("\n--- Detail (op index, tag, cycles) ---\n");
  for (uint32_t e = 0; e < n; ++e) {
    bool keep = false;
    for (int f = 0; f < detail_filter_count && !keep; ++f) {
      keep = strstr(event_tag_[e], detail_filters[f]) != nullptr;
    }
    if (!keep) continue;
    printf("#%u %s ", (unsigned)e, event_tag_[e]);
    perf_print_cycles(event_cycles_[e]);
    printf("\n");
  }
}

#endif  // OP_PROFILE
