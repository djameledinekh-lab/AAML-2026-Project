#ifndef PLATFORM_SW_PROJECT_OP_PROFILER_H_
#define PLATFORM_SW_PROJECT_OP_PROFILER_H_

// Profil par opérateur : TFLM appelle BeginEvent/EndEvent autour de chaque
// opérateur quand un profileur est passé au MicroInterpreter.
// Activé seulement avec -DOP_PROFILE=1 (APP_DEFINES dans project.mk).

#if defined(OP_PROFILE) && OP_PROFILE

#include <stdint.h>

#include "tensorflow/lite/micro/micro_profiler_interface.h"

class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  static constexpr int kMaxTypes = 32;
  static constexpr int kMaxEvents = 1024;

  void Reset();
  uint32_t BeginEvent(const char* tag) override;
  void EndEvent(uint32_t event_handle) override;

  // Résumé par type d'opérateur, puis détail des instances dont le tag
  // contient detail_filter (ex. "FULLY_CONNECTED"). nullptr : pas de détail.
  void Print(uint64_t total_cycles, const char* const* detail_filters,
             int detail_filter_count) const;

 private:
  int TypeIndex(const char* tag);

  const char* type_tag_[kMaxTypes];
  uint64_t type_cycles_[kMaxTypes];
  uint32_t type_calls_[kMaxTypes];
  int type_count_ = 0;

  const char* event_tag_[kMaxEvents];
  uint64_t event_start_[kMaxEvents];
  uint64_t event_cycles_[kMaxEvents];
  uint32_t event_count_ = 0;
};

#endif  // OP_PROFILE
#endif  // PLATFORM_SW_PROJECT_OP_PROFILER_H_
