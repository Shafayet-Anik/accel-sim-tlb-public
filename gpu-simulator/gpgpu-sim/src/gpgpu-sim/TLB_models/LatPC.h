#ifndef LATPC_MODEL_H
#define LATPC_MODEL_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <string>
#include <vector>

#ifndef GPGPUSIM_ENABLE_LATPC
#define GPGPUSIM_ENABLE_LATPC 0
#endif

enum latpc_model_mode_t {
  LATPC_MODEL_BASE = 0,
  LATPC_MODEL_LATC,        // regularity detector + compressed MSHR only
  LATPC_MODEL_LATP,        // regularity detector + multi-fill PTW only
  LATPC_MODEL_REGULARITY,  // full LATPC: LATC + LATP
};

// Standalone LatPC configuration.
// Config format:
//   - "none"|"off"|"base"          : baseline (disabled)
//   - "latc"                       : compressed MSHR only (regularity on)
//   - "latp"                       : multi-fill PTW only (regularity on)
//   - "latpc"|"regularity"         : full LATPC (LATC + LATP)
class latpc_config {
 public:
  latpc_config() {
    m_config_string = NULL;
    m_enabled = false;
    m_mode = LATPC_MODEL_BASE;
  }

#if GPGPUSIM_ENABLE_LATPC
  void init(const char *cfg);
  const char *mode_name() const;
#else
  void init(const char *cfg) {
    m_config_string = const_cast<char *>(cfg);
    m_enabled = false;
    m_mode = LATPC_MODEL_BASE;
  }

  const char *mode_name() const { return "base"; }
#endif

  bool enabled() const { return m_enabled; }
  bool latency_predictor_enabled() const { return false; }

  // LATC: compressed MSHR entries that aggregate a regularity group.
  bool latc_enabled() const {
    return m_enabled &&
           (m_mode == LATPC_MODEL_LATC || m_mode == LATPC_MODEL_REGULARITY);
  }
  // LATP: PTW fills multiple VPNs from one walk based on regularity.
  bool latp_enabled() const {
    return m_enabled &&
           (m_mode == LATPC_MODEL_LATP || m_mode == LATPC_MODEL_REGULARITY);
  }
  // Regularity detector must run if either LATC or LATP is on.
  bool regularity_detector_enabled() const {
    return latc_enabled() || latp_enabled();
  }
  // Backward-compat alias: tied to LATC since callers use it to gate the
  // compressed-MSHR bookkeeping.
  bool regularity_mshr_enabled() const { return latc_enabled(); }

  latpc_model_mode_t mode() const { return m_mode; }

  char *m_config_string;

 private:
  bool m_enabled;
  latpc_model_mode_t m_mode;
};

class LatPC {
 public:
#if GPGPUSIM_ENABLE_LATPC
  LatPC();
  explicit LatPC(const latpc_config &cfg);

  void configure(const latpc_config &cfg);
  void reset();

  bool enabled() const { return m_enabled; }

  // Predict adjusted latency from a baseline latency.
  // If disabled, returns baseline_latency unchanged.
  unsigned predict_latency(uint64_t pc, uint64_t vpn, unsigned baseline_latency);

  // Online training update.
  // observed_delta > 0 means actual latency was above baseline.
  // observed_delta < 0 means actual latency was below baseline.
  void update(uint64_t pc, uint64_t vpn, int observed_delta,
              unsigned long long cycle);

  void print_stats(FILE *fp) const;
#else
  LatPC()
      : m_enabled(false),
        m_entries(0),
        m_assoc(1),
        m_sets(0),
        m_pc_shift(2),
        m_max_adjust(0),
        m_predict_calls(0),
        m_predict_hits(0),
        m_updates(0) {}

  explicit LatPC(const latpc_config &cfg) : LatPC() { configure(cfg); }

  void configure(const latpc_config &cfg) {
    m_enabled = cfg.latency_predictor_enabled();
    (void)cfg;
  }

  void reset() {}

  bool enabled() const { return false; }

  unsigned predict_latency(uint64_t, uint64_t, unsigned baseline_latency) {
    return baseline_latency;
  }

  void update(uint64_t, uint64_t, int, unsigned long long) {}

  void print_stats(FILE *) const {}
#endif

 private:
  struct entry_t {
    bool valid;
    uint64_t tag;
    int weight;
    unsigned long long last_touch;
  };

  uint64_t make_tag(uint64_t pc, uint64_t vpn) const;
  unsigned set_index(uint64_t tag) const;
  int find_way(unsigned set, uint64_t tag) const;
  unsigned pick_victim(unsigned set) const;
  static int clamp_int(int value, int lo, int hi);

  bool m_enabled;
  unsigned m_entries;
  unsigned m_assoc;
  unsigned m_sets;
  unsigned m_pc_shift;
  int m_max_adjust;

  std::vector<entry_t> m_table;

  // Basic stats
  unsigned long long m_predict_calls;
  unsigned long long m_predict_hits;
  unsigned long long m_updates;
};

#endif  // LATPC_MODEL_H
