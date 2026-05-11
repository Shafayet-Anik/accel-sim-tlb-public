#include "LatPC.h"

#if GPGPUSIM_ENABLE_LATPC

#include <assert.h>
#include <stdlib.h>

const char *latpc_config::mode_name() const {
  switch (m_mode) {
    case LATPC_MODEL_LATC:
      return "latc";
    case LATPC_MODEL_LATP:
      return "latp";
    case LATPC_MODEL_REGULARITY:
      return "regularity";
    case LATPC_MODEL_BASE:
    default:
      return "base";
  }
}

void latpc_config::init(const char *cfg) {
  m_enabled = false;
  m_mode = LATPC_MODEL_BASE;

  if (cfg == NULL) {
    return;
  }

  if (!strcmp(cfg, "none") || !strcmp(cfg, "off") || !strcmp(cfg, "0") ||
      !strcmp(cfg, "base") || !strcmp(cfg, "basemodel")) {
    return;
  }

  m_config_string = const_cast<char *>(cfg);

  if (!strcmp(cfg, "latc")) {
    m_enabled = true;
    m_mode = LATPC_MODEL_LATC;
    return;
  }

  if (!strcmp(cfg, "latp")) {
    m_enabled = true;
    m_mode = LATPC_MODEL_LATP;
    return;
  }

  if (!strcmp(cfg, "latpc") || !strcmp(cfg, "regularity")) {
    m_enabled = true;
    m_mode = LATPC_MODEL_REGULARITY;
    return;
  }

  fprintf(stderr,
          "Warning: invalid LatPC config '%s'. Disabling LatPC. "
          "Expected one of {base|latc|latp|latpc}\n",
          cfg);
}

LatPC::LatPC() {
  m_enabled = false;
  m_entries = 0;
  m_assoc = 1;
  m_sets = 0;
  m_pc_shift = 2;
  m_max_adjust = 0;
  m_predict_calls = 0;
  m_predict_hits = 0;
  m_updates = 0;
}

LatPC::LatPC(const latpc_config &cfg) {
  m_enabled = false;
  m_entries = 0;
  m_assoc = 1;
  m_sets = 0;
  m_pc_shift = 2;
  m_max_adjust = 0;
  m_predict_calls = 0;
  m_predict_hits = 0;
  m_updates = 0;
  configure(cfg);
}

void LatPC::configure(const latpc_config &cfg) {
  (void)cfg;
  m_enabled = false;
  m_entries = 0;
  m_assoc = 1;
  m_sets = 0;
  m_pc_shift = 2;
  m_max_adjust = 0;
  m_table.clear();
  m_predict_calls = 0;
  m_predict_hits = 0;
  m_updates = 0;
}

void LatPC::reset() {
  m_table.clear();
  m_predict_calls = 0;
  m_predict_hits = 0;
  m_updates = 0;
}

uint64_t LatPC::make_tag(uint64_t pc, uint64_t vpn) const {
  // Lightweight mixed tag from shifted PC and VPN.
  uint64_t pc_part = (pc >> m_pc_shift);
  uint64_t mix =
      (vpn * 11400714819323198485ull) ^ (pc_part * 14029467366897019727ull);
  return mix;
}

unsigned LatPC::set_index(uint64_t tag) const {
  if (m_sets == 0) {
    return 0;
  }
  return (unsigned)(tag % m_sets);
}

int LatPC::find_way(unsigned set, uint64_t tag) const {
  unsigned base = set * m_assoc;
  for (unsigned way = 0; way < m_assoc; ++way) {
    const entry_t &e = m_table[base + way];
    if (e.valid && e.tag == tag) {
      return (int)way;
    }
  }
  return -1;
}

unsigned LatPC::pick_victim(unsigned set) const {
  unsigned base = set * m_assoc;

  for (unsigned way = 0; way < m_assoc; ++way) {
    if (!m_table[base + way].valid) {
      return way;
    }
  }

  unsigned victim = 0;
  unsigned long long oldest = m_table[base].last_touch;
  for (unsigned way = 1; way < m_assoc; ++way) {
    unsigned long long ts = m_table[base + way].last_touch;
    if (ts < oldest) {
      oldest = ts;
      victim = way;
    }
  }
  return victim;
}

int LatPC::clamp_int(int value, int lo, int hi) {
  if (value < lo) {
    return lo;
  }
  if (value > hi) {
    return hi;
  }
  return value;
}

unsigned LatPC::predict_latency(uint64_t pc, uint64_t vpn,
                                unsigned baseline_latency) {
  if (!m_enabled || m_table.empty()) {
    return baseline_latency;
  }

  m_predict_calls++;

  uint64_t tag = make_tag(pc, vpn);
  unsigned set = set_index(tag);
  int way = find_way(set, tag);
  if (way < 0) {
    return baseline_latency;
  }

  m_predict_hits++;
  const entry_t &e = m_table[set * m_assoc + (unsigned)way];

  int adjusted = (int)baseline_latency + e.weight;
  if (adjusted < 1) {
    adjusted = 1;
  }
  return (unsigned)adjusted;
}

void LatPC::update(uint64_t pc, uint64_t vpn, int observed_delta,
                   unsigned long long cycle) {
  if (!m_enabled || m_table.empty()) {
    return;
  }

  m_updates++;

  uint64_t tag = make_tag(pc, vpn);
  unsigned set = set_index(tag);
  unsigned base = set * m_assoc;
  int way = find_way(set, tag);

  unsigned slot = 0;
  if (way >= 0) {
    slot = (unsigned)way;
  } else {
    slot = pick_victim(set);
    entry_t &victim = m_table[base + slot];
    victim.valid = true;
    victim.tag = tag;
    victim.weight = 0;
  }

  entry_t &e = m_table[base + slot];
  e.weight = clamp_int(e.weight + observed_delta, -m_max_adjust, m_max_adjust);
  e.last_touch = cycle;
}

void LatPC::print_stats(FILE *fp) const {
  if (fp == NULL) {
    return;
  }

  fprintf(fp, "\n--- LatPC Model Statistics ---\n");
  fprintf(fp, "  Enabled: %u\n", m_enabled ? 1u : 0u);
  fprintf(fp, "  Entries: %u\n", m_entries);
  fprintf(fp, "  Associativity: %u\n", m_assoc);
  fprintf(fp, "  Sets: %u\n", m_sets);
  fprintf(fp, "  PC Shift: %u\n", m_pc_shift);
  fprintf(fp, "  Max Adjust: %d\n", m_max_adjust);
  fprintf(fp, "  Predict Calls: %llu\n", m_predict_calls);
  fprintf(fp, "  Predict Hits: %llu\n", m_predict_hits);
  fprintf(fp, "  Updates: %llu\n", m_updates);

  double hit_rate = 0.0;
  if (m_predict_calls > 0) {
    hit_rate = (double)m_predict_hits / (double)m_predict_calls * 100.0;
  }
  fprintf(fp, "  Predict Hit Rate: %.2f%%\n", hit_rate);
}

#endif
