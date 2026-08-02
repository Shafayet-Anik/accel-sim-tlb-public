// Copyright (c) 2025, Accel-Sim Project
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
// this
//    list of conditions and the following disclaimer;
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution;
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "gpu-tlb.h"
#include <errno.h>
#include <assert.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <string.h>
#include "shader.h"

namespace {
std::vector<tlb_tag_array *> g_trace_owner_tlbs;
bool g_trace_owner_atexit_registered = false;
void close_all_tlb_traces_at_exit() {
  for (size_t i = 0; i < g_trace_owner_tlbs.size(); ++i) {
    if (g_trace_owner_tlbs[i]) {
      g_trace_owner_tlbs[i]->close_trace_files();
    }
  }
}

void register_trace_owner_tlb(tlb_tag_array *tlb) {
  if (!g_trace_owner_atexit_registered) {
    std::atexit(close_all_tlb_traces_at_exit);
    g_trace_owner_atexit_registered = true;
  }
  g_trace_owner_tlbs.push_back(tlb);
}

void unregister_trace_owner_tlb(tlb_tag_array *tlb) {
  g_trace_owner_tlbs.erase(
      std::remove(g_trace_owner_tlbs.begin(), g_trace_owner_tlbs.end(), tlb),
      g_trace_owner_tlbs.end());
}

bool latp_walk_enabled(const latpc_regularity_info &info) {
  return info.valid && info.compressible && info.stride != 0 &&
         info.valid_mask != 0;
}

new_addr_type latp_group_vpn(new_addr_type base_vpn, int stride,
                             unsigned index) {
  new_addr_type high_bits = base_vpn & ~0x1ffull;
  int low_bits = (int)(base_vpn & 0x1ffull);
  int stepped = (low_bits + stride * (int)index) & 0x1ff;
  return high_bits | (new_addr_type)stepped;
}

std::vector<new_addr_type> build_latp_fill_vpns(
    new_addr_type demand_vpn, const latpc_regularity_info &info) {
  std::vector<new_addr_type> fill_vpns;
  fill_vpns.push_back(demand_vpn);

  if (!latp_walk_enabled(info)) {
    return fill_vpns;
  }

  for (unsigned index = 0; index < 32; ++index) {
    if ((info.valid_mask & (1u << index)) == 0) {
      continue;
    }

    new_addr_type candidate = latp_group_vpn(info.base_vpn, info.stride, index);
    bool seen = false;
    for (size_t i = 0; i < fill_vpns.size(); ++i) {
      if (fill_vpns[i] == candidate) {
        seen = true;
        break;
      }
    }
    if (!seen) {
      fill_vpns.push_back(candidate);
    }
  }

  return fill_vpns;
}

completed_page_walk make_completed_page_walk(
    new_addr_type walk_vpn, const std::vector<new_addr_type> &fill_vpns,
    const latpc_regularity_info &latp_info) {
  completed_page_walk completed;
  completed.walk_vpn = walk_vpn;
  completed.fill_vpns = fill_vpns;
  completed.latp_info = latp_info;
  if (completed.fill_vpns.empty()) {
    completed.fill_vpns.push_back(walk_vpn);
  }
  return completed;
}

std::string join_vpns_hex(const std::vector<new_addr_type> &vpns) {
  std::ostringstream oss;
  for (size_t i = 0; i < vpns.size(); ++i) {
    if (i) oss << "|";
    oss << "0x" << std::hex << (unsigned long long)vpns[i] << std::dec;
  }
  return oss.str();
}

std::string join_pt_slots(const std::vector<new_addr_type> &vpns) {
  std::ostringstream oss;
  for (size_t i = 0; i < vpns.size(); ++i) {
    if (i) oss << "|";
    oss << (unsigned)(vpns[i] & 0x1ffull);
  }
  return oss.str();
}

std::string path_basename(const std::string &path) {
  size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) return path;
  return path.substr(slash + 1);
}
}  // namespace

// Helper function to convert status to string
const char *tlb_request_status_str(enum tlb_request_status status) {
  static const char *tlb_request_status_str[] = {
      "TLB_HIT", "TLB_MISS", "TLB_MISS_PENDING", "TLB_RESERVATION_FAIL",
      "TLB_PORT_BUSY", "TLB_PAGE_WALK_QUEUE_FULL", "TLB_READY", "TLB_PENDING"};

  assert(status < NUM_TLB_REQUEST_STATUS);
  return tlb_request_status_str[status];
}

static const unsigned k_mshr_sample_interval = 100;  // S: reduced from 1000 for burstness resolution

// Classification view for trace analysis:
// - TLB_MISS_PENDING is still a miss classification, while pending is state.
static const char *tlb_trace_classification_str(enum tlb_request_status status) {
  switch (status) {
    case TLB_HIT:
      return "TLB_HIT";
    case TLB_MISS:
    case TLB_MISS_PENDING:
      return "TLB_MISS";
    default:
      return tlb_request_status_str(status);
  }
}

// Runtime state view for trace analysis.
static const char *tlb_trace_state_str(enum tlb_request_status status) {
  if (status == TLB_HIT) return "TLB_READY";
  return tlb_request_status_str(status);
}

// Helper function to convert page size to string
const char *page_size_str(page_size_t ps) {
  switch (ps) {
    case PAGE_4KB: return "4KB";
    case PAGE_2MB: return "2MB";
    case PAGE_1GB: return "1GB";
    default: return "UNKNOWN";
  }
}

// Helper function to get page size information
page_size_info get_page_size_info(page_size_t ps) {
  page_size_info info;
  info.type = ps;

  switch (ps) {
    case PAGE_4KB:
      info.size_KB = 4;
      info.size_bytes = 4096;
      info.offset_bits = 12;
      info.offset_mask = 0xFFF;
      info.name = "4KB";
      break;
    case PAGE_2MB:
      info.size_KB = 2048;
      info.size_bytes = 2097152;
      info.offset_bits = 21;
      info.offset_mask = 0x1FFFFF;
      info.name = "2MB";
      break;
    case PAGE_1GB:
      info.size_KB = 1048576;
      info.size_bytes = 1073741824;
      info.offset_bits = 30;
      info.offset_mask = 0x3FFFFFFF;
      info.name = "1GB";
      break;
    default:
      info.size_KB = 4;
      info.size_bytes = 4096;
      info.offset_bits = 12;
      info.offset_mask = 0xFFF;
      info.name = "UNKNOWN";
      break;
  }

  return info;
}

// ============================================================================
// tlb_config implementation
// ============================================================================

void tlb_config::init(char *config) {
  if (config == NULL || !strcmp(config, "none")) {
    m_disabled = true;
    return;
  }

  m_config_string = config;

  // Parse configuration string
  // Format: <entries>:<page_size_KB>:<lookup_latency>:<miss_penalty>[:<mshr_entries>:<mshr_max_merge>[:<associativity>[:<num_ports>[:<sample_interval>]]]]
  // Example: "64:4:1:100" (no MSHR, fully assoc)
  //          "64:4:1:100:16:4" (with MSHR, fully assoc)
  //          "1024:4:5:80:128:8:16" (with MSHR, 16-way set-assoc)
  //          "1024:4:5:80:128:8:16:16" (with MSHR, 16-way set-assoc, 16 ports)
  //          "1024:4:5:80:128:8:16:16:1000" (above + temporal sampling every 1000 cycles)
  int ntok = sscanf(config, "%u:%u:%u:%u:%u:%u:%u:%u:%u", &m_num_entries, &m_page_size_KB,
                    &m_lookup_latency, &m_miss_penalty, &m_mshr_entries, &m_mshr_max_merge,
                    &m_num_ways, &m_num_ports, &m_miss_sample_interval);

  if (ntok == 4) {
    // Backward compatibility: no MSHR, fully associative
    m_mshr_enabled = false;
    m_mshr_entries = 0;
    m_mshr_max_merge = 0;
    m_num_ways = m_num_entries;
    m_num_sets = 1;
    m_fully_associative = true;
  } else if (ntok == 6) {
    // MSHR enabled, fully associative (backward compatible)
    m_mshr_enabled = true;
    if (m_mshr_entries == 0 || m_mshr_max_merge == 0) {
      fprintf(stderr, "Error: MSHR entries and max_merge must be > 0\n");
      exit_parse_error();
    }
    m_num_ways = m_num_entries;
    m_num_sets = 1;
    m_fully_associative = true;
  } else if (ntok == 7) {
    // MSHR enabled, set-associative
    m_mshr_enabled = true;
    if (m_mshr_entries == 0 || m_mshr_max_merge == 0) {
      fprintf(stderr, "Error: MSHR entries and max_merge must be > 0\n");
      exit_parse_error();
    }

    // Validate set-associative parameters
    if (m_num_ways == 0) {
      fprintf(stderr, "Error: Associativity (num_ways) must be > 0\n");
      exit_parse_error();
    }
    if (m_num_entries % m_num_ways != 0) {
      fprintf(stderr, "Error: num_entries (%u) must be divisible by associativity (%u)\n",
              m_num_entries, m_num_ways);
      exit_parse_error();
    }

    m_num_sets = m_num_entries / m_num_ways;
    m_fully_associative = (m_num_sets == 1);
    // Default: unlimited ports (no contention modeling)
    m_port_modeling_enabled = false;
  } else if (ntok == 8) {
    // MSHR enabled, set-associative, with port modeling
    m_mshr_enabled = true;
    if (m_mshr_entries == 0 || m_mshr_max_merge == 0) {
      fprintf(stderr, "Error: MSHR entries and max_merge must be > 0\n");
      exit_parse_error();
    }

    // Validate set-associative parameters
    if (m_num_ways == 0) {
      fprintf(stderr, "Error: Associativity (num_ways) must be > 0\n");
      exit_parse_error();
    }
    if (m_num_entries % m_num_ways != 0) {
      fprintf(stderr, "Error: num_entries (%u) must be divisible by associativity (%u)\n",
              m_num_entries, m_num_ways);
      exit_parse_error();
    }

    m_num_sets = m_num_entries / m_num_ways;
    m_fully_associative = (m_num_sets == 1);

    // Validate and enable port modeling
    if (m_num_ports == 0) {
      fprintf(stderr, "Error: Number of ports must be > 0\n");
      exit_parse_error();
    }
    m_port_modeling_enabled = true;
    m_port_latency = 1;  // Port occupied for 1 cycle per access
  } else if (ntok == 9) {
    // MSHR enabled, set-associative, with port modeling and temporal sampling interval
    m_mshr_enabled = true;
    if (m_mshr_entries == 0 || m_mshr_max_merge == 0) {
      fprintf(stderr, "Error: MSHR entries and max_merge must be > 0\n");
      exit_parse_error();
    }
    if (m_num_ways == 0) {
      fprintf(stderr, "Error: Associativity (num_ways) must be > 0\n");
      exit_parse_error();
    }
    if (m_num_entries % m_num_ways != 0) {
      fprintf(stderr, "Error: num_entries (%u) must be divisible by associativity (%u)\n",
              m_num_entries, m_num_ways);
      exit_parse_error();
    }
    m_num_sets = m_num_entries / m_num_ways;
    m_fully_associative = (m_num_sets == 1);
    if (m_num_ports == 0) {
      fprintf(stderr, "Error: Number of ports must be > 0\n");
      exit_parse_error();
    }
    m_port_modeling_enabled = true;
    m_port_latency = 1;
    if (m_miss_sample_interval == 0) {
      fprintf(stderr, "Error: miss_sample_interval must be > 0\n");
      exit_parse_error();
    }
  } else {
    fprintf(stderr,
            "Error: Invalid TLB configuration string '%s'\n"
            "Expected format: "
            "<entries>:<page_size_KB>:<lookup_latency>:<miss_penalty>[:<mshr_entries>:<mshr_max_merge>[:<associativity>[:<num_ports>[:<sample_interval>]]]]\n"
            "Example: 64:4:1:100 (fully assoc, no MSHR)\n"
            "         64:4:1:100:16:4 (fully assoc, with MSHR)\n"
            "         1024:4:5:80:128:8:16 (16-way set-assoc, with MSHR)\n"
            "         1024:4:5:80:128:8:16:16 (16-way set-assoc, with MSHR, 16 ports)\n"
            "         1024:4:5:80:128:8:16:16:1000 (above + temporal sampling every 1000 cycles)\n",
            config);
    exit_parse_error();
  }

  // Validate parameters
  if (m_num_entries == 0) {
    fprintf(stderr, "Error: TLB number of entries must be > 0\n");
    exit_parse_error();
  }

  if (m_page_size_KB == 0) {
    fprintf(stderr, "Error: TLB page size must be > 0 KB\n");
    exit_parse_error();
  }

  // Calculate page size in bytes
  m_page_size_bytes = m_page_size_KB * 1024;

  // Determine page size type and calculate offset bits/mask
  if (m_page_size_KB == 4) {
    m_page_size_type = PAGE_4KB;
    m_page_offset_bits = 12;
    m_page_offset_mask = 0xFFF;
  } else if (m_page_size_KB == 2048) {  // 2MB = 2048 KB
    m_page_size_type = PAGE_2MB;
    m_page_offset_bits = 21;
    m_page_offset_mask = 0x1FFFFF;
  } else if (m_page_size_KB == 1048576) {  // 1GB = 1048576 KB
    m_page_size_type = PAGE_1GB;
    m_page_offset_bits = 30;
    m_page_offset_mask = 0x3FFFFFFF;
  } else {
    fprintf(stderr, "Error: Unsupported page size %u KB\n", m_page_size_KB);
    fprintf(stderr, "Supported sizes: 4 KB, 2048 KB (2MB), 1048576 KB (1GB)\n");
    exit_parse_error();
  }

  // Default to LRU replacement
  m_replacement_policy = TLB_LRU;

  m_valid = true;
  m_disabled = false;  // Explicitly mark as enabled

  // Print configuration
  printf("TLB Config: %u entries, %s pages (%u bytes), %u cycle lookup, "
         "%u cycle miss penalty\n",
         m_num_entries, page_size_str(m_page_size_type), m_page_size_bytes,
         m_lookup_latency, m_miss_penalty);
}

void tlb_config::exit_parse_error() {
  fprintf(stderr, "TLB configuration parse error\n");
  exit(1);
}

// ============================================================================
// page_walk_config implementation
// ============================================================================

void page_walk_config::init(const char *config_str) {
  if (config_str == NULL || !strcmp(config_str, "none")) {
    m_enabled = false;
    return;
  }

  // Parse configuration string
  // Format (basic): <num_levels>:<L0_latency>:<L1_latency>:<L2_latency>:<L3_latency>:<pwc_enabled>:<pwc_size>
  // Format (parallel): <num_levels>:<L0_lat>:<L1_lat>:<L2_lat>:<L3_lat>:<pwc_en>:<pwc_size>:<walkers>:<queue_size>:<mem_ports>
  // Format (multi-level PWC): <num_levels>:<L0_lat>:<L1_lat>:<L2_lat>:<L3_lat>:<pwc_en>:<pwc_size>:<walkers>:<queue_size>:<mem_ports>:<pwc_l1>:<pwc_l2>:<pwc_l3>
  // Example (basic): "4:20:20:20:20:1:32"
  // Example (parallel): "4:20:20:20:20:1:32:16:128:16"
  // Example (multi-level PWC): "4:20:20:20:20:1:32:16:128:16:16:16:16"
  unsigned pwc_enabled_int = 0;
  int ntok = sscanf(config_str, "%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u",
                    &m_num_levels,
                    &m_level_latency[0], &m_level_latency[1],
                    &m_level_latency[2], &m_level_latency[3],
                    &pwc_enabled_int,
                    &m_pwc_size,
                    &m_num_walkers,
                    &m_page_walk_queue_size,
                    &m_memory_ports,
                    &m_pwc_l1_size,
                    &m_pwc_l2_size,
                    &m_pwc_l3_size,
                    &m_pwc_latency); // Parse new parameter

  if (ntok == 7) {
    // Basic configuration (backward compatible)
    m_parallel_walkers_enabled = false;
    m_pwc_multilevel = false;
    m_num_walkers = 1;
    m_page_walk_queue_size = 16;
    m_memory_ports = 16;
  } else if (ntok == 10) {
    // Parallel walker configuration (single-level PWC)
    m_parallel_walkers_enabled = true;
    m_pwc_multilevel = false;
  } else if (ntok == 13) {
    // Parallel walker configuration with multi-level PWC
    m_parallel_walkers_enabled = true;
    m_pwc_multilevel = true;
  } else if (ntok == 14) {
    // Parallel walker config with multi-level PWC and PWC latency
    m_parallel_walkers_enabled = true;
    m_pwc_multilevel = true;
  } else {
    fprintf(stderr,
            "Error: Invalid page walk configuration string '%s'\n"
            "Expected format (basic): "
            "<num_levels>:<L0_lat>:<L1_lat>:<L2_lat>:<L3_lat>:<pwc_en>:<pwc_size>\n"
            "Expected format (parallel): "
            "<num_levels>:<L0_lat>:<L1_lat>:<L2_lat>:<L3_lat>:<pwc_en>:<pwc_size>:<walkers>:<queue_size>:<mem_ports>\n"
            "Expected format (multi-level PWC): "
            "<num_levels>:<L0_lat>:<L1_lat>:<L2_lat>:<L3_lat>:<pwc_en>:<pwc_size>:<walkers>:<queue_size>:<mem_ports>:<pwc_l1>:<pwc_l2>:<pwc_l3>\n"
            "Expected format (PWC Latency): "
            "<num_levels>...:<pwc_l3>:<pwc_lat>\n",
            config_str);
    exit(1);
  }

  // Validate parameters
  if (m_num_levels == 0 || m_num_levels > 4) {
    fprintf(stderr, "Error: Number of page table levels must be 1-4\n");
    exit(1);
  }

  m_pwc_enabled = (pwc_enabled_int != 0);
  m_enabled = true;

  if (m_parallel_walkers_enabled) {
    if (m_pwc_multilevel) {
      printf(
          "Page Walk Config: %u levels, latencies [%u, %u, %u, %u], Multi-Level PWC "
          "(L1=%u, L2=%u, L3=%u), Parallel Walkers %u (queue %u, mem ports %u)\n",
          m_num_levels, m_level_latency[0], m_level_latency[1], m_level_latency[2],
          m_level_latency[3], m_pwc_l1_size, m_pwc_l2_size, m_pwc_l3_size,
          m_num_walkers, m_page_walk_queue_size, m_memory_ports);
    } else {
      printf(
          "Page Walk Config: %u levels, latencies [%u, %u, %u, %u], PWC %s (%u "
          "entries), Parallel Walkers %u (queue %u, mem ports %u)\n",
          m_num_levels, m_level_latency[0], m_level_latency[1], m_level_latency[2],
          m_level_latency[3], m_pwc_enabled ? "enabled" : "disabled", m_pwc_size,
          m_num_walkers, m_page_walk_queue_size, m_memory_ports);
    }
  } else {
    printf(
        "Page Walk Config: %u levels, latencies [%u, %u, %u, %u], PWC %s (%u "
        "entries)\n",
        m_num_levels, m_level_latency[0], m_level_latency[1], m_level_latency[2],
        m_level_latency[3], m_pwc_enabled ? "enabled" : "disabled", m_pwc_size);
  }
}

// ============================================================================
// page_walk_queue implementation
// ============================================================================

page_walk_queue::page_walk_queue(unsigned max_size)
    : m_max_size(max_size) {
  m_enqueued_count = 0;
  m_dequeued_count = 0;
  m_queue_full_stalls = 0;
}

void page_walk_queue::enqueue(const page_walk_request &req) {
  if (full()) {
    m_queue_full_stalls++;
    printf("ERROR: page_walk_queue::enqueue() called when queue is full!\n");
    assert(0);  // Should check full() before calling enqueue()
  }

  m_queue.push_back(req);
  m_enqueued_count++;
}

page_walk_request page_walk_queue::dequeue() {
  if (empty()) {
    printf("ERROR: page_walk_queue::dequeue() called when queue is empty!\n");
    assert(0);  // Should check empty() before calling dequeue()
  }

  page_walk_request req = m_queue.front();
  m_queue.pop_front();
  m_dequeued_count++;
  return req;
}

// ============================================================================
// memory_port_arbiter implementation
// ============================================================================

memory_port_arbiter::memory_port_arbiter(unsigned num_ports)
    : m_num_ports(num_ports), m_occupied_ports(0), m_port_conflicts(0) {
  // Simple counter-based arbiter
}

bool memory_port_arbiter::reserve_port() {
  if (m_occupied_ports >= m_num_ports) {
    m_port_conflicts++;
    return false;  // All ports busy
  }
  m_occupied_ports++;
  return true;
}

void memory_port_arbiter::release_port() {
  assert(m_occupied_ports > 0);
  m_occupied_ports--;
}

bool memory_port_arbiter::port_available() const {
  return m_occupied_ports < m_num_ports;
}

unsigned memory_port_arbiter::get_free_ports() const {
  return m_num_ports - m_occupied_ports;
}

// ============================================================================
// page_walk_tracker implementation
// ============================================================================

void page_walk_tracker::init(const page_walk_config &config) {
  m_pwc_enabled = config.is_pwc_enabled();
  m_pwc_size = config.get_pwc_size();
  m_pwc_latency = config.get_pwc_latency();

  if (m_pwc_enabled) {
    // Check if multi-level PWC is enabled
    if (config.is_pwc_multilevel()) {
      // Initialize per-level PWC caches
      m_pwc_l1.resize(config.get_pwc_l1_size());
      m_pwc_l2.resize(config.get_pwc_l2_size());
      m_pwc_l3.resize(config.get_pwc_l3_size());

      for (unsigned i = 0; i < m_pwc_l1.size(); i++) {
        m_pwc_l1[i].m_valid = false;
        m_pwc_l1[i].m_level = 0;  // PML4 level
      }
      for (unsigned i = 0; i < m_pwc_l2.size(); i++) {
        m_pwc_l2[i].m_valid = false;
        m_pwc_l2[i].m_level = 1;  // PDPT level
      }
      for (unsigned i = 0; i < m_pwc_l3.size(); i++) {
        m_pwc_l3[i].m_valid = false;
        m_pwc_l3[i].m_level = 2;  // PD level
      }

      printf("Multi-level PWC: L1=%u, L2=%u, L3=%u entries\n",
             config.get_pwc_l1_size(), config.get_pwc_l2_size(),
             config.get_pwc_l3_size());
    } else {
      // Single-level PWC (legacy mode)
      m_pwc_entries.resize(m_pwc_size);
      for (unsigned i = 0; i < m_pwc_size; i++) {
        m_pwc_entries[i].m_valid = false;
      }
    }
  }

  // Initialize parallel walker infrastructure
  m_parallel_mode_enabled = config.is_parallel_walkers_enabled();
  if (m_parallel_mode_enabled) {
    m_num_walkers = config.get_num_walkers();
    m_walk_queue = new page_walk_queue(config.get_page_walk_queue_size());
    m_memory_arbiter = new memory_port_arbiter(config.get_memory_ports());

    // Initialize walker slots
    m_walker_slots.resize(m_num_walkers);
    for (unsigned i = 0; i < m_num_walkers; i++) {
      m_walker_slots[i].walker_id = i;
      m_walker_slots[i].active = false;
    }

    printf("Parallel Page Walkers: %u walkers, queue size %u, memory ports %u\n",
           m_num_walkers, config.get_page_walk_queue_size(),
           config.get_memory_ports());
  }

  // Initialize statistics
  m_pwc_hits = 0;
  m_pwc_misses = 0;
  m_parallel_walks_initiated = 0;
  m_parallel_walks_completed = 0;
  m_walker_utilization_cycles = 0;
  m_total_walks_initiated = 0;
  m_total_walks_completed = 0;
  m_total_walk_levels_requested = 0;
  m_page_faults_4kb = 0;
  m_page_faults_2mb = 0;
  m_resident_vpn_4kb.clear();
  m_resident_vpn_2mb.clear();

  // Initialize new stats
  m_total_queue_latency = 0;
  m_total_concurrent_walkers = 0;
  m_max_queue_depth = 0;
  m_total_walk_service_time = 0;

  // Initialize multi-level PWC statistics
  m_pwc_l1_hits = 0;
  m_pwc_l1_misses = 0;
  m_pwc_l2_hits = 0;
  m_pwc_l2_misses = 0;
  m_pwc_l3_hits = 0;
  m_pwc_l3_misses = 0;

  for (unsigned i = 0; i < 4; i++) {
    m_level_accesses[i] = 0;
    m_level_latency[i] = config.get_level_latency(i);
  }
}

void page_walk_tracker::set_page_fault_latencies(unsigned latency_4kb,
                                                 unsigned latency_2mb) {
  m_page_fault_latency_4kb = latency_4kb;
  m_page_fault_latency_2mb = latency_2mb;
}

void page_walk_tracker::initiate_walk(new_addr_type vpn, mem_fetch *mf,
                                      unsigned long long start_cycle,
                                      unsigned latency) {
  assert(m_pending_walks.find(vpn) == m_pending_walks.end());

  pending_walk pw;
  pw.vpn = vpn;
  pw.start_cycle = start_cycle;
  pw.completion_cycle = start_cycle + latency;
  pw.waiting_requests.push_back(mf);
  pw.is_multilevel = false;  // Single-level walk
  pw.page_fault_latency = 0;
  pw.page_fault_complete_cycle = 0;

  m_pending_walks[vpn] = pw;
  m_total_walks_initiated++;
  m_total_walk_levels_requested += 1;
}

void page_walk_tracker::add_pending_request(new_addr_type vpn, mem_fetch *mf) {
  assert(m_pending_walks.find(vpn) != m_pending_walks.end());
  m_pending_walks[vpn].waiting_requests.push_back(mf);
}

void page_walk_tracker::initiate_multilevel_walk(
    new_addr_type vpn, mem_fetch *mf, unsigned long long start_cycle,
    const page_walk_config &config, page_size_t page_size,
    unsigned latpc_extra_latency, const latpc_regularity_info &latp_info) {
  assert(m_pending_walks.find(vpn) == m_pending_walks.end());

  pending_walk pw;
  pw.vpn = vpn;
  pw.start_cycle = start_cycle;
  pw.waiting_requests.push_back(mf);
  pw.is_multilevel = true;
  pw.page_size = page_size;
  pw.page_fault_latency =
      get_page_fault_latency(vpn, page_size) + latpc_extra_latency;
  pw.page_fault_complete_cycle = 0;
  pw.latp_fill_vpns = build_latp_fill_vpns(vpn, latp_info);
  pw.latp_info = latp_info;

  // Initialize multi-level walk state
  // x86-64 page table walk depth depends on page size:
  //   4KB pages: 4 levels (PML4 → PDPT → PD → PT)
  //   2MB pages: 3 levels (PML4 → PDPT → PD, stops at PD)
  //   1GB pages: 2 levels (PML4 → PDPT, stops at PDPT)
  if (page_size == PAGE_2MB) {
    pw.total_levels = 3;
  } else if (page_size == PAGE_1GB) {
    pw.total_levels = 2;
  } else {
    pw.total_levels = 4;  // Default for 4KB pages
  }

  pw.current_level = 0;
  pw.levels_remaining = pw.total_levels;

  // Copy latencies for each level
  for (unsigned i = 0; i < 4; i++) {
    pw.level_latency[i] = config.get_level_latency(i);
  }

  // Start with first level (PML4 for x86-64)
  // Check PWC for first level
  bool pwc_hit = false;
  if (m_pwc_enabled) {
    pwc_hit = pwc_lookup(vpn, 0);
  }

  if (pwc_hit) {
    // PWC hit for this level - skip it
    pw.current_level = 1;
    pw.levels_remaining--;
    pw.completion_cycle = start_cycle + pw.level_latency[0];
  } else {
    // PWC miss - need to access this level
    pw.completion_cycle = start_cycle + pw.level_latency[0];
    m_level_accesses[0]++;
  }

  m_pending_walks[vpn] = pw;
  m_total_walks_initiated++;
  m_total_walk_levels_requested += pw.total_levels;
}

// Initiate a parallel page walk by enqueuing request
bool page_walk_tracker::initiate_parallel_walk(
    new_addr_type vpn, mem_fetch *mf, unsigned long long cycle,
    const page_walk_config &config, page_size_t page_size,
    unsigned latpc_extra_latency, const latpc_regularity_info &latp_info) {

  if (!m_parallel_mode_enabled) {
    // Fall back to sequential mode
    initiate_multilevel_walk(vpn, mf, cycle, config, page_size,
                             latpc_extra_latency, latp_info);
    return true;
  }

  // Check if queue is full
  if (m_walk_queue->full()) {
    return false;  // Queue full, cannot enqueue
  }

  // Create page walk request
  page_walk_request req;
  req.vpn = vpn;
  req.page_size = page_size;
  req.page_fault_latency =
      get_page_fault_latency(vpn, page_size) + latpc_extra_latency;
  req.mf = mf;
  req.enqueue_cycle = cycle;
  req.priority = 0;  // Default priority
  req.latp_fill_vpns = build_latp_fill_vpns(vpn, latp_info);
  req.latp_info = latp_info;

  // Determine walk depth based on page size
  if (page_size == PAGE_2MB) {
    req.total_levels = 3;
  } else if (page_size == PAGE_1GB) {
    req.total_levels = 2;
  } else {
    req.total_levels = 4;  // Default for 4KB pages
  }

  // Enqueue the request
  m_walk_queue->enqueue(req);
  m_parallel_walks_initiated++;
  m_total_walks_initiated++;
  m_total_walk_levels_requested += req.total_levels;

  return true;
}

bool page_walk_tracker::is_parallel_walker_queue_full() const {
  if (!m_parallel_mode_enabled || m_walk_queue == NULL) {
    return false;
  }
  return m_walk_queue->full();
}

unsigned page_walk_tracker::get_num_active_walkers() const {
  if (!m_parallel_mode_enabled) {
    return m_pending_walks.size();
  }

  unsigned count = 0;
  for (unsigned i = 0; i < m_walker_slots.size(); i++) {
    if (m_walker_slots[i].active) {
      count++;
    }
  }
  return count;
}

unsigned page_walk_tracker::get_walk_queue_depth() const {
  if (!m_parallel_mode_enabled || m_walk_queue == NULL) {
    return 0;
  }
  return m_walk_queue->size();
}

unsigned page_walk_tracker::get_walk_queue_capacity() const {
  if (!m_parallel_mode_enabled || m_walk_queue == NULL) {
    return 0;
  }
  return m_walk_queue->get_max_size();
}

unsigned long long page_walk_tracker::get_queue_full_stalls() const {
  if (m_walk_queue) {
    return m_walk_queue->get_queue_full_stalls();
  }
  return 0;
}

// Helper function to get VPN mask for a given level
// This masks the VPN bits relevant for hierarchical PWC lookup
new_addr_type page_walk_tracker::get_vpn_mask_for_level(unsigned level) const {
  // x86-64 virtual address (48-bit):
  // [47:39] = PML4 index (9 bits, level 0)
  // [38:30] = PDPT index  (9 bits, level 1)
  // [29:21] = PD index    (9 bits, level 2)
  // [20:12] = PT index    (9 bits, level 3)

  switch (level) {
    case 0:  // PML4 - use bits [47:39]
      return 0x0000FF8000000000ULL;  // Mask for PML4 bits
    case 1:  // PDPT - use bits [47:30]
      return 0x0000FFFFC0000000ULL;  // Mask for PML4+PDPT bits
    case 2:  // PD - use bits [47:21]
      return 0x0000FFFFFFE00000ULL;  // Mask for PML4+PDPT+PD bits
    case 3:  // PT - use bits [47:12]
      return 0x0000FFFFFFFFF000ULL;  // Mask for all PT bits
    default:
      return 0xFFFFFFFFFFFFFFFFULL;  // Full VPN
  }
}

unsigned page_walk_tracker::get_page_fault_latency(new_addr_type /*vpn*/,
                                                   page_size_t /*page_size*/) {
  // Page-fault latency removed: the simulator no longer charges first-touch
  // 60K-cycle UVM-style migration latency on top of the page-walk. Matches
  // LATPC paper's "all pages resident" experimental assumption — only the
  // page-walk latency itself stalls the warp.
  return 0;
}

bool page_walk_tracker::pwc_lookup(new_addr_type vpn, unsigned level) {
  if (!m_pwc_enabled) return false;

  // Check if multi-level PWC is enabled
  if (!m_pwc_l1.empty() || !m_pwc_l2.empty() || !m_pwc_l3.empty()) {
    // Multi-level PWC: use level-specific cache
    new_addr_type masked_vpn = vpn & get_vpn_mask_for_level(level);

    std::vector<pwc_entry> *cache = NULL;
    unsigned long long *hits = NULL;
    unsigned long long *misses = NULL;

    // Select the appropriate cache for this level
    if (level == 0) {
      cache = &m_pwc_l1;
      hits = &m_pwc_l1_hits;
      misses = &m_pwc_l1_misses;
    } else if (level == 1) {
      cache = &m_pwc_l2;
      hits = &m_pwc_l2_hits;
      misses = &m_pwc_l2_misses;
    } else if (level == 2) {
      cache = &m_pwc_l3;
      hits = &m_pwc_l3_hits;
      misses = &m_pwc_l3_misses;
    } else {
      // Level 3 (PT) is intentionally not cached in multi-level PWC.
      // Do not count this as a PWC miss; otherwise "Total PWC Misses"
      // includes non-PWC events and diverges from per-level misses.
      return false;
    }

    // Search the level-specific cache
    for (unsigned i = 0; i < cache->size(); i++) {
      new_addr_type entry_vpn = (*cache)[i].m_vpn & get_vpn_mask_for_level(level);
      if ((*cache)[i].m_valid && entry_vpn == masked_vpn) {
        (*hits)++;
        m_pwc_hits++;  // Also update global counter
        return true;
      }
    }

    (*misses)++;
    m_pwc_misses++;  // Also update global counter
    return false;
  } else {
    // Single-level PWC (legacy mode)
    for (unsigned i = 0; i < m_pwc_entries.size(); i++) {
      if (m_pwc_entries[i].m_valid && m_pwc_entries[i].m_vpn == vpn &&
          m_pwc_entries[i].m_level == level) {
        m_pwc_hits++;
        return true;
      }
    }

    m_pwc_misses++;
    return false;
  }
}

void page_walk_tracker::pwc_fill(new_addr_type vpn, unsigned level,
                                 new_addr_type pte_addr,
                                 unsigned long long cycle) {
  if (!m_pwc_enabled) return;

  // Check if multi-level PWC is enabled
  if (!m_pwc_l1.empty() || !m_pwc_l2.empty() || !m_pwc_l3.empty()) {
    // Multi-level PWC: fill level-specific cache
    std::vector<pwc_entry> *cache = NULL;

    // Select the appropriate cache for this level
    if (level == 0) {
      cache = &m_pwc_l1;
    } else if (level == 1) {
      cache = &m_pwc_l2;
    } else if (level == 2) {
      cache = &m_pwc_l3;
    } else {
      // Level 3 (PT) not cached in multi-level PWC
      return;
    }

    // Find LRU entry to evict from level-specific cache
    unsigned lru_idx = 0;
    unsigned long long oldest_time = ULLONG_MAX;
    bool found_invalid = false;

    for (unsigned i = 0; i < cache->size(); i++) {
      if (!(*cache)[i].m_valid) {
        lru_idx = i;
        found_invalid = true;
        break;
      }
      if ((*cache)[i].m_last_access < oldest_time) {
        oldest_time = (*cache)[i].m_last_access;
        lru_idx = i;
      }
    }

    // Fill entry with masked VPN for hierarchical lookup
    new_addr_type vpn_mask = get_vpn_mask_for_level(level);
    (*cache)[lru_idx].m_valid = true;
    (*cache)[lru_idx].m_vpn = vpn;
    (*cache)[lru_idx].m_level = level;
    (*cache)[lru_idx].m_pte_addr = pte_addr;
    (*cache)[lru_idx].m_last_access = cycle;
    (*cache)[lru_idx].m_vpn_mask = vpn_mask;
  } else {
    // Single-level PWC (legacy mode)
    unsigned lru_idx = 0;
    unsigned long long oldest_time = m_pwc_entries[0].m_last_access;
    bool found_invalid = false;

    for (unsigned i = 0; i < m_pwc_entries.size(); i++) {
      if (!m_pwc_entries[i].m_valid) {
        lru_idx = i;
        found_invalid = true;
        break;
      }
      if (m_pwc_entries[i].m_last_access < oldest_time) {
        oldest_time = m_pwc_entries[i].m_last_access;
        lru_idx = i;
      }
    }

    // Fill entry
    m_pwc_entries[lru_idx].m_valid = true;
    m_pwc_entries[lru_idx].m_vpn = vpn;
    m_pwc_entries[lru_idx].m_level = level;
    m_pwc_entries[lru_idx].m_pte_addr = pte_addr;
    m_pwc_entries[lru_idx].m_last_access = cycle;
  }
}

std::list<completed_page_walk> page_walk_tracker::cycle(
    unsigned long long current_cycle) {

  std::list<completed_page_walk> completed_walks;

  // Parallel walker processing
  if (m_parallel_mode_enabled) {
    // Step 1: Assign queued requests to idle walker slots
    while (!m_walk_queue->empty()) {
      // Find an idle walker slot
      int idle_slot = -1;
      for (unsigned i = 0; i < m_walker_slots.size(); i++) {
        if (!m_walker_slots[i].active) {
          idle_slot = i;
          break;
        }
      }

      if (idle_slot == -1) {
        break;  // No idle slots, wait for next cycle
      }

      // Dequeue request and assign to walker
      page_walk_request req = m_walk_queue->dequeue();

      // Track queue latency
      unsigned long long latency = current_cycle - req.enqueue_cycle;
      m_total_queue_latency += latency;

      parallel_pending_walk &walker = m_walker_slots[idle_slot];

      walker.vpn = req.vpn;
      walker.page_size = req.page_size;
      walker.total_levels = req.total_levels;
      walker.page_fault_latency = req.page_fault_latency;
      walker.page_fault_complete_cycle = 0;
      walker.current_level = 0;
      walker.mf = req.mf;
      walker.active = true;
      walker.walker_id = idle_slot;
      walker.start_cycle = current_cycle;
      walker.latp_fill_vpns = req.latp_fill_vpns;
      walker.latp_info = req.latp_info;

      // Initialize level state
      for (unsigned i = 0; i < 4; i++) {
        walker.level_start_cycle[i] = 0;
        walker.level_complete_cycle[i] = 0;
        walker.level_port_reserved[i] = false;
        walker.level_pwc_lookup_done[i] = false;
      }
    }

    // Step 2: Process each active walker
    unsigned active_walkers = 0;
    for (unsigned i = 0; i < m_walker_slots.size(); i++) {
      parallel_pending_walk &walker = m_walker_slots[i];

      if (!walker.active) {
        continue;
      }

      active_walkers++;

      // If page walk is done, model explicit page-fault service delay.
      if (walker.page_fault_complete_cycle > 0) {
        if (current_cycle >= walker.page_fault_complete_cycle) {
          completed_walks.push_back(
              make_completed_page_walk(walker.vpn, walker.latp_fill_vpns,
                                       walker.latp_info));
          walker.active = false;
          m_parallel_walks_completed++;
          m_total_walks_completed++;
          m_total_walk_service_time += (current_cycle - walker.start_cycle);
        }
        continue;
      }

      unsigned current_level = walker.current_level;

      // Check if current level needs port reservation
      // If PWC lookup is already done (and hit), effectively skipping this block to check for completion
      if (!walker.level_port_reserved[current_level] && !walker.level_pwc_lookup_done[current_level]) {
      
        // PHASE 5 INTEGRATION: Check PWC first before accessing memory
        bool pwc_hit = false;
        if (m_pwc_enabled) {
          pwc_hit = pwc_lookup(walker.vpn, current_level);
        }

        if (pwc_hit) {
          // PWC HIT: Skip memory access, mark level as instantly complete
          walker.level_start_cycle[current_level] = current_cycle;
          walker.level_complete_cycle[current_level] = current_cycle + m_pwc_latency;  // configurable PWC hit latency
          walker.level_port_reserved[current_level] = false;  // No port needed
          walker.level_pwc_lookup_done[current_level] = true; // Mark lookup as done to prevent re-entry
          // Note: m_level_accesses NOT incremented for PWC hits
          // Continue to level completion check below
        } else {
          // PWC MISS: Need to access memory for this level
          // Try to reserve memory port for this level
          if (m_memory_arbiter->reserve_port()) {
            walker.level_port_reserved[current_level] = true;
            walker.level_pwc_lookup_done[current_level] = true; // Mark logic as done (moved to memory phase)
            walker.level_start_cycle[current_level] = current_cycle;

            // Determine level latency (from config)
            unsigned level_latency = m_level_latency[current_level]; 
            walker.level_complete_cycle[current_level] =
                current_cycle + level_latency;

            m_level_accesses[current_level]++;
          } else {
            // Port busy, wait for next cycle
            continue;
          }
        }
      }

      // Check if current level is complete
      if (walker.level_complete_cycle[current_level] <= current_cycle) {
        // Release memory port (if it was reserved)
        if (walker.level_port_reserved[current_level]) {
          m_memory_arbiter->release_port();
          walker.level_port_reserved[current_level] = false;
        }

        // PHASE 5 INTEGRATION: Fill PWC for this completed level
        if (m_pwc_enabled && current_level < 3) {
          // Fill PWC with this level's entry (excluding PT level 3)
          pwc_fill(walker.vpn, current_level, 0, current_cycle);
        }

        // Move to next level or complete
        walker.current_level++;

        if (walker.current_level >= walker.total_levels) {
          // PT walk completed; optionally delay completion to model page fault.
          if (walker.page_fault_latency > 0) {
            walker.page_fault_complete_cycle =
                current_cycle + walker.page_fault_latency;
          } else {
            completed_walks.push_back(
                make_completed_page_walk(walker.vpn, walker.latp_fill_vpns,
                                         walker.latp_info));
            // Note: Parallel walkers manage their own state and should NOT
            // add to m_pending_walks (that's for sequential walkers only).
            walker.active = false;
            m_parallel_walks_completed++;
            m_total_walks_completed++;
            m_total_walk_service_time += (current_cycle - walker.start_cycle);
          }
        }
      }
    }

    // Track utilization
    if (active_walkers > 0) {
      m_walker_utilization_cycles++;
    }
    m_total_concurrent_walkers += active_walkers;

    // Track max queue depth
    if (m_walk_queue) {
        unsigned current_depth = m_walk_queue->size();
        if (current_depth > m_max_queue_depth) {
            m_max_queue_depth = current_depth;
        }
    }
  }

  // Sequential walker processing (legacy/fallback)
  for (auto it = m_pending_walks.begin(); it != m_pending_walks.end();) {
    pending_walk &pw = it->second;

    // PT walk already finished; waiting for modeled page-fault completion.
    if (pw.page_fault_complete_cycle > 0) {
      if (pw.page_fault_complete_cycle <= current_cycle) {
        completed_walks.push_back(
            make_completed_page_walk(pw.vpn, pw.latp_fill_vpns, pw.latp_info));
        m_total_walks_completed++;
        it = m_pending_walks.erase(it);
      } else {
        ++it;
      }
      continue;
    }

    if (pw.is_multilevel) {
      // Multi-level page walk processing
      if (pw.completion_cycle <= current_cycle && pw.levels_remaining > 0) {
        // Current level completed
        pw.levels_remaining--;

        if (pw.levels_remaining > 0) {
          // Move to next level
          pw.current_level++;
          unsigned next_level = pw.current_level;

          // Check PWC for next level
          bool pwc_hit = false;
          if (m_pwc_enabled) {
            pwc_hit = pwc_lookup(pw.vpn, next_level);
          }

          if (pwc_hit) {
            // PWC hit - skip this level, move to next
            pw.levels_remaining--;
            pw.current_level++;
            pw.completion_cycle = current_cycle + pw.level_latency[next_level];

            // Fill PWC for levels we accessed
            if (m_pwc_enabled && next_level > 0) {
              pwc_fill(pw.vpn, next_level - 1, 0, current_cycle);
            }
          } else {
            // PWC miss - access this level
            pw.completion_cycle = current_cycle + pw.level_latency[next_level];
            m_level_accesses[next_level]++;
          }

          ++it;
        } else {
          // Fill PWC for final level
          if (m_pwc_enabled && pw.current_level < 4) {
            pwc_fill(pw.vpn, pw.current_level, 0, current_cycle);
          }
          if (pw.page_fault_latency > 0) {
            pw.page_fault_complete_cycle =
                current_cycle + pw.page_fault_latency;
            ++it;
          } else {
              completed_walks.push_back(
                make_completed_page_walk(pw.vpn, pw.latp_fill_vpns, pw.latp_info));
            m_total_walks_completed++;
            it = m_pending_walks.erase(it);
          }
        }
      } else {
        ++it;
      }
    } else {
      // Single-level page walk (legacy)
      if (pw.completion_cycle <= current_cycle) {
        // Page walk completed
          completed_walks.push_back(
            make_completed_page_walk(pw.vpn, pw.latp_fill_vpns, pw.latp_info));
        m_total_walks_completed++;
        it = m_pending_walks.erase(it);
      } else {
        ++it;
      }
    }
  }

  return completed_walks;
}

std::list<mem_fetch *> page_walk_tracker::get_waiting_requests(
    new_addr_type vpn) {
  // Note: This should be called after the walk is completed and removed
  // from m_pending_walks, so we return an empty list
  // The actual requests are retrieved before erasing in cycle()
  std::list<mem_fetch *> empty_list;
  return empty_list;
}

// ============================================================================
// tlb_bandwidth_management implementation
// ============================================================================

tlb_bandwidth_management::tlb_bandwidth_management(const tlb_config &config)
    : m_config(config), m_occupied_ports(0) {
  if (m_config.is_port_modeling_enabled()) {
    m_ports.resize(m_config.get_num_ports());
    for (unsigned i = 0; i < m_ports.size(); i++) {
      m_ports[i].cycles_remaining = 0;
    }
  }
}

bool tlb_bandwidth_management::reserve_port() {
  if (!m_config.is_port_modeling_enabled()) {
    return true;  // Unlimited ports - always available
  }

  if (m_occupied_ports >= m_config.get_num_ports()) {
    return false;  // All ports busy
  }

  // Find free port
  for (unsigned i = 0; i < m_ports.size(); i++) {
    if (m_ports[i].cycles_remaining == 0) {
      m_ports[i].cycles_remaining = m_config.get_port_latency();
      m_occupied_ports++;
      return true;
    }
  }

  // Should never reach here if m_occupied_ports < m_num_ports
  assert(0);
  return false;
}

void tlb_bandwidth_management::replenish() {
  if (!m_config.is_port_modeling_enabled()) {
    return;  // No port modeling - nothing to replenish
  }

  for (unsigned i = 0; i < m_ports.size(); i++) {
    if (m_ports[i].cycles_remaining > 0) {
      m_ports[i].cycles_remaining--;
      if (m_ports[i].cycles_remaining == 0) {
        m_occupied_ports--;
      }
    }
  }
}

bool tlb_bandwidth_management::port_available() const {
  if (!m_config.is_port_modeling_enabled()) {
    return true;  // Unlimited ports - always available
  }
  return m_occupied_ports < m_config.get_num_ports();
}

unsigned tlb_bandwidth_management::get_free_ports() const {
  if (!m_config.is_port_modeling_enabled()) {
    return UINT_MAX;  // Unlimited ports
  }
  return m_config.get_num_ports() - m_occupied_ports;
}

// ============================================================================
// tlb_tag_array implementation
// ============================================================================

tlb_tag_array::tlb_tag_array(const char *name, const tlb_config &config,
                             unsigned core_id, shader_core_stats *stats)
    : m_name(name ? name : ""),
      m_config(config),
      m_core_id(core_id),
      m_stats(stats) {
  // Defensive fallback: keep shared-L2 stats headers stable even if caller
  // accidentally passes an empty name.
  if (m_name.empty()) {
    if (m_core_id == 0) {
      if (m_config.get_page_size_type() == PAGE_2MB) {
        m_name = "L2_TLB_2MB_SHARED";
      } else if (m_config.get_page_size_type() == PAGE_4KB) {
        m_name = "L2_TLB_4KB_SHARED";
      } else {
        m_name = "L2_TLB_SHARED";
      }
    } else {
      char fallback_name[64];
      snprintf(fallback_name, sizeof(fallback_name), "TLB_UNNAMED_CORE_%03u",
               m_core_id);
      m_name = fallback_name;
    }
    fprintf(stderr, "WARNING: Empty TLB name detected. Using fallback '%s'.\n",
            m_name.c_str());
  }

  // Cache name-derived flags now that m_name is finalized.
  // Use compare()/raw find here so the cached-flag substitution below does not
  // collapse these initializers into self-assignments.
  m_is_l1_tlb = (m_name.compare(0, 8, "L1D_TLB_") == 0);
  m_is_l1_tlb_4kb = (m_name.compare(0, 12, "L1D_TLB_4KB_") == 0);
  m_has_l2_tlb_prefix =
      (m_name.find(std::string("L2_TLB_")) != std::string::npos);
  m_has_shared = (m_name.find(std::string("SHARED")) != std::string::npos);
  m_is_l2_tlb_4kb_shared =
      (m_name.find(std::string("L2_TLB_4KB_SHARED")) != std::string::npos);

  // Initialize TLB entries
  m_entries.resize(m_config.get_num_entries());
  for (unsigned i = 0; i < m_config.get_num_entries(); i++) {
    m_entries[i].m_valid = false;
  }

  // Initialize L2 TLB pointer
  m_l2_tlb = NULL;

  // Initialize MSHR table if enabled
  if (m_config.mshr_enabled()) {
    m_mshrs = new tlb_mshr_table(m_config.get_mshr_entries(),
                                  m_config.get_mshr_max_merge());
  } else {
    m_mshrs = NULL;
  }

  // Initialize bandwidth management if port modeling is enabled
  if (m_config.is_port_modeling_enabled()) {
    m_bandwidth_mgmt = new tlb_bandwidth_management(m_config);
  } else {
    m_bandwidth_mgmt = NULL;
  }

  // Initialize statistics
  m_access_count = 0;
  m_hit_count = 0;
  m_miss_count = 0;
  m_forwarded_access_count = 0;
  m_forwarded_hit_count = 0;
  m_forwarded_miss_count = 0;
  m_forwarded_set_access_count.assign(m_config.get_num_sets(), 0);
  m_forwarded_set_miss_count.assign(m_config.get_num_sets(), 0);
  m_stall_count = 0;
  m_l2_hit_count = 0;
  m_mshr_hits = 0;
  m_mshr_merge_fail = 0;
  m_mshr_alloc_fail = 0;
  m_port_stalls = 0;
  m_mshr_fail_stalls = 0;
  m_total_tlb_reservation_cycles = 0;
  m_last_total_walk_service_cycles = 0;
  m_last_total_queue_latency_cycles = 0;
  m_last_total_tlb_reservation_cycles = 0;
  m_last_total_port_stalls = 0;
  m_last_total_mshr_fail_stalls = 0;
  m_latpc_compressed_group_allocations = 0;
  m_latpc_compressed_group_merges = 0;
  m_latpc_completed_walks = 0;
  m_latpc_completed_expanded_walks = 0;
  m_latpc_total_fill_vpns = 0;
  m_latpc_demand_fills = 0;
  m_latpc_prefetch_fills = 0;
  m_latpc_compressed_orphan_clears = 0;
  m_enable_dead_entry_stats = true;
  m_dead_entry_miss_count = 0;
  m_dead_entry_delta_sum = 0;
  m_dead_entry_delta_histogram.assign(8, 0);
  m_enable_dead_entry_protection = false;
  m_dead_entry_protection_skip_count = 0;
  m_dead_entry_protect_cycles = 500000;
  m_dead_entry_use_event_count = false;
  m_dead_entry_protect_events = 4;
  m_bloom_bits_count = 8192;
  m_bloom_saturate_test = false;
  m_bloom_bits.assign(m_bloom_bits_count / 64, 0);
  m_bloom_last_reset = 0;
  m_bloom_inserts    = 0;
  m_bloom_queries    = 0;
  m_bloom_hits       = 0;
  m_bloom_resets     = 0;
  m_last_sample_cycle = 0;
  m_miss_count_since_last_sample = 0;
  m_dead_entry_count_since_last_sample = 0;
  m_miss_arrival_samples.clear();
  m_dead_entry_arrival_samples.clear();
  m_dead_entry_vpn_set.clear();
  m_last_mshr_sample_cycle = 0;
  m_mshr_dead_samples.clear();
  m_mshr_live_samples.clear();
  m_ctf_enabled = false;
  m_ctf_n = 2;
  m_ctf_fills = 0;
  m_ctf_hits = 0;
  m_ctf_demand_evictions = 0;
  m_ctf_ctf_evictions = 0;
  m_current_cycle = 0;
  m_lookup_latency_remaining = 0;
  m_page_fault_latency_4kb = 0;
  m_page_fault_latency_2mb = 0;
  m_l1_trace_fp = NULL;
  m_l1_trace_gzfp = NULL;
  m_l1_trace_use_gzip = false;
  m_mem_req_trace_fp = NULL;
  m_mem_req_trace_gzfp = NULL;
  m_mem_req_trace_use_gzip = false;
  m_latp_trace_fp = NULL;

  // Optional per-L1 TLB trace (enable with ACCELSIM_L1_TLB_TRACE_FILE=<prefix>)
  const bool is_l1_tlb = m_is_l1_tlb;
  if (is_l1_tlb) {
    const char *trace_prefix = getenv("ACCELSIM_L1_TLB_TRACE_FILE");
    if (trace_prefix && trace_prefix[0] != '\0') {
      const char *trace_gzip = getenv("ACCELSIM_L1_TLB_TRACE_GZIP");
      m_l1_trace_use_gzip = (trace_gzip && strcmp(trace_gzip, "0") != 0);
      std::string trace_path = std::string(trace_prefix) + "." + m_name + ".csv";
      if (m_l1_trace_use_gzip) {
        trace_path += ".gz";
        m_l1_trace_gzfp = gzopen(trace_path.c_str(), "wb");
      } else {
        m_l1_trace_fp = fopen(trace_path.c_str(), "w");
      }

      if (m_l1_trace_fp || m_l1_trace_gzfp) {
        const char *header =
            "cycle,core,tlb,request_uid,warp_id,inst_uid,pc,status,state,"
            "vpn,vaddr,pfn,paddr,is_load,is_store\n";
        if (m_l1_trace_use_gzip) {
          gzputs(m_l1_trace_gzfp, header);
        } else {
          fputs(header, m_l1_trace_fp);
          fflush(m_l1_trace_fp);
        }
        printf("Enabled L1 TLB trace for %s -> %s\n", m_name.c_str(),
               trace_path.c_str());
      } else {
        fprintf(stderr,
                "WARNING: Could not open L1 TLB trace file '%s' for %s: %s\n",
                trace_path.c_str(), m_name.c_str(), strerror(errno));
      }
    }
  }

  // Optional app-level memory-request trace (no hit/miss/state fields).
  // Enable with ACCELSIM_MEM_REQ_TRACE_FILE=<prefix>.
  if (is_l1_tlb) {
    const char *trace_prefix = getenv("ACCELSIM_MEM_REQ_TRACE_FILE");
    if (trace_prefix && trace_prefix[0] != '\0') {
      const char *trace_gzip = getenv("ACCELSIM_MEM_REQ_TRACE_GZIP");
      m_mem_req_trace_use_gzip = (trace_gzip && strcmp(trace_gzip, "0") != 0);
      std::string trace_path =
          std::string(trace_prefix) + ".mem_req." + m_name + ".csv";
      if (m_mem_req_trace_use_gzip) {
        trace_path += ".gz";
        m_mem_req_trace_gzfp = gzopen(trace_path.c_str(), "wb");
      } else {
        m_mem_req_trace_fp = fopen(trace_path.c_str(), "w");
      }

      if (m_mem_req_trace_fp || m_mem_req_trace_gzfp) {
        const char *header =
            "cycle,core,request_uid,warp_id,inst_uid,pc,vpn,vaddr,pfn,paddr,is_load,is_store\n";
        if (m_mem_req_trace_use_gzip) {
          gzputs(m_mem_req_trace_gzfp, header);
        } else {
          fputs(header, m_mem_req_trace_fp);
          fflush(m_mem_req_trace_fp);
        }
        printf("Enabled MEM-REQ trace for %s -> %s\n", m_name.c_str(),
               trace_path.c_str());
      } else {
        fprintf(stderr,
                "WARNING: Could not open MEM-REQ trace file '%s' for %s: %s\n",
                trace_path.c_str(), m_name.c_str(), strerror(errno));
      }
    }
  }

  // Print initialization message
  if (m_config.is_fully_associative()) {
    printf("Created TLB %s: %u entries (fully associative), %u KB pages\n",
           m_name.c_str(), m_config.get_num_entries(),
           m_config.get_page_size_KB());
  } else {
    printf("Created TLB %s: %u entries (%u sets x %u ways), %u KB pages\n",
           m_name.c_str(), m_config.get_num_entries(),
           m_config.get_num_sets(), m_config.get_num_ways(),
           m_config.get_page_size_KB());
  }

  register_trace_owner_tlb(this);
}

void tlb_tag_array::set_page_walk_config(const page_walk_config &pw_config) {
  m_page_walk_config = pw_config;

  // Initialize page walk tracker if multi-level is enabled
  if (m_page_walk_config.is_enabled()) {
    m_page_walk_tracker.init(m_page_walk_config);
    m_page_walk_tracker.set_page_fault_latencies(m_page_fault_latency_4kb,
                                                 m_page_fault_latency_2mb);
  }

  const char *latp_trace_prefix = getenv("ACCELSIM_LATP_TRACE_FILE");
  if (latp_trace_prefix && latp_trace_prefix[0] != '\0') {
    const char *benchmark_tag = getenv("ACCELSIM_BENCHMARK_TAG");
    const std::string tag =
        (benchmark_tag && benchmark_tag[0] != '\0')
            ? std::string(benchmark_tag)
            : std::string("unknown-benchmark");
    const std::string stem = path_basename(std::string(latp_trace_prefix));
    const std::string trace_dir = "/accel-sim/log_files/latPC_debug";
    mkdir(trace_dir.c_str(), 0777);
    std::string trace_path = trace_dir + "/" + tag + "_" + stem + ".latp." +
                             m_name + ".csv";
    m_latp_trace_fp = fopen(trace_path.c_str(), "w");
    if (m_latp_trace_fp) {
      const char *header =
          "cycle,core,tlb,phase,walk_vpn,base_vpn,stride,index,valid_mask,"
          "fill_count,pte_slots,fill_vpns\n";
      fputs(header, m_latp_trace_fp);
      fflush(m_latp_trace_fp);
      printf("Enabled LATP trace for %s -> %s\n", m_name.c_str(),
             trace_path.c_str());
    } else {
      fprintf(stderr,
              "WARNING: Could not open LATP trace file '%s' for %s: %s\n",
              trace_path.c_str(), m_name.c_str(), strerror(errno));
    }
  }
}

void tlb_tag_array::set_page_fault_latencies(unsigned latency_4kb,
                                             unsigned latency_2mb) {
  m_page_fault_latency_4kb = latency_4kb;
  m_page_fault_latency_2mb = latency_2mb;
  if (m_page_walk_config.is_enabled()) {
    m_page_walk_tracker.set_page_fault_latencies(m_page_fault_latency_4kb,
                                                 m_page_fault_latency_2mb);
  }
}

void tlb_tag_array::set_latpc_config(const latpc_config &latpc_cfg) {
  m_latpc_config = latpc_cfg;
  m_latpc_model.configure(latpc_cfg);
  if (m_mshrs) {
    // LATPC paper Fig. 10 applies LATC only to L1 TLB MSHRs. The L2 TLB
    // still receives regularity metadata for LATP/PTW multi-fill, but its
    // MSHR table remains a baseline VPN-keyed table.
    m_mshrs->set_latpc_compression(latpc_cfg.latc_enabled() && m_is_l1_tlb);
  }
}

unsigned tlb_tag_array::get_page_fault_latency_cycles() const {
  if (m_config.get_page_size_type() == PAGE_2MB) {
    return m_page_fault_latency_2mb;
  }
  if (m_config.get_page_size_type() == PAGE_4KB) {
    return m_page_fault_latency_4kb;
  }
  return 0;
}

void tlb_tag_array::close_trace_files() {
  if (m_l1_trace_fp) {
    fclose(m_l1_trace_fp);
    m_l1_trace_fp = NULL;
  }
  if (m_l1_trace_gzfp) {
    gzclose(m_l1_trace_gzfp);
    m_l1_trace_gzfp = NULL;
  }
  if (m_mem_req_trace_fp) {
    fclose(m_mem_req_trace_fp);
    m_mem_req_trace_fp = NULL;
  }
  if (m_mem_req_trace_gzfp) {
    gzclose(m_mem_req_trace_gzfp);
    m_mem_req_trace_gzfp = NULL;
  }
  if (m_latp_trace_fp) {
    fclose(m_latp_trace_fp);
    m_latp_trace_fp = NULL;
  }
}

tlb_tag_array::~tlb_tag_array() {
  unregister_trace_owner_tlb(this);
  close_trace_files();

  // Cleanup MSHR table
  if (m_mshrs) {
    delete m_mshrs;
    m_mshrs = NULL;
  }

  // Cleanup bandwidth management
  if (m_bandwidth_mgmt) {
    delete m_bandwidth_mgmt;
    m_bandwidth_mgmt = NULL;
  }
}

enum tlb_request_status tlb_tag_array::probe(new_addr_type vaddr) const {
  new_addr_type vpn = get_vpn(vaddr);

  // Check if VPN is in TLB
  int entry_idx = find_entry(vpn);

  if (entry_idx >= 0) {
    return TLB_HIT;
  }

  // Check if page walk is pending for this VPN
  if (m_page_walk_tracker.is_walk_pending(vpn)) {
    return TLB_MISS_PENDING;
  }

  return TLB_MISS;
}

void tlb_tag_array::record_probe(bool hit) {
  m_access_count++;
  if (hit) {
    m_hit_count++;
  } else {
    m_miss_count++;
  }
}

void tlb_tag_array::debug_dump_request_state(FILE *fp, new_addr_type vaddr,
                                             mem_fetch *mf) const {
  const new_addr_type vpn = get_vpn(vaddr);
  const int entry_idx = find_entry(vpn);
  const bool walk_pending = m_page_walk_tracker.is_walk_pending(vpn);

  bool mshr_probe = false;
  bool mshr_has_request = false;
  bool mshr_ready_queue_nonempty = false;
  if (m_mshrs != NULL) {
    tlb_mshr_table::request_key key;
    mshr_probe = m_mshrs->probe(vpn, key);
    if (mf != NULL && mshr_probe) {
      mshr_has_request = m_mshrs->has_request(vpn, mf, key);
    }
    mshr_ready_queue_nonempty = m_mshrs->access_ready();
  }

  const enum tlb_request_status l2_probe =
      (m_l2_tlb != NULL) ? m_l2_tlb->probe(vaddr) : TLB_HIT;

  fprintf(fp,
          "             tlb_state: entry=%d walk_pending=%d mshr_probe=%d mshr_has_req=%d mshr_ready_q=%d l2_probe=%s\n",
          entry_idx >= 0 ? 1 : 0, walk_pending ? 1 : 0, mshr_probe ? 1 : 0,
          mshr_has_request ? 1 : 0, mshr_ready_queue_nonempty ? 1 : 0,
          m_l2_tlb != NULL ? tlb_request_status_str(l2_probe) : "N/A");
}

enum tlb_request_status tlb_tag_array::access(new_addr_type vaddr,
                                               mem_fetch *mf,
                                               unsigned long long cycle) {
  m_current_cycle = cycle;
  tick_sample(cycle);
  tick_mshr_sample(cycle);
  new_addr_type vpn = get_vpn(vaddr);

  // Fast path for retry of an in-flight walk: shader.cc retries the same
  // mem_fetch every cycle until the walk completes. Once L1's MSHR holds this
  // mf and L2 hasn't filled the translation, the slow path below would only
  // re-derive TLB_MISS_PENDING after redoing port reservation, recursive L2
  // access, find_entry, and stat updates. Skip straight to the answer.
  //
  // Guard: only short-circuit when L2 actually has inflight backend work for
  // this VPN. If L2 has neither a pending walk nor a pending MSHR entry the
  // translation was evicted after the walk completed (orphan condition). In
  // that case fall through to the slow path so the orphan-recovery logic
  // (below) can re-forward the request and rebuild backend state.
  // Fast retry path: if this mf is already tracked in any MSHR entry (compressed
  // or uncompressed) and L2 still has an active walk/MSHR for the VPN, return
  // TLB_MISS_PENDING without running classify() or any other slow-path work.
  // has_any_request() is key-agnostic so it correctly covers LATC-compressed
  // entries that the old probe(vpn, uncompressed_key) would silently miss.
  if (m_is_l1_tlb && mf != NULL && m_mshrs != NULL && m_l2_tlb != NULL) {
    if (m_mshrs->has_any_request(mf) &&
        m_l2_tlb->probe(vaddr) != TLB_HIT) {
      const bool l2_has_pending_walk =
          m_l2_tlb->m_page_walk_tracker.is_walk_pending(vpn);
      const bool l2_has_pending_mshr =
          (m_l2_tlb->m_mshrs != NULL) && m_l2_tlb->m_mshrs->probe(vpn);
      if (l2_has_pending_walk || l2_has_pending_mshr) {
        m_stall_count++;
        return TLB_MISS_PENDING;
      }
      // Orphan condition: fall through to slow-path recovery.
    }
  }

  const bool is_l1_tlb = m_is_l1_tlb;
  const bool is_shared_l2 =
      m_has_l2_tlb_prefix &&
      m_has_shared;
  enum tlb_request_status l1_classification_status = TLB_MISS;
  bool l1_classification_valid = false;
  bool count_forwarded_l2_request = false;
  bool count_unique_l1_access = true;
  if (is_l1_tlb && mf != NULL && !mf->is_mem_req_trace_emitted()) {
    emit_mem_request_trace(vaddr, mf, cycle);
    mf->mark_mem_req_trace_emitted();
  }
  auto return_status = [&](enum tlb_request_status status)
      -> enum tlb_request_status {
    if (is_l1_tlb && mf != NULL) {
      // Emit one line per memory request and skip retry/resource-throttle noise.
      const bool resource_retry =
          (status == TLB_PORT_BUSY || status == TLB_RESERVATION_FAIL ||
           status == TLB_PAGE_WALK_QUEUE_FULL);
      if (!mf->is_l1_tlb_trace_emitted() && !resource_retry) {
        enum tlb_request_status classification_status = status;
        if (mf->has_l1_tlb_first_classification()) {
          classification_status = mf->is_l1_tlb_first_classification_miss()
                                      ? TLB_MISS
                                      : TLB_HIT;
        } else if (l1_classification_valid) {
          classification_status = l1_classification_status;
        }
        emit_l1_access_trace(vaddr, mf, cycle, classification_status, status);
        mf->mark_l1_tlb_trace_emitted();
      }
    } else if (is_l1_tlb) {
      enum tlb_request_status classification_status = status;
      if (l1_classification_valid) {
        classification_status = l1_classification_status;
      }
      emit_l1_access_trace(vaddr, mf, cycle, classification_status, status);
    }
    return status;
  };

  if (m_stats && m_is_l1_tlb_4kb) {
    m_stats->record_unique_tlb_vpn_4kb(vpn);
  }

  if (is_shared_l2 && mf != NULL && !mf->is_l2_tlb_accounted()) {
    // Count one forwarded miss-request from L1 exactly once per mem_fetch.
    // Do this before port checks so port-busy retries are still represented.
    mf->mark_l2_tlb_accounted();
    count_forwarded_l2_request = true;
    m_forwarded_access_count++;
    unsigned set_idx = get_set_index(vpn);
    if (set_idx < m_forwarded_set_access_count.size()) {
      m_forwarded_set_access_count[set_idx]++;
    }
  }

  // Step 0: Check port availability (before any TLB access)
  if (m_bandwidth_mgmt && !m_bandwidth_mgmt->port_available()) {
    m_port_stalls++;
    return return_status(TLB_PORT_BUSY);  // Port contention - retry later
  }

  // Reserve a port for this access
  if (m_bandwidth_mgmt) {
    bool reserved = m_bandwidth_mgmt->reserve_port();
    assert(reserved);  // Should always succeed after port_available() check
  }

  // Tracking TLB Reservation Cycle
  if (mf->get_tlb_request_cycle() == 0) {
    mf->set_tlb_request_cycle(cycle);
  } else {
    // This is a retry or subsequent access for the same request
    // We will calculate latency when it returns a non-fail status
  }

  // Update access count:
  // L1 TLB counts one unique request per mem_fetch (no retry inflation).
  // Other TLBs keep legacy attempt-based counting unless separately overridden.
  if (is_l1_tlb) {
    if (mf != NULL) {
      if (!mf->is_l1_tlb_accounted()) {
        mf->mark_l1_tlb_accounted();
        count_unique_l1_access = true;
        m_access_count++;
      } else {
        count_unique_l1_access = false;
      }
    } else {
      count_unique_l1_access = true;
      m_access_count++;
    }
  } else {
    m_access_count++;
  }
  const bool count_local_counter_event = !is_l1_tlb || count_unique_l1_access;

  // Check if VPN is in TLB
  int entry_idx = find_entry(vpn);
  if (is_l1_tlb) {
    l1_classification_status = (entry_idx >= 0) ? TLB_HIT : TLB_MISS;
    l1_classification_valid = true;
    if (mf != NULL && !mf->has_l1_tlb_first_classification()) {
      mf->set_l1_tlb_first_classification(entry_idx < 0);
    }
  }

  if (entry_idx >= 0) {
    // TLB HIT
    m_entries[entry_idx].m_last_access_time = cycle;
    // A real demand access has touched this entry — no longer a speculative CTF fill.
    if (m_entries[entry_idx].m_is_ctf_fill && !m_is_l1_tlb)
      m_ctf_hits++;
    m_entries[entry_idx].m_is_ctf_fill = false;
    if (count_local_counter_event) {
      m_hit_count++;
    }
    if (count_forwarded_l2_request) {
      m_forwarded_hit_count++;
    }
    update_stats(true, false, false, count_unique_l1_access);
    
    // Accumulate reservation latency
    if (mf->get_tlb_request_cycle() > 0) {
       m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
       // Reset to avoid double counting if for some reason accessed again (unlikely for Hit)
       // mf->set_tlb_request_cycle(0); // Keep it just in case useful for other stats
    }
    return return_status(TLB_HIT);
  }

  // TLB MISS - hierarchical path:
  // reserve/merge in L1 MSHR first, then forward the first miss to L2.
  if (m_l2_tlb != NULL && m_mshrs != NULL) {
    // This request missed in L1. Count the L1 miss once per unique request.
    if (is_l1_tlb && count_unique_l1_access) {
      m_miss_count++;
      if (m_enable_dead_entry_stats) record_dead_entry_miss(vpn, cycle);
    }

    // Run the regularity detector if either LATC (compressed MSHR) or LATP
    // (multi-fill PTW) is enabled. Gate the two downstream uses separately.
    latpc_regularity_info reg_info;
    tlb_mshr_table::request_key req_key;
    const bool latc_enabled_here = m_latpc_config.latc_enabled() && m_is_l1_tlb;
    if (m_latpc_config.regularity_detector_enabled() && mf != NULL) {
      reg_info = m_latpc_regularity_detector.classify(
          mf->get_inst(), mf->get_access_warp_mask(), vpn,
          m_config.get_page_offset_bits());
      if (latc_enabled_here && reg_info.valid &&
          reg_info.compressible && reg_info.stride != 0 &&
          reg_info.index < 32) {
        req_key.use_compression = true;
        req_key.base_vpn = reg_info.base_vpn;
        req_key.stride = reg_info.stride;
        req_key.index = reg_info.index;
        req_key.valid_mask = reg_info.valid_mask;
      }
    }

    bool mshr_hit = m_mshrs->probe(vpn, req_key);
    if (mshr_hit) {
      // Re-check L2 for any in-flight VPN entry. The original merged mem_fetch
      // can age out or be recycled before the translation completes, so do not
      // require exact pointer identity before recognizing a completed L2 fill.
      enum tlb_request_status l2_probe_status = m_l2_tlb->probe(vaddr);
      m_l2_tlb->record_probe(l2_probe_status == TLB_HIT);
      if (l2_probe_status == TLB_HIT) {
        new_addr_type ppn = m_l2_tlb->get_ppn(vpn);
        fill_from_l2(vpn, ppn, cycle);
        m_l2_hit_count++;
        m_mshrs->clear_entry(vpn, req_key);
        update_stats(false, true, false, count_unique_l1_access);
        if (mf->get_tlb_request_cycle() > 0) {
          m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
        }
        return return_status(TLB_HIT);
      }

      const bool has_same_request = m_mshrs->has_request(vpn, mf, req_key);

      // Recover from orphaned L1 MSHR entries. If the L1 still tracks this VPN
      // but L2 no longer has a cached translation or an active walk for it,
      // re-forward the request so the backend translation state is rebuilt.
      // Page walks in the hierarchical path are owned by L2, so the L1's own
      // m_page_walk_tracker is always empty here -- check the L2 backend state
      // (its walk tracker and MSHR table) instead.
      const bool l2_has_pending_walk =
          m_l2_tlb->m_page_walk_tracker.is_walk_pending(vpn);
      const bool l2_has_pending_mshr =
          (m_l2_tlb->m_mshrs != NULL) && m_l2_tlb->m_mshrs->probe(vpn);
      if (l2_probe_status == TLB_MISS && !l2_has_pending_walk &&
          !l2_has_pending_mshr) {
        enum tlb_request_status l2_retry_status = m_l2_tlb->access(vaddr, mf, cycle);

        if (l2_retry_status == TLB_HIT) {
          new_addr_type ppn = m_l2_tlb->get_ppn(vpn);
          fill_from_l2(vpn, ppn, cycle);
          m_l2_hit_count++;
          m_mshrs->clear_entry(vpn, req_key);
          update_stats(false, true, false, count_unique_l1_access);
          if (mf->get_tlb_request_cycle() > 0) {
            m_total_tlb_reservation_cycles +=
                (cycle - mf->get_tlb_request_cycle());
          }
          return return_status(TLB_HIT);
        }

        if (l2_retry_status == TLB_MISS_PENDING || l2_retry_status == TLB_MISS) {
          if (!has_same_request && !m_mshrs->full(vpn, req_key)) {
            m_mshrs->add(vpn, mf, req_key);
            if (req_key.use_compression) {
              m_latpc_compressed_group_merges++;
            }
            m_mshr_hits++;
          }
          m_stall_count++;
          update_stats(false, false, true, count_unique_l1_access);
          return return_status(TLB_MISS_PENDING);
        }
      }

      if (has_same_request) {
        m_stall_count++;
        update_stats(false, false, true, count_unique_l1_access);
        return return_status(TLB_MISS_PENDING);
      }

      bool mshr_avail = !m_mshrs->full(vpn, req_key);
      if (mshr_avail) {
        // Merge with in-flight L1 MSHR entry.
        m_mshrs->add(vpn, mf, req_key);
        if (req_key.use_compression) {
          m_latpc_compressed_group_merges++;
        }
        m_mshr_hits++;

        // Paper §5.3 ❷: LATC may coalesce multiple sibling-VPN misses into
        // one compressed L1 MSHR entry, but each miss must still be
        // forwarded to L2 so its PTW runs. Without this, sibling VPNs are
        // invisible to L2 — the orphan-recovery sweep then has to clean
        // up entire compressed entries that never get translated
        // (nw-rodinia FORCE_CLEAR signature). Non-compressed merges keep
        // the legacy optimization: L2 already tracks the exact VPN via
        // the alloc that opened the merge target, no need to re-forward.
        if (req_key.use_compression) {
          const enum tlb_request_status l2_probe2 = m_l2_tlb->probe(vaddr);
          m_l2_tlb->record_probe(l2_probe2 == TLB_HIT);
          const enum tlb_request_status l2_st = m_l2_tlb->access(vaddr, mf,
                                                                  cycle);
          if (l2_probe2 == TLB_HIT || l2_st == TLB_HIT) {
            const new_addr_type ppn = m_l2_tlb->get_ppn(vpn);
            fill_from_l2(vpn, ppn, cycle);
            m_l2_hit_count++;
            m_mshrs->remove(vpn, mf, req_key);
            update_stats(false, true, false, count_unique_l1_access);
            if (mf->get_tlb_request_cycle() > 0) {
              m_total_tlb_reservation_cycles +=
                  (cycle - mf->get_tlb_request_cycle());
            }
            return return_status(TLB_HIT);
          }
          if (l2_st == TLB_MISS_PENDING || l2_st == TLB_MISS) {
            m_stall_count++;
            update_stats(false, false, true, count_unique_l1_access);
            if (mf->get_tlb_request_cycle() > 0) {
              m_total_tlb_reservation_cycles +=
                  (cycle - mf->get_tlb_request_cycle());
            }
            return return_status(TLB_MISS_PENDING);
          }
          // L2 reservation fail — roll back the merge so we don't strand
          // an MSHR entry with no backing PTW.
          m_mshrs->remove(vpn, mf, req_key);
          m_stall_count++;
          update_stats(false, false, true, count_unique_l1_access);
          return return_status(l2_st);
        }

        m_stall_count++;
        update_stats(false, false, true, count_unique_l1_access);
        if (mf->get_tlb_request_cycle() > 0) {
          m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
        }
        return return_status(TLB_MISS_PENDING);
      }

      // Existing VPN translation is already in flight, but the merged-request
      // list is saturated. Keep waiting rather than treating this as a new
      // reservation failure, otherwise stale merged pointers can deadlock the
      // retry path permanently.
      m_stall_count++;
      update_stats(false, false, true, count_unique_l1_access);
      return return_status(TLB_MISS_PENDING);
    }

    bool mshr_avail = !m_mshrs->full(vpn, req_key);
    if (!mshr_avail) {
      m_mshr_alloc_fail++;
      m_mshr_fail_stalls++;
      m_stall_count++;
      update_stats(false, false, true, count_unique_l1_access);
      return return_status(TLB_RESERVATION_FAIL);
    }

    // First miss for this VPN at L1: allocate L1 MSHR and forward to L2.
    m_mshrs->add(vpn, mf, req_key);
    if (req_key.use_compression) {
      m_latpc_compressed_group_allocations++;
    }

    enum tlb_request_status l2_probe_status = m_l2_tlb->probe(vaddr);
    m_l2_tlb->record_probe(l2_probe_status == TLB_HIT);

    enum tlb_request_status l2_status = m_l2_tlb->access(vaddr, mf, cycle);

    if (l2_probe_status == TLB_HIT || l2_status == TLB_HIT) {
      new_addr_type ppn = m_l2_tlb->get_ppn(vpn);
      fill_from_l2(vpn, ppn, cycle);
      m_l2_hit_count++;
      // No wait state needed in L1 MSHR on L2 hit.
      m_mshrs->remove(vpn, mf, req_key);

      update_stats(false, true, false, count_unique_l1_access);
      if (mf->get_tlb_request_cycle() > 0) {
        m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
      }
      return return_status(TLB_HIT);
    }

    if (l2_status == TLB_MISS_PENDING || l2_status == TLB_MISS) {
      m_stall_count++;
      update_stats(false, true, true, count_unique_l1_access);
      if (mf->get_tlb_request_cycle() > 0) {
        m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
      }
      return return_status(l2_status);
    }

    // L2 could not accept/track request; roll back L1 reservation.
    m_mshrs->remove(vpn, mf, req_key);
    m_stall_count++;
    update_stats(false, true, true, count_unique_l1_access);
    return return_status(l2_status);
  }

  // TLB MISS - check L2 TLB if available
  if (m_l2_tlb != NULL) {
    // This request missed in L1. Count the L1 miss once per unique request.
    if (is_l1_tlb && count_unique_l1_access) {
      m_miss_count++;
      if (m_enable_dead_entry_stats) record_dead_entry_miss(vpn, cycle);
    }

    // Check L2 TLB
    enum tlb_request_status l2_status = m_l2_tlb->probe(vaddr);
    m_l2_tlb->record_probe(l2_status == TLB_HIT);

    if (l2_status == TLB_HIT) {
      // L2 TLB hit - get translation and fill L1
      new_addr_type ppn = m_l2_tlb->get_ppn(vpn);
      fill_from_l2(vpn, ppn, cycle);
      m_l2_hit_count++;

      // Update L2 TLB access time
      m_l2_tlb->access(vaddr, mf, cycle);

      // Return hit to the caller since translation is available from L2,
      // but for L1 statistics this remains a miss event.
      update_stats(false, true, false, count_unique_l1_access);
      
      // Accumulate reservation latency
      if (mf->get_tlb_request_cycle() > 0) {
         m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
      }
      return return_status(TLB_HIT);
    } else {
      // L2 TLB MISS - forward to L2 to initiate page walk
      // L2 will handle the miss, initiate page walk, and eventually fill both L2 and L1
      // L1 should NEVER initiate page walks when L2 exists - only L2 should
      enum tlb_request_status l2_miss_status = m_l2_tlb->access(vaddr, mf, cycle);
      
      // ALWAYS return after delegating to L2 - L1 never does page walks when L2 exists
      m_stall_count++;
      update_stats(false, true, true, count_unique_l1_access);
      return return_status(l2_miss_status);
    }
  }

  // TLB MISS - MSHR handling (baseline or LATC-compressed)
  if (m_mshrs) {
    latpc_regularity_info reg_info;
    tlb_mshr_table::request_key req_key;
    const bool latc_enabled_here = m_latpc_config.latc_enabled() && m_is_l1_tlb;
    if (m_latpc_config.regularity_detector_enabled() && mf != NULL) {
      reg_info =
          m_latpc_regularity_detector.classify(
              mf->get_inst(), mf->get_access_warp_mask(), vpn,
              m_config.get_page_offset_bits());
      if (latc_enabled_here && reg_info.valid &&
          reg_info.compressible && reg_info.stride != 0 &&
          reg_info.index < 32) {
        req_key.use_compression = true;
        req_key.base_vpn = reg_info.base_vpn;
        req_key.stride = reg_info.stride;
        req_key.index = reg_info.index;
        req_key.valid_mask = reg_info.valid_mask;
      }
    }

    bool mshr_hit = m_mshrs->probe(vpn, req_key);
    if (mshr_hit && m_mshrs->has_request(vpn, mf, req_key)) {
      // Already tracked by this MSHR entry; do not re-merge on retries.
      m_stall_count++;
      update_stats(false, false, true, count_unique_l1_access);
      return return_status(TLB_MISS_PENDING);
    }
    bool mshr_avail = !m_mshrs->full(vpn, req_key);

    if (mshr_hit && mshr_avail) {
      // MSHR HIT: Merge with existing page walk
      m_mshrs->add(vpn, mf, req_key);
      if (req_key.use_compression) {
        m_latpc_compressed_group_merges++;
      }
      m_mshr_hits++;
      if (count_local_counter_event && m_enable_dead_entry_stats)
        record_dead_entry_miss(vpn, cycle);
      if (count_local_counter_event && !is_l1_tlb)
        m_miss_count_since_last_sample++;
      m_stall_count++;
      update_stats(false, false, true, count_unique_l1_access);

      // Accumulate reservation latency (successful entry into MSHR/Miss Queue)
      if (mf->get_tlb_request_cycle() > 0) {
        m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
      }
      if (!is_l1_tlb && mf) m_miss_pc_hist[mf->get_pc()]++;
      return return_status(TLB_MISS_PENDING);

    } else if (!mshr_hit && mshr_avail) {
      // MSHR MISS: Allocate new entry and start page walk
      m_mshrs->add(vpn, mf, req_key);
      if (req_key.use_compression) {
        m_latpc_compressed_group_allocations++;
      }
      if (count_local_counter_event) {
        m_miss_count++;
        if (m_enable_dead_entry_stats) record_dead_entry_miss(vpn, cycle);
        if (!is_l1_tlb) m_miss_count_since_last_sample++;
      }
      if (!is_l1_tlb && mf) m_miss_pc_hist[mf->get_pc()]++;

      // LATP gate: only let the PTW fill multiple VPNs when LATP is on.
      // req_key (for LATC) was already populated from the original reg_info,
      // so it's safe to mask compressibility here without affecting the MSHR.
      latpc_regularity_info walk_info = reg_info;
      if (!m_latpc_config.latp_enabled()) {
        walk_info.compressible = false;
      }

      // Initiate page walk (parallel if enabled, otherwise sequential)
      const unsigned latpc_extra_latency = 0;
      if (m_page_walk_config.is_enabled()) {
        if (m_page_walk_config.is_parallel_walkers_enabled()) {
          // Try parallel walk
          bool success = m_page_walk_tracker.initiate_parallel_walk(
              vpn, mf, cycle, m_page_walk_config, m_config.get_page_size_type(),
              latpc_extra_latency, walk_info);
          if (!success) {
            // Roll back the just-added MSHR entry because no walk was enqueued.
            m_mshrs->remove(vpn, mf, req_key);
            if (!m_is_l1_tlb) {
              m_dead_entry_vpn_set.erase(vpn);
            }
            // Queue full, return stall status
            m_stall_count++;
            update_stats(false, false, true, count_unique_l1_access);
            return return_status(TLB_PAGE_WALK_QUEUE_FULL);
          }
          if (is_shared_l2) {
            // Shared-L2 true misses are misses that actually start a page walk.
            m_forwarded_miss_count++;
            unsigned set_idx = get_set_index(vpn);
            if (set_idx < m_forwarded_set_miss_count.size()) {
              m_forwarded_set_miss_count[set_idx]++;
            }
          }
          emit_latp_trace("issue", cycle, vpn, walk_info,
                          build_latp_fill_vpns(vpn, walk_info));
        } else {
          // Sequential multi-level walk
          m_page_walk_tracker.initiate_multilevel_walk(
              vpn, mf, cycle, m_page_walk_config, m_config.get_page_size_type(),
              latpc_extra_latency, walk_info);
          if (is_shared_l2) {
            m_forwarded_miss_count++;
            unsigned set_idx = get_set_index(vpn);
            if (set_idx < m_forwarded_set_miss_count.size()) {
              m_forwarded_set_miss_count[set_idx]++;
            }
          }
          emit_latp_trace("issue", cycle, vpn, walk_info,
                          build_latp_fill_vpns(vpn, walk_info));
        }
      } else {
        // Legacy single-level walk
        m_page_walk_tracker.initiate_walk(
            vpn, mf, cycle, m_config.get_miss_penalty() + latpc_extra_latency);
        if (is_shared_l2) {
          m_forwarded_miss_count++;
          unsigned set_idx = get_set_index(vpn);
          if (set_idx < m_forwarded_set_miss_count.size()) {
            m_forwarded_set_miss_count[set_idx]++;
          }
        }
        emit_latp_trace("issue", cycle, vpn, walk_info,
                        build_latp_fill_vpns(vpn, walk_info));
      }

      update_stats(false, true, false, count_unique_l1_access);

      // Accumulate reservation latency (successful entry into MSHR/Miss Queue)
      if (mf->get_tlb_request_cycle() > 0) {
        m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
      }
      if (!is_l1_tlb && mf) m_miss_pc_hist[mf->get_pc()]++;
      return return_status(TLB_MISS_PENDING);

    } else {
      // MSHR FULL: Cannot handle this miss now
      if (mshr_hit)
        m_mshr_merge_fail++;
      else
        m_mshr_alloc_fail++;
      m_mshr_fail_stalls++;
      m_stall_count++;
      update_stats(false, false, true, count_unique_l1_access);
      return return_status(TLB_RESERVATION_FAIL);
    }
  } else {
    // Legacy mode: No MSHR, use old page walk tracker coalescing
    latpc_regularity_info reg_info;
    if (m_latpc_config.regularity_detector_enabled() && mf != NULL) {
      reg_info = m_latpc_regularity_detector.classify(
          mf->get_inst(), mf->get_access_warp_mask(), vpn,
          m_config.get_page_offset_bits());
    }
    if (m_page_walk_tracker.is_walk_pending(vpn)) {
      // Add this request to the pending walk
      m_page_walk_tracker.add_pending_request(vpn, mf);
      m_stall_count++;
      update_stats(false, false, true, count_unique_l1_access);
      
      // Accumulate reservation latency
      if (mf->get_tlb_request_cycle() > 0) {
         m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
      }
      return return_status(TLB_MISS_PENDING);
    }

    // New TLB MISS - initiate page walk
    if (count_local_counter_event) {
      m_miss_count++;
      if (m_enable_dead_entry_stats) record_dead_entry_miss(vpn, cycle);
      if (!is_l1_tlb) m_miss_count_since_last_sample++;
    }
    if (!is_l1_tlb && mf) m_miss_pc_hist[mf->get_pc()]++;

    // LATP gate: only let the PTW fill multiple VPNs when LATP is on.
    latpc_regularity_info walk_info = reg_info;
    if (!m_latpc_config.latp_enabled()) {
      walk_info.compressible = false;
    }

    // Initiate page walk (parallel if enabled, otherwise sequential)
    const unsigned latpc_extra_latency = 0;
    if (m_page_walk_config.is_enabled()) {
      if (m_page_walk_config.is_parallel_walkers_enabled()) {
        // Try parallel walk
        bool success = m_page_walk_tracker.initiate_parallel_walk(
            vpn, mf, cycle, m_page_walk_config, m_config.get_page_size_type(),
            latpc_extra_latency, walk_info);
        if (!success) {
          // Queue full, return stall status
          m_stall_count++;
          update_stats(false, false, true, count_unique_l1_access);
          return return_status(TLB_PAGE_WALK_QUEUE_FULL);
        }
        emit_latp_trace("issue", cycle, vpn, walk_info,
                        build_latp_fill_vpns(vpn, walk_info));
      } else {
        // Sequential multi-level walk
        m_page_walk_tracker.initiate_multilevel_walk(
            vpn, mf, cycle, m_page_walk_config, m_config.get_page_size_type(),
            latpc_extra_latency, walk_info);
        emit_latp_trace("issue", cycle, vpn, walk_info,
                        build_latp_fill_vpns(vpn, walk_info));
      }
    } else {
      // Legacy single-level walk
      m_page_walk_tracker.initiate_walk(
          vpn, mf, cycle, m_config.get_miss_penalty() + latpc_extra_latency);
      emit_latp_trace("issue", cycle, vpn, walk_info,
                      build_latp_fill_vpns(vpn, walk_info));
    }

    update_stats(false, true, false, count_unique_l1_access);
    
    // Accumulate reservation latency
    if (mf->get_tlb_request_cycle() > 0) {
       m_total_tlb_reservation_cycles += (cycle - mf->get_tlb_request_cycle());
    }
    return return_status(TLB_MISS);
  }
}

void tlb_tag_array::emit_mem_request_trace(new_addr_type vaddr, mem_fetch *mf,
                                           unsigned long long cycle) {
  if (!m_mem_req_trace_fp && !m_mem_req_trace_gzfp) {
    return;
  }

  unsigned request_uid = 0;
  unsigned warp_id = 0;
  unsigned inst_uid = 0;
  unsigned long long pc = 0;
  bool is_load = false;
  bool is_store = false;

  if (mf != NULL) {
    request_uid = mf->get_request_uid();
    warp_id = mf->get_wid();
    pc = mf->get_pc();
    const warp_inst_t &inst = mf->get_inst();
    inst_uid = inst.get_uid();
    if (!inst.empty()) {
      is_load = inst.is_load();
      is_store = inst.is_store();
    }
  }

  const new_addr_type vpn = get_vpn(vaddr);
  bool has_pfn = false;
  new_addr_type pfn = 0;
  int entry_idx = find_entry(vpn);
  if (entry_idx >= 0) {
    pfn = m_entries[entry_idx].m_ppn;
    has_pfn = true;
  }
  bool has_paddr = false;
  new_addr_type paddr = 0;
  if (has_pfn) {
    paddr = (pfn << m_config.get_page_offset_bits()) | get_page_offset(vaddr);
    has_paddr = true;
  }
  char pfn_str[32];
  char paddr_str[32];
  if (has_pfn) {
    snprintf(pfn_str, sizeof(pfn_str), "0x%llx", (unsigned long long)pfn);
  } else {
    snprintf(pfn_str, sizeof(pfn_str), "-");
  }
  if (has_paddr) {
    snprintf(paddr_str, sizeof(paddr_str), "0x%llx", (unsigned long long)paddr);
  } else {
    snprintf(paddr_str, sizeof(paddr_str), "-");
  }

  char line[512];
  snprintf(line, sizeof(line),
           "%llu,%u,%u,%u,%u,0x%llx,0x%llx,0x%llx,%s,%s,%u,%u\n", cycle, m_core_id,
           request_uid, warp_id, inst_uid, pc, (unsigned long long)vpn,
           (unsigned long long)vaddr, pfn_str, paddr_str, is_load ? 1 : 0,
           is_store ? 1 : 0);

  if (m_mem_req_trace_use_gzip) {
    gzputs(m_mem_req_trace_gzfp, line);
  } else {
    fputs(line, m_mem_req_trace_fp);
  }
}

void tlb_tag_array::emit_l1_access_trace(
    new_addr_type vaddr, mem_fetch *mf, unsigned long long cycle,
    enum tlb_request_status classification_status,
    enum tlb_request_status state_status) {
  if (!m_l1_trace_fp && !m_l1_trace_gzfp) {
    return;
  }

  unsigned request_uid = 0;
  unsigned warp_id = 0;
  unsigned inst_uid = 0;
  unsigned long long pc = 0;
  bool is_load = false;
  bool is_store = false;

  if (mf != NULL) {
    request_uid = mf->get_request_uid();
    warp_id = mf->get_wid();
    pc = mf->get_pc();
    const warp_inst_t &inst = mf->get_inst();
    inst_uid = inst.get_uid();
    if (!inst.empty()) {
      is_load = inst.is_load();
      is_store = inst.is_store();
    }
  }

  bool has_paddr = false;
  new_addr_type paddr = 0;
  bool has_pfn = false;
  new_addr_type pfn = 0;
  if (state_status == TLB_HIT) {
    int entry_idx = find_entry(get_vpn(vaddr));
    if (entry_idx >= 0) {
      const new_addr_type ppn = m_entries[entry_idx].m_ppn;
      pfn = ppn;
      has_pfn = true;
      paddr = (ppn << m_config.get_page_offset_bits()) | get_page_offset(vaddr);
      has_paddr = true;
    }
  }

  char line[512];
  char pfn_str[32];
  char paddr_str[32];
  const new_addr_type vpn = get_vpn(vaddr);
  if (has_pfn) {
    snprintf(pfn_str, sizeof(pfn_str), "0x%llx", (unsigned long long)pfn);
  } else {
    snprintf(pfn_str, sizeof(pfn_str), "-");
  }
  if (has_paddr) {
    snprintf(paddr_str, sizeof(paddr_str), "0x%llx",
             (unsigned long long)paddr);
  } else {
    snprintf(paddr_str, sizeof(paddr_str), "-");
  }
  snprintf(line, sizeof(line),
           "%llu,%u,%s,%u,%u,%u,0x%llx,%s,%s,0x%llx,0x%llx,%s,%s,%u,%u\n", cycle,
           m_core_id, m_name.c_str(), request_uid, warp_id, inst_uid, pc,
           tlb_trace_classification_str(classification_status),
           tlb_trace_state_str(state_status),
           (unsigned long long)vpn, (unsigned long long)vaddr, pfn_str,
           paddr_str, is_load ? 1 : 0, is_store ? 1 : 0);

  if (m_l1_trace_use_gzip) {
    gzputs(m_l1_trace_gzfp, line);
  } else {
    fputs(line, m_l1_trace_fp);
  }
}

void tlb_tag_array::emit_latp_trace(
    const char *phase, unsigned long long cycle, new_addr_type walk_vpn,
    const latpc_regularity_info &info,
    const std::vector<new_addr_type> &fill_vpns) {
  if (!m_latp_trace_fp) {
    return;
  }
  if (!latp_walk_enabled(info)) {
    return;
  }

  const std::string slots = join_pt_slots(fill_vpns);
  const std::string vpns = join_vpns_hex(fill_vpns);
  char line[2048];
  snprintf(line, sizeof(line),
           "%llu,%u,%s,%s,0x%llx,0x%llx,%d,%u,0x%x,%zu,%s,%s\n", cycle,
           m_core_id, m_name.c_str(), phase, (unsigned long long)walk_vpn,
           (unsigned long long)info.base_vpn, info.stride, info.index,
           info.valid_mask, fill_vpns.size(), slots.c_str(), vpns.c_str());
  fputs(line, m_latp_trace_fp);
  fflush(m_latp_trace_fp);
}

new_addr_type tlb_tag_array::translate(new_addr_type vaddr) const {
  new_addr_type vpn = get_vpn(vaddr);
  new_addr_type offset = get_page_offset(vaddr);

  // Find entry in TLB
  int entry_idx = find_entry(vpn);

  if (entry_idx >= 0) {
    // Get physical page number from TLB
    new_addr_type ppn = m_entries[entry_idx].m_ppn;
    // Combine PPN with offset to get physical address (using bit shift)
    return (ppn << m_config.get_page_offset_bits()) | offset;
  }

  // Should not happen - translate should only be called after TLB hit
  fprintf(stderr,
          "ERROR: TLB translate called for VPN 0x%llx not in TLB (core %u)\n",
          (unsigned long long)vpn, m_core_id);
  assert(0);
  return vaddr;
}

new_addr_type tlb_tag_array::get_ppn(new_addr_type vpn) const {
  int entry_idx = find_entry(vpn);
  if (entry_idx >= 0) {
    return m_entries[entry_idx].m_ppn;
  }

  // VPN not found
  fprintf(stderr,
          "ERROR: TLB get_ppn called for VPN 0x%llx not in TLB (core %u)\n",
          (unsigned long long)vpn, m_core_id);
  assert(0);
  return 0;
}

void tlb_tag_array::fill(new_addr_type vpn, new_addr_type ppn,
                         unsigned long long cycle) {
  // Check if entry already exists (shouldn't happen)
  int entry_idx = find_entry(vpn);
  if (entry_idx >= 0) {
    // Update existing entry
    m_entries[entry_idx].m_ppn = ppn;
    m_entries[entry_idx].m_last_access_time = cycle;
    return;
  }

  // O3: this install completes a dead-entry miss walk only if the VPN is
  // tracked in m_dead_entry_vpn_set (L2 only; L1 never tracks this).
  bool is_dead_entry_completion =
      !m_is_l1_tlb && (m_dead_entry_vpn_set.count(vpn) > 0);
  // Counting Bloom filter: remove VPN now that it is back in the TLB.

  allocate_entry(vpn, ppn, cycle, is_dead_entry_completion);
}

void tlb_tag_array::fill_from_l2(new_addr_type vpn, new_addr_type ppn,
                                 unsigned long long cycle) {
  // Fill L1 TLB from L2 (no page walk needed); never a dead-entry completion.
  allocate_entry(vpn, ppn, cycle, false);
}

void tlb_tag_array::cycle(unsigned long long current_cycle) {
  m_current_cycle = current_cycle;

  // S6: insert-count-based Bloom filter reset (L2 only).
  // Resets after k_bloom_reset_inserts evictions instead of a fixed cycle count.
  // Bounds FP rate regardless of workload eviction rate — prevents saturation
  // in high-eviction workloads (e.g. fdtd2d: 23,100 inserts per 500K cycles).
  if (!m_is_l1_tlb && m_bloom_inserts >= k_bloom_reset_inserts) {
    bloom_reset(current_cycle);
  }

  // Replenish TLB port bandwidth
  if (m_bandwidth_mgmt) {
    m_bandwidth_mgmt->replenish();
  }

  // Process page walks
  std::list<completed_page_walk> completed_walks =
      m_page_walk_tracker.cycle(current_cycle);
  // Track global translation-latency candidates from L2 if present; otherwise L1.
  bool track_translation_latency = false;
  if (m_is_l2_tlb_4kb_shared) {
    track_translation_latency = true;
  } else if (m_is_l1_tlb_4kb && m_l2_tlb == NULL) {
    track_translation_latency = true;
  }

  if (m_stats && track_translation_latency &&
      m_stats->m_num_tlb_page_walk_service_cycles &&
      m_stats->m_num_tlb_page_walk_queue_cycles &&
      m_stats->m_num_tlb_reservation_cycles) {
    unsigned long long total_walk_service_cycles =
        m_page_walk_tracker.get_total_walk_service_time();
    unsigned long long total_queue_latency_cycles =
        m_page_walk_tracker.m_total_queue_latency;
    unsigned long long total_tlb_reservation_cycles =
        m_total_tlb_reservation_cycles;

    if (total_walk_service_cycles >= m_last_total_walk_service_cycles) {
      m_stats->m_num_tlb_page_walk_service_cycles[m_core_id] +=
          (total_walk_service_cycles - m_last_total_walk_service_cycles);
    }
    if (total_queue_latency_cycles >= m_last_total_queue_latency_cycles) {
      m_stats->m_num_tlb_page_walk_queue_cycles[m_core_id] +=
          (total_queue_latency_cycles - m_last_total_queue_latency_cycles);
    }
    if (total_tlb_reservation_cycles >= m_last_total_tlb_reservation_cycles) {
      unsigned long long delta =
          total_tlb_reservation_cycles - m_last_total_tlb_reservation_cycles;
      m_stats->m_num_tlb_reservation_cycles[m_core_id] += delta;
      if (m_stats->m_num_l2_tlb_reservation_cycles &&
          m_is_l2_tlb_4kb_shared) {
        m_stats->m_num_l2_tlb_reservation_cycles[m_core_id] += delta;
      } else if (m_stats->m_num_l1_tlb_reservation_cycles &&
                 m_is_l1_tlb_4kb) {
        m_stats->m_num_l1_tlb_reservation_cycles[m_core_id] += delta;
      }
    }

    m_last_total_walk_service_cycles = total_walk_service_cycles;
    m_last_total_queue_latency_cycles = total_queue_latency_cycles;
    m_last_total_tlb_reservation_cycles = total_tlb_reservation_cycles;
  }

  // Track L1 reservation cycles separately when L2 is present (L1 stats not
  // included in global translation latency tracking in that case).
  if (m_stats && m_l2_tlb != NULL && m_is_l1_tlb_4kb &&
      m_stats->m_num_l1_tlb_reservation_cycles) {
    unsigned long long total_tlb_reservation_cycles =
        m_total_tlb_reservation_cycles;
    if (total_tlb_reservation_cycles >= m_last_total_tlb_reservation_cycles) {
      m_stats->m_num_l1_tlb_reservation_cycles[m_core_id] +=
          (total_tlb_reservation_cycles - m_last_total_tlb_reservation_cycles);
    }
    m_last_total_tlb_reservation_cycles = total_tlb_reservation_cycles;
  }

  // Track L2 port-busy cycles separately (shared L2 only)
  if (m_stats && m_is_l2_tlb_4kb_shared &&
      m_stats->m_num_l2_tlb_port_busy_cycles) {
    unsigned long long total_port_stalls = m_port_stalls;
    if (total_port_stalls >= m_last_total_port_stalls) {
      m_stats->m_num_l2_tlb_port_busy_cycles[m_core_id] +=
          (total_port_stalls - m_last_total_port_stalls);
    }
    m_last_total_port_stalls = total_port_stalls;
  }

  if (m_stats && m_is_l2_tlb_4kb_shared &&
      m_stats->m_num_l2_tlb_mshr_fail_cycles) {
    unsigned long long total_mshr_fail_stalls = m_mshr_fail_stalls;
    if (total_mshr_fail_stalls >= m_last_total_mshr_fail_stalls) {
      m_stats->m_num_l2_tlb_mshr_fail_cycles[m_core_id] +=
          (total_mshr_fail_stalls - m_last_total_mshr_fail_stalls);
    }
    m_last_total_mshr_fail_stalls = total_mshr_fail_stalls;
  }

  if (m_stats && m_is_l1_tlb_4kb &&
      m_stats->m_num_l1_tlb_mshr_fail_cycles) {
    unsigned long long total_mshr_fail_stalls = m_mshr_fail_stalls;
    if (total_mshr_fail_stalls >= m_last_total_mshr_fail_stalls) {
      m_stats->m_num_l1_tlb_mshr_fail_cycles[m_core_id] +=
          (total_mshr_fail_stalls - m_last_total_mshr_fail_stalls);
    }
    m_last_total_mshr_fail_stalls = total_mshr_fail_stalls;
  }

  // Fill TLB for completed page walks
  for (std::list<completed_page_walk>::const_iterator it =
           completed_walks.begin();
       it != completed_walks.end(); ++it) {
    const completed_page_walk &completed_walk = *it;
    const size_t fill_count = completed_walk.fill_vpns.size();
    emit_latp_trace("complete", current_cycle, completed_walk.walk_vpn,
                    completed_walk.latp_info, completed_walk.fill_vpns);

    // Only accumulate LATPC walk stats when a LATPC mode is active;
    // otherwise these counters pollute the LATPC stats block in baseline
    // (non-LATPC) runs.
    if (m_latpc_config.latp_enabled() || m_latpc_config.latc_enabled()) {
      m_latpc_completed_walks++;
      m_latpc_total_fill_vpns += fill_count;
      m_latpc_demand_fills++;
      if (fill_count > 1) {
        m_latpc_completed_expanded_walks++;
        m_latpc_prefetch_fills += (fill_count - 1);
      }
    }

    for (size_t fill_idx = 0; fill_idx < fill_count; ++fill_idx) {
      new_addr_type fill_vpn = completed_walk.fill_vpns[fill_idx];
      new_addr_type ppn = simulate_translation(fill_vpn);

      fill(fill_vpn, ppn, current_cycle);

      if (m_l2_tlb != NULL) {
        m_l2_tlb->fill(fill_vpn, ppn, current_cycle);
      }

      if (fill_idx == 0 && !m_is_l1_tlb) {
        m_dead_entry_vpn_set.erase(fill_vpn);
      }

      // S7: CTF (Contiguous TLB Fill) — install spatially-adjacent entries.
      // On PTW completion for VPN v -> PPN p, also install v+1->p+1, ..., v+N-1->p+N-1.
      // Exploits cudaMalloc physical contiguity: GPU arrays are contiguous in PA space.
      // Reactive (fires on demand miss), zero prediction cost, no misprediction recovery.
      // Only applies to L2 TLB (which owns the PTW); L1 is filled via fill_from_l2.
      //
      // Eviction-safe CTF: before installing a CTF neighbor, verify that the target
      // set has either (a) an invalid (free) slot or (b) an existing CTF-marked entry
      // that can serve as the victim.  If neither exists, the set is fully occupied by
      // demand entries and we skip the fill to avoid demand-entry eviction.
      // CTF entries are installed with timestamp=0 so they are always LRU relative to
      // demand entries and are the first to be reclaimed by future demand or CTF fills.
      if (fill_idx == 0 && m_ctf_enabled && !m_is_l1_tlb) {
        for (unsigned i = 1; i < m_ctf_n; i++) {
          new_addr_type neighbor_vpn = fill_vpn + i;
          new_addr_type neighbor_ppn = ppn + i;
          // Skip if neighbor already present — avoid redundant eviction of live entries
          if (find_entry(neighbor_vpn) >= 0) continue;
          // Pre-check: only install if there is a strictly free (invalid) slot.
          // Allowing CTF→CTF evictions (old: || m_is_ctf_fill) caused 99.9% of all
          // CTF evictions to be CTF→CTF in capacity-bound workloads like mvt, with 0%
          // hit rate. Each CTF→CTF eviction seeds the evicted VPN as a dead-entry
          // candidate, creating an oscillation (protect→expire→re-seed→re-protect) that
          // prevents O3 from settling the TLB. Restricting to invalid-only stops this.
          unsigned nb_set = get_set_index(neighbor_vpn);
          bool ctf_victim_available = false;
          for (unsigned w = 0; w < m_config.get_num_ways(); w++) {
            unsigned idx = get_entry_index(nb_set, w);
            if (!m_entries[idx].m_valid) {
              ctf_victim_available = true;
              break;
            }
          }
          if (!ctf_victim_available) continue;  // No free slot — skip to avoid CTF→CTF churn
          // Install with timestamp=0 so CTF entries are LRU relative to demand entries.
          allocate_entry(neighbor_vpn, neighbor_ppn, 0, false, true);
          m_ctf_fills++;
        }
      }
    }

    // Paper §5.3 / Algorithm 1: each PTE return is one Erase keyed on its
    // own VPN. When LATP is active, a single PTW walk fills multiple PTEs
    // (fill_vpns), and EVERY one of them may correspond to a still-set
    // Valid Mask bit in a compressed L1 MSHR entry. Notifying only the
    // primary walk_vpn would leave sibling indices stuck — which orphan
    // recovery would then have to clean up (the nw-rodinia symptom).
    // When LATP is off, fill_count == 1 with fill_vpns[0] == walk_vpn,
    // so the legacy single-notify path is preserved.
    if (m_mshrs) {
      if (m_latpc_config.latp_enabled()) {
        for (size_t fill_idx = 0; fill_idx < fill_count; ++fill_idx) {
          const new_addr_type fv = completed_walk.fill_vpns[fill_idx];
          if (m_mshrs->probe(fv)) {
            m_mshrs->mark_ready(fv);
          }
        }
      } else if (m_mshrs->probe(completed_walk.walk_vpn)) {
        m_mshrs->mark_ready(completed_walk.walk_vpn);
      }
    }

    // Note: The waiting mem_fetch requests are handled by the caller
    // (ldst_unit), which will retry the TLB access next cycle
  }

  // Proactive L1 MSHR orphan recovery.
  // When a TLB port is starved (e.g., banks 0/1 always take both ports before
  // bank 2 gets one), a pending MSHR entry can never be checked via access().
  // Run the check here in cycle() — no port reservation needed.
  // Case A: L2 already has the translation → fill L1 and mark MSHR ready.
  // Case B: L2 has no walk and no MSHR → re-forward to restart the walk.
  if (m_mshrs && m_l2_tlb != NULL) {
    for (new_addr_type pv : m_mshrs->get_pending_vpns()) {
      const new_addr_type pvaddr = pv << m_config.get_page_offset_bits();
      const enum tlb_request_status l2_probe = m_l2_tlb->probe(pvaddr);
      if (l2_probe == TLB_HIT) {
        const new_addr_type ppn = m_l2_tlb->get_ppn(pv);
        fill_from_l2(pv, ppn, current_cycle);
        m_l2_hit_count++;
        m_mshrs->mark_ready(pv);
      } else {
        const bool l2_has_walk =
            m_l2_tlb->m_page_walk_tracker.is_walk_pending(pv);
        const bool l2_has_mshr =
            (m_l2_tlb->m_mshrs != NULL) && m_l2_tlb->m_mshrs->probe(pv);
        if (!l2_has_walk && !l2_has_mshr) {
          mem_fetch *orphan_mf = m_mshrs->peek_request(pv);
          if (orphan_mf != NULL) {
            m_l2_tlb->access(pvaddr, orphan_mf, current_cycle);
          }
        }
      }
    }
  }

  // Compressed-MSHR (LATC) orphan recovery — safety net.
  //
  // After the per-index Erase refactor (paper §5.3 Algorithm 1), each PTW
  // response routes back to its compressed entry via the participating VPN
  // map and clears just one Valid Mask bit. True orphans (L2 dropped a
  // response or never received one) should be rare; this sweep catches
  // them and unsticks the entry so LDST can re-issue. LATC is intentionally
  // L1-only; L2 MSHRs remain baseline as described in the LATPC paper.
  if (m_mshrs && m_latpc_config.latc_enabled() && m_is_l1_tlb) {
    std::vector<new_addr_type> orphan_candidates =
        m_mshrs->get_pending_compressed_walk_vpns();
    for (new_addr_type walk_vpn : orphan_candidates) {
      const new_addr_type vaddr =
          walk_vpn << m_config.get_page_offset_bits();
      bool is_orphan = false;
      if (m_l2_tlb != NULL) {
        // L1 TLB path: defer to L2 backend state.
        const enum tlb_request_status l2_probe = m_l2_tlb->probe(vaddr);
        if (l2_probe == TLB_HIT) {
          const new_addr_type ppn = m_l2_tlb->get_ppn(walk_vpn);
          fill_from_l2(walk_vpn, ppn, current_cycle);
          m_l2_hit_count++;
          m_mshrs->mark_ready(walk_vpn);
        } else {
          const bool l2_has_walk =
              m_l2_tlb->m_page_walk_tracker.is_walk_pending(walk_vpn);
          const bool l2_has_mshr = (m_l2_tlb->m_mshrs != NULL) &&
                                    m_l2_tlb->m_mshrs->probe(walk_vpn);
          if (!l2_has_walk && !l2_has_mshr) {
            is_orphan = true;
          }
        }
      }
      if (is_orphan) {
        m_mshrs->force_clear_compressed_walk_vpn(walk_vpn);
        m_latpc_compressed_orphan_clears++;
      }
    }
  }

  // Process ready MSHR entries (release completed requests)
  if (m_mshrs) {
    while (m_mshrs->access_ready()) {
      mem_fetch *mf = m_mshrs->next_access();
      // Request can retry TLB access next cycle
      // The mem_fetch is returned to the caller via retry logic
      (void)mf;  // Suppress unused variable warning
    }
  }
}

void tlb_tag_array::print(FILE *fp) const {
  // Shared TLBs are global structures, so avoid showing a misleading core id.
  const std::string kernel_uid =
      (m_stats ? m_stats->get_current_kernel_uid() : "");
  if (m_has_shared) {
    if (!kernel_uid.empty()) {
      fprintf(fp,
              "\n============= %s Statistics for kernel-%s =============\n",
              m_name.c_str(), kernel_uid.c_str());
    } else {
      fprintf(fp, "\n============= %s Statistics =============\n",
              m_name.c_str());
    }
  } else {
    if (!kernel_uid.empty()) {
      fprintf(fp,
              "\n============= %s Statistics (Kernel %s, Core %u) =============\n",
              m_name.c_str(), kernel_uid.c_str(), m_core_id);
    } else {
      fprintf(fp, "\n============= %s Statistics (Core %u) =============\n",
              m_name.c_str(), m_core_id);
    }
  }
  const bool use_forwarded_l2_counters =
      m_has_l2_tlb_prefix &&
      m_has_shared;
  const unsigned long long accesses_to_print =
      use_forwarded_l2_counters ? m_forwarded_access_count : m_access_count;
  const unsigned long long hits_to_print =
      use_forwarded_l2_counters
          ? (m_forwarded_access_count >= m_forwarded_miss_count
                 ? (m_forwarded_access_count - m_forwarded_miss_count)
                 : 0)
          : m_hit_count;
  const unsigned long long misses_to_print =
      use_forwarded_l2_counters ? m_forwarded_miss_count : m_miss_count;
  unsigned valid_entries = 0;
  for (unsigned i = 0; i < m_entries.size(); i++) {
    if (m_entries[i].m_valid) valid_entries++;
  }

  fprintf(fp, "Total Accesses:  %llu\n", accesses_to_print);
  fprintf(fp, "Total Hits:      %llu\n", hits_to_print);
  fprintf(fp, "Total Misses:    %llu\n", misses_to_print);
  fprintf(fp, "Total Stalls:    %llu\n", m_stall_count);

  if (m_l2_tlb != NULL) {
    fprintf(fp, "L2 Hits:         %llu\n", m_l2_hit_count);
  }

  if (accesses_to_print > 0) {
    float hit_rate = (float)hits_to_print / (float)accesses_to_print;
    float miss_rate = (float)misses_to_print / (float)accesses_to_print;
    fprintf(fp, "Hit Rate:        %.4f (%.2f%%)\n", hit_rate,
            hit_rate * 100.0f);
    fprintf(fp, "Miss Rate:       %.4f (%.2f%%)\n", miss_rate,
            miss_rate * 100.0f);
    fprintf(fp, "Occupancy:       %u / %u (%.2f%%)\n", valid_entries,
            m_config.get_num_entries(),
            (float)valid_entries / (float)m_config.get_num_entries() * 100.0f);

    // Forwarded-request normalized miss metrics for shared L2 TLB.
    // This captures "L2 TLB misses per forwarded memory request from L1".
    if (use_forwarded_l2_counters) {
      double misses_per_forwarded_req =
          (double)misses_to_print / (double)accesses_to_print;
      double misses_per_kilo_forwarded_req =
          misses_per_forwarded_req * 1000.0;
      fprintf(fp, "TLB_MemReq:      %llu\n", accesses_to_print);
      fprintf(fp, "Misses/ForwardedReq: %.6f\n", misses_per_forwarded_req);
      fprintf(fp, "MPKFR (L2):      %.4f\n", misses_per_kilo_forwarded_req);

    }

    if (m_l2_tlb != NULL && misses_to_print > 0) {
      float l2_hit_rate = (float)m_l2_hit_count / (float)misses_to_print;
      fprintf(fp, "L2 Hit Rate:     %.4f (%.2f%%) [of L1 misses]\n",
              l2_hit_rate, l2_hit_rate * 100.0f);
    }

    if (m_enable_dead_entry_stats && m_dead_entry_miss_count > 0) {
      static const char *k_dead_entry_bin_labels[8] = {
          "[0,99]",        "[100,999]",      "[1k,9.9k]",
          "[10k,99k]",     "[100k,999k]",    "[1M,9.9M]",
          "[10M,99.9M]",   "[100M,+inf)"};
      // Denominator includes MSHR merges so L2 dead-entry ratio accounts for
      // all tag-array misses (new walks + coalesced requests), matching L1
      // hierarchical path behavior where dead-entry fires before the MSHR check.
      const unsigned long long dead_denom = misses_to_print + m_mshr_hits;
      const double dead_ratio =
          (dead_denom > 0)
              ? ((double)m_dead_entry_miss_count / (double)dead_denom)
              : 0.0;
      const double avg_delta =
          (m_dead_entry_miss_count > 0)
              ? ((double)m_dead_entry_delta_sum /
                 (double)m_dead_entry_miss_count)
              : 0.0;
      const char *lvl = m_is_l1_tlb ? "L1" : "L2";

      fprintf(fp, "\n%s Dead Entry Miss Statistics:\n", lvl);
      fprintf(fp, "  %sDeadEntryMisses: %llu\n", lvl, m_dead_entry_miss_count);
      fprintf(fp, "  %sDeadEntryMissDenom: %llu (misses=%llu mshr_merges=%llu)\n",
              lvl, dead_denom, misses_to_print, m_mshr_hits);
      fprintf(fp, "  %sDeadEntryMissRatio: %.4f (%.2f%% of tag-array misses)\n",
              lvl, dead_ratio, dead_ratio * 100.0);
      fprintf(fp, "  %sDeadEntryDeltaAvgCycles: %.2f\n", lvl, avg_delta);
      fprintf(fp, "  %sDeadEntryDeltaHistogram:\n", lvl);
      for (unsigned i = 0; i < m_dead_entry_delta_histogram.size() && i < 8; i++) {
        fprintf(fp, "    %s: %llu\n", k_dead_entry_bin_labels[i],
                m_dead_entry_delta_histogram[i]);
      }
    }

    if (!m_is_l1_tlb && m_enable_dead_entry_protection) {
      fprintf(fp, "\n--- Dead-Entry Eviction Protection (O3) ---\n");
      fprintf(fp, "DeadEntryProtectionEnabled: %d\n", (int)m_enable_dead_entry_protection);
      fprintf(fp, "DeadEntryProtectionMode: %s\n",
              m_dead_entry_use_event_count ? "event_count" : "cycle_deadline");
      if (m_dead_entry_use_event_count) {
        fprintf(fp, "DeadEntryProtectEvents: %u\n", m_dead_entry_protect_events);
      } else {
        fprintf(fp, "DeadEntryProtectionCycles: %u\n", m_dead_entry_protect_cycles);
      }
      fprintf(fp, "DeadEntryProtectionSkips: %llu\n", m_dead_entry_protection_skip_count);
      fprintf(fp, "BloomBits: %u  BloomK: %u  HardwareCost: %uB\n",
              m_bloom_bits_count, k_bloom_k, m_bloom_bits_count / 8);
      fprintf(fp, "BloomInserts: %llu  BloomQueries: %llu  BloomHits: %llu  BloomResets: %llu\n",
              m_bloom_inserts, m_bloom_queries, m_bloom_hits, m_bloom_resets);
    }

    if (!m_is_l1_tlb && m_ctf_enabled) {
      fprintf(fp, "\n--- Contiguous TLB Fill (CTF / S7) ---\n");
      fprintf(fp, "CTFEnabled: 1  CTFN: %u\n", m_ctf_n);
      fprintf(fp, "CTFFills: %llu\n", m_ctf_fills);
      fprintf(fp, "CTFHits: %llu  (%.1f%% of fills)\n",
              m_ctf_hits,
              m_ctf_fills > 0 ? 100.0 * m_ctf_hits / m_ctf_fills : 0.0);
      fprintf(fp, "CTFDemandEvictions: %llu  CTFCTFEvictions: %llu\n",
              m_ctf_demand_evictions, m_ctf_ctf_evictions);
    }

    if (m_stats && use_forwarded_l2_counters) {
      // LatPC convention: count MSHR-coalesced retries as misses (misses + m_mshr_hits).
      const unsigned long long latpc_misses = misses_to_print + m_mshr_hits;

      unsigned long long total_thread_mem_insts =  m_stats->get_total_thread_mem_insts();
      if (total_thread_mem_insts > 0) {
        double mpki_mem_inst =
            (double)misses_to_print / (double)total_thread_mem_insts * 1000.0;
        fprintf(fp, "L2_TLB_MPKI_MemInst: %.4f\n", mpki_mem_inst);
        fprintf(fp, "L2_TLB_MPKI_MemInst_Denom: %llu\n",
                total_thread_mem_insts);
        double mpki_mem_inst_latpc =
            (double)latpc_misses / (double)total_thread_mem_insts * 1000.0;
        fprintf(fp, "L2_TLB_MPKI_MemInst_LatPC: %.4f  (misses+mshr_hits=%llu)\n",
                mpki_mem_inst_latpc, latpc_misses);
      }

      unsigned long long total_gpu_insn = m_stats->get_gpu_tot_sim_insn();
      if (total_gpu_insn > 0) {
        double mpki_gpu =  (double)misses_to_print / (double)total_gpu_insn * 1000.0;
        fprintf(fp, "MPKI: %.4f\n", mpki_gpu);
        fprintf(fp, "MPKI_Denom_GpuTotSimInsn: %llu\n", total_gpu_insn);
        double mpki_gpu_latpc =
            (double)latpc_misses / (double)total_gpu_insn * 1000.0;
        fprintf(fp, "MPKI_LatPC: %.4f  (misses+mshr_hits=%llu)\n",
                mpki_gpu_latpc, latpc_misses);
      }

      unsigned long long total_thread_insts = m_stats->get_total_thread_insts();
      if (total_thread_insts > 0) {
        double mpki = (double)misses_to_print / (double)total_thread_insts * 1000.0;
        fprintf(fp, "MPKI_thread_insts: %.4f\n", mpki);
        fprintf(fp, "MPKI_Denom_thread_Insts: %llu\n", total_thread_insts);
        double mpki_thread_latpc =
            (double)latpc_misses / (double)total_thread_insts * 1000.0;
        fprintf(fp, "MPKI_thread_insts_LatPC: %.4f  (misses+mshr_hits=%llu)\n",
                mpki_thread_latpc, latpc_misses);
      }

      // Warp-level (SASS) instruction denominator. This matches the LATPC
      // paper's Table 3 convention: for nw-2048 (identical input), misses /
      // warp insts gives 68.3 vs the paper's 66.26, whereas thread-level
      // denominators understate MPKI by the active-threads-per-warp factor
      // (16x for nw, 32x for full-warp workloads).
      unsigned long long total_warp_insts = m_stats->get_total_warp_insts();
      if (total_warp_insts > 0) {
        double mpki_warp =
            (double)misses_to_print / (double)total_warp_insts * 1000.0;
        fprintf(fp, "MPKI_warp_insts: %.4f\n", mpki_warp);
        fprintf(fp, "MPKI_Denom_warp_Insts: %llu\n", total_warp_insts);
        double mpki_warp_latpc =
            (double)latpc_misses / (double)total_warp_insts * 1000.0;
        fprintf(fp, "MPKI_warp_insts_LatPC: %.4f  (misses+mshr_hits=%llu)\n",
                mpki_warp_latpc, latpc_misses);
      }
    }

    // Per-PC miss attribution (top 32), for joining against trace-level
    // instruction classification (affine vs indirect).
    if (!m_miss_pc_hist.empty()) {
      std::vector<std::pair<unsigned long long, new_addr_type>> v;
      for (const auto &kv : m_miss_pc_hist) v.push_back({kv.second, kv.first});
      std::sort(v.rbegin(), v.rend());
      unsigned long long tot = 0;
      for (const auto &p : v) tot += p.first;
      fprintf(fp, "L2_TLB_MissPC_Total: %llu (unique PCs: %zu)\n", tot, v.size());
      for (size_t i = 0; i < v.size() && i < 32; i++) {
        fprintf(fp, "L2_TLB_MissPC: 0x%llx %llu (%.2f%%)\n",
                (unsigned long long)v[i].second, v[i].first,
                100.0 * v[i].first / tot);
      }
    }
  }

  fprintf(fp, "Num Entries:     %u\n", m_config.get_num_entries());

  // Print set-associative configuration
  if (m_config.is_fully_associative()) {
    fprintf(fp, "Associativity:   Fully Associative (%u ways)\n",
            m_config.get_num_entries());
  } else {
    fprintf(fp, "Associativity:   %u-way Set-Associative\n",
            m_config.get_num_ways());
    fprintf(fp, "Num Sets:        %u\n", m_config.get_num_sets());
    fprintf(fp, "Ways per Set:    %u\n", m_config.get_num_ways());
  }

  fprintf(fp, "Page Size:       %u KB (%u bytes)\n",
          m_config.get_page_size_KB(), m_config.get_page_size_bytes());
  fprintf(fp, "Lookup Latency:  %u cycles\n", m_config.get_lookup_latency());
  fprintf(fp, "Miss Penalty:    %u cycles\n", m_config.get_miss_penalty());

  if (use_forwarded_l2_counters) {
    fprintf(fp, "\nPer-Set Forwarded Stats:\n");
    for (unsigned set = 0; set < m_forwarded_set_access_count.size(); set++) {
      const unsigned long long set_accesses = m_forwarded_set_access_count[set];
      const unsigned long long set_misses =
          (set < m_forwarded_set_miss_count.size())
              ? m_forwarded_set_miss_count[set]
              : 0;
      const unsigned long long set_hits =
          (set_accesses >= set_misses) ? (set_accesses - set_misses) : 0;
      const double set_hit_rate =
          (set_accesses > 0) ? ((double)set_hits / (double)set_accesses) : 0.0;
      const double set_miss_rate =
          (set_accesses > 0) ? ((double)set_misses / (double)set_accesses) : 0.0;
      fprintf(fp,
              "  Set[%u]: Accesses=%llu Hits=%llu Misses=%llu "
              "HitRate=%.2f%% MissRate=%.2f%%\n",
              set, set_accesses, set_hits, set_misses, set_hit_rate * 100.0,
              set_miss_rate * 100.0);
    }
  }

  // Print port configuration and statistics if enabled
  if (m_config.is_port_modeling_enabled()) {
    fprintf(fp, "\n--- Port Configuration ---\n");
    fprintf(fp, "Num Ports:       %u\n", m_config.get_num_ports());
    fprintf(fp, "Port Latency:    %u cycle(s)\n", m_config.get_port_latency());
    fprintf(fp, "Port Stalls:     %llu\n", m_port_stalls);

    if (accesses_to_print > 0) {
      float port_stall_rate = (float)m_port_stalls / (float)accesses_to_print;
      fprintf(fp, "Port Stall Rate: %.4f (%.2f%%)\n", port_stall_rate,
              port_stall_rate * 100.0f);
    }

    if (m_bandwidth_mgmt) {
      fprintf(fp, "Current Free Ports: %u / %u\n",
              m_bandwidth_mgmt->get_free_ports(), m_config.get_num_ports());
    }
  }

  // Page-walk behavior is owned by lower/shared levels in hierarchical mode.
  // Hide page-walk sections in per-core L1 sample blocks to avoid confusion.
  const bool is_l1_tlb = m_is_l1_tlb;
  if (m_page_walk_config.is_enabled() && !is_l1_tlb) {
    fprintf(fp, "\n--- Multi-Level Page Walk Statistics ---\n");
    fprintf(fp, "Page Table Levels: %u\n", m_page_walk_config.get_num_levels());
    fprintf(fp, "Level Latencies:   [");
    for (unsigned i = 0; i < m_page_walk_config.get_num_levels(); i++) {
      fprintf(fp, "%u", m_page_walk_config.get_level_latency(i));
      if (i < m_page_walk_config.get_num_levels() - 1) fprintf(fp, ", ");
    }
    fprintf(fp, "] cycles\n");
    fprintf(fp, "Total PW Latency:  %u cycles\n",
            m_page_walk_config.get_total_latency());

    fprintf(fp, "\nPage Table Level Accesses:\n");
    unsigned long long total_level_accesses = 0;
    for (unsigned i = 0; i < m_page_walk_config.get_num_levels(); i++) {
      const char *level_names[] = {"PML4", "PDPT", "PD", "PT"};
      unsigned long long level_accesses = m_page_walk_tracker.get_level_accesses(i);
      total_level_accesses += level_accesses;
      fprintf(fp, "  Level %u (%s): %llu\n", i, level_names[i], level_accesses);
    }

    unsigned long long total_walks_initiated =
        m_page_walk_tracker.get_total_walks_initiated();
    unsigned long long total_walks_completed =
        m_page_walk_tracker.get_total_walks_completed();
    unsigned long long total_walk_levels_requested =
        m_page_walk_tracker.get_total_walk_levels_requested();
    fprintf(fp, "\nPage Walk Totals:\n");
    fprintf(fp, "  Walks Initiated: %llu\n", total_walks_initiated);
    fprintf(fp, "  Walks Completed: %llu\n", total_walks_completed);
    fprintf(fp, "  Page Faults: %llu\n",
            m_page_walk_tracker.get_total_page_faults());
    if (total_walks_initiated > 0) {
      double avg_levels_per_tlb_miss =
          (double)total_walk_levels_requested / (double)total_walks_initiated;
      double avg_accessed_levels_per_tlb_miss =
          (double)total_level_accesses / (double)total_walks_initiated;
      fprintf(fp, "  Avg PT Levels per TLB Miss: %.4f\n",
              avg_levels_per_tlb_miss);
      fprintf(fp, "  Avg PT Memory Access Levels per TLB Miss: %.4f\n",
              avg_accessed_levels_per_tlb_miss);
    }

    if (m_page_walk_config.is_pwc_enabled()) {
      fprintf(fp, "\nPage Walk Cache (PWC) Statistics:\n");

      // Check if multi-level PWC is enabled
      if (m_page_walk_config.is_pwc_multilevel()) {
        // Multi-level PWC statistics
        fprintf(fp, "  PWC Type:   Multi-Level (L1/L2/L3)\n");
        fprintf(fp, "  L1 PWC (PML4): %u entries\n",
                m_page_walk_config.get_pwc_l1_size());
        fprintf(fp, "    L1 Hits:     %llu\n",
                m_page_walk_tracker.get_pwc_l1_hits());
        fprintf(fp, "    L1 Misses:   %llu\n",
                m_page_walk_tracker.get_pwc_l1_misses());
        unsigned long long l1_total = m_page_walk_tracker.get_pwc_l1_hits() +
                                      m_page_walk_tracker.get_pwc_l1_misses();
        if (l1_total > 0) {
          float l1_hit_rate = (float)m_page_walk_tracker.get_pwc_l1_hits() /
                              (float)l1_total;
          fprintf(fp, "    L1 Hit Rate: %.4f (%.2f%%)\n", l1_hit_rate,
                  l1_hit_rate * 100.0f);
        }

        fprintf(fp, "  L2 PWC (PDPT): %u entries\n",
                m_page_walk_config.get_pwc_l2_size());
        fprintf(fp, "    L2 Hits:     %llu\n",
                m_page_walk_tracker.get_pwc_l2_hits());
        fprintf(fp, "    L2 Misses:   %llu\n",
                m_page_walk_tracker.get_pwc_l2_misses());
        unsigned long long l2_total = m_page_walk_tracker.get_pwc_l2_hits() +
                                      m_page_walk_tracker.get_pwc_l2_misses();
        if (l2_total > 0) {
          float l2_hit_rate = (float)m_page_walk_tracker.get_pwc_l2_hits() /
                              (float)l2_total;
          fprintf(fp, "    L2 Hit Rate: %.4f (%.2f%%)\n", l2_hit_rate,
                  l2_hit_rate * 100.0f);
        }

        fprintf(fp, "  L3 PWC (PD):   %u entries\n",
                m_page_walk_config.get_pwc_l3_size());
        fprintf(fp, "    L3 Hits:     %llu\n",
                m_page_walk_tracker.get_pwc_l3_hits());
        fprintf(fp, "    L3 Misses:   %llu\n",
                m_page_walk_tracker.get_pwc_l3_misses());
        unsigned long long l3_total = m_page_walk_tracker.get_pwc_l3_hits() +
                                      m_page_walk_tracker.get_pwc_l3_misses();
        if (l3_total > 0) {
          float l3_hit_rate = (float)m_page_walk_tracker.get_pwc_l3_hits() /
                              (float)l3_total;
          fprintf(fp, "    L3 Hit Rate: %.4f (%.2f%%)\n", l3_hit_rate,
                  l3_hit_rate * 100.0f);
        }

        // Overall multi-level PWC statistics
        fprintf(fp, "  Total PWC Hits:   %llu\n",
                m_page_walk_tracker.get_pwc_hits());
        fprintf(fp, "  Total PWC Misses: %llu\n",
                m_page_walk_tracker.get_pwc_misses());
        unsigned long long total_pwc_accesses =
            m_page_walk_tracker.get_pwc_hits() +
            m_page_walk_tracker.get_pwc_misses();
        if (total_pwc_accesses > 0) {
          float overall_hit_rate =
              (float)m_page_walk_tracker.get_pwc_hits() / (float)total_pwc_accesses;
          fprintf(fp, "  Overall Hit Rate: %.4f (%.2f%%)\n", overall_hit_rate,
                  overall_hit_rate * 100.0f);
        }
      } else {
        // Single-level PWC statistics (legacy mode)
        fprintf(fp, "  PWC Type:   Single-Level\n");
        fprintf(fp, "  PWC Size:   %u entries\n",
                m_page_walk_config.get_pwc_size());
        fprintf(fp, "  PWC Hits:   %llu\n", m_page_walk_tracker.get_pwc_hits());
        fprintf(fp, "  PWC Misses: %llu\n",
                m_page_walk_tracker.get_pwc_misses());
        unsigned long long total_pwc_accesses =
            m_page_walk_tracker.get_pwc_hits() +
            m_page_walk_tracker.get_pwc_misses();
        if (total_pwc_accesses > 0) {
          float pwc_hit_rate =
              (float)m_page_walk_tracker.get_pwc_hits() / (float)total_pwc_accesses;
          fprintf(fp, "  PWC Hit Rate: %.4f (%.2f%%)\n", pwc_hit_rate,
                  pwc_hit_rate * 100.0f);
        }
      }
    }

    // Print parallel walker statistics if enabled
    if (m_page_walk_config.is_parallel_walkers_enabled()) {
      fprintf(fp, "\n--- Parallel Page Walker Statistics ---\n");
      fprintf(fp, "Num Walkers:           %u\n",
              m_page_walk_config.get_num_walkers());
      fprintf(fp, "Queue Size:            %u\n",
              m_page_walk_config.get_page_walk_queue_size());
      fprintf(fp, "Memory Ports:          %u\n",
              m_page_walk_config.get_memory_ports());
      fprintf(fp, "  Parallel Walks Initiated: %llu\n",
           m_page_walk_tracker.get_parallel_walks_initiated());
      fprintf(fp, "  Parallel Walks Completed: %llu\n",
           m_page_walk_tracker.get_parallel_walks_completed());
      fprintf(fp, "  Queue Full Stalls: %llu\n",
           m_page_walk_tracker.get_queue_full_stalls());

    // New detailed statistics
    unsigned long long initiated = m_page_walk_tracker.get_parallel_walks_initiated();
    double avg_q_lat = (initiated > 0) ? 
        (double)m_page_walk_tracker.m_total_queue_latency / initiated : 0.0;
    
    // Use total tracked cycles (approximated by hit/miss/stall counts or just use current cycle if passed, 
    // but utilization cycles is a decent proxy for "active time")
    // Better: just average over total utilization cycles to see avg walkers WHEN active
    double avg_walkers_active = (m_page_walk_tracker.get_walker_utilization_cycles() > 0) ?
        (double)m_page_walk_tracker.m_total_concurrent_walkers / m_page_walk_tracker.get_walker_utilization_cycles() : 0.0;
    
    double avg_service_time = (initiated > 0) ?
        (double)m_page_walk_tracker.get_total_walk_service_time() / initiated : 0.0;
        
    // Just report totals for now as per user request for "breakdown"
    
    fprintf(fp, "  Avg Queue Latency: %.2f cycles\n", avg_q_lat);
    fprintf(fp, "  Avg Page Walk Service Time: %.2f cycles\n", avg_service_time);
    fprintf(fp, "  Avg Walker Utilization (when active): %.2f walkers\n", avg_walkers_active);
    fprintf(fp, "  Max Queue Depth: %u\n", m_page_walk_tracker.m_max_queue_depth);
    
    fprintf(fp, "\n  --- Translation Latency Breakdown Candidates ---\n");
    unsigned long long total_service = m_page_walk_tracker.get_total_walk_service_time();
    unsigned long long total_queue = m_page_walk_tracker.m_total_queue_latency;
    // Use measured reservation cycles instead of heuristic
    unsigned long long total_mshr_fail_cycles = m_total_tlb_reservation_cycles; 
    
    fprintf(fp, "  Total Page Walk Service Cycles: %llu\n", total_service);
    fprintf(fp, "  Total Queue Latency Cycles:     %llu\n", total_queue);
    fprintf(fp, "  Total TLB Reservation Cycles:   %llu\n", total_mshr_fail_cycles);
    
    // Heuristic Breakdown
    unsigned long long heuristic_total = total_service + total_queue + total_mshr_fail_cycles;
    if (heuristic_total > 0) {
        fprintf(fp, "  [Approx Breakdown (Service+Queue+Reservation)]\n");
        fprintf(fp, "    Page Walk Service: %.2f%%\n", (double)total_service / heuristic_total * 100.0);
        fprintf(fp, "    Queueing Delay:    %.2f%%\n", (double)total_queue / heuristic_total * 100.0);
        fprintf(fp, "    MSHR Failure:      %.2f%%\n", (double)total_mshr_fail_cycles / heuristic_total * 100.0);
    }
      // Walker utilization
      if (m_current_cycle > 0) {
        float utilization =
            (float)m_page_walk_tracker.get_walker_utilization_cycles() /
            (float)m_current_cycle;
        fprintf(fp, "Walker Utilization:    %.4f (%.2f%%)\n",
                utilization, utilization * 100.0f);
      }

      // Average walkers active (when any walker is active)
      if (m_page_walk_tracker.get_walker_utilization_cycles() > 0) {
        float avg_active = (float)m_page_walk_tracker.get_parallel_walks_completed() /
                          (float)m_page_walk_tracker.get_walker_utilization_cycles();
        fprintf(fp, "Avg Active Walkers:    %.2f\n", avg_active);
      }
    }
  }

  // Print MSHR statistics if enabled
  if (m_mshrs) {
    fprintf(fp, "\n--- MSHR Statistics ---\n");
    fprintf(fp, "MSHR Enabled:    Yes\n");
    fprintf(fp, "MSHR Entries:    %u\n", m_config.get_mshr_entries());
    fprintf(fp, "Max Merge:       %u\n", m_config.get_mshr_max_merge());
    fprintf(fp, "MSHR Hits:       %llu\n", m_mshr_hits);
    fprintf(fp, "MSHR Merge Fail: %llu\n", m_mshr_merge_fail);
    fprintf(fp, "MSHR Alloc Fail: %llu\n", m_mshr_alloc_fail);

    unsigned long long total_mshr_requests = m_mshr_hits + m_mshr_merge_fail + m_mshr_alloc_fail;
    if (total_mshr_requests > 0) {
      float mshr_hit_rate = (float)m_mshr_hits / (float)total_mshr_requests;
      fprintf(fp, "MSHR Hit Rate:   %.4f (%.2f%%) [of MSHR-eligible misses]\n",
              mshr_hit_rate, mshr_hit_rate * 100.0f);
    }

    fprintf(fp, "\nMSHR Table State:\n");
    m_mshrs->print_stats(fp);
  }

  if (!m_is_l1_tlb && !m_miss_arrival_samples.empty()) {
    fprintf(fp, "\n--- Temporal Miss Arrival Sampling ---\n");
    fprintf(fp, "MissArrivalSamples: %zu\n", m_miss_arrival_samples.size());
    fprintf(fp, "MissArrivalInterval: %u cycles\n",
            m_config.get_miss_sample_interval());
    unsigned long long sample_sum = 0;
    for (unsigned long long v : m_miss_arrival_samples) sample_sum += v;
    fprintf(fp, "MissArrivalSampleSum: %llu\n", sample_sum);
    fprintf(fp, "MissArrivalTimeSeries:");
    for (size_t i = 0; i < m_miss_arrival_samples.size(); i++)
      fprintf(fp, " %llu", m_miss_arrival_samples[i]);
    fprintf(fp, "\n");
    if (!m_dead_entry_arrival_samples.empty()) {
      fprintf(fp, "DeadEntryArrivalTimeSeries:");
      for (size_t i = 0; i < m_dead_entry_arrival_samples.size(); i++)
        fprintf(fp, " %llu", m_dead_entry_arrival_samples[i]);
      fprintf(fp, "\n");
    }
  }

  if (!m_is_l1_tlb && !m_mshr_dead_samples.empty()) {
    fprintf(fp, "\n--- MSHR Occupancy Sampling ---\n");
    fprintf(fp, "MSHROccupancySamples: %zu\n", m_mshr_dead_samples.size());
    fprintf(fp, "MSHROccupancyInterval: %u cycles\n", k_mshr_sample_interval);

    // Burstiness statistics computed from the dead-slot series. Reported as
    // raw numbers only (mean/std/CV/max) -- NOT an automated Class A/B/C
    // verdict. Two reference points measured so far (atax, confirmed
    // interference-driven: CV=0.385; parboil-mri-gridding, confirmed
    // capacity-driven: CV=0.267) do not separate cleanly enough on CV alone
    // to justify a hardcoded threshold. Classification should stay a human
    // judgment call informed by CV together with absolute occupancy level
    // (mean/total-entries) and max, not an auto-label from this line alone.
    {
      double sum = 0.0, sumsq = 0.0;
      unsigned max_val = 0;
      for (unsigned v : m_mshr_dead_samples) {
        sum += v;
        sumsq += (double)v * (double)v;
        if (v > max_val) max_val = v;
      }
      size_t n = m_mshr_dead_samples.size();
      double mean = sum / (double)n;
      double variance = (sumsq / (double)n) - (mean * mean);
      if (variance < 0.0) variance = 0.0;  // guard against fp rounding
      double stddev = std::sqrt(variance);
      double cv = (mean > 0.0) ? (stddev / mean) : 0.0;
      unsigned total_entries = m_mshrs ? m_mshrs->get_num_entries() : 0;
      double occ_frac = (total_entries > 0) ? (mean / (double)total_entries * 100.0) : 0.0;
      fprintf(fp, "MSHRDeadSlotsMean: %.4f\n", mean);
      fprintf(fp, "MSHRDeadSlotsStd: %.4f\n", stddev);
      fprintf(fp, "MSHRDeadSlotsCV: %.4f\n", cv);
      fprintf(fp, "MSHRDeadSlotsMax: %u\n", max_val);
      if (total_entries > 0) {
        fprintf(fp, "MSHRDeadSlotsMeanOccupancyPct: %.2f%% (of %u MSHR entries)\n",
                occ_frac, total_entries);
      }
    }

    fprintf(fp, "MSHRDeadSlotsTimeSeries:");
    for (unsigned v : m_mshr_dead_samples) fprintf(fp, " %u", v);
    fprintf(fp, "\n");
    fprintf(fp, "MSHRLiveSlotsTimeSeries:");
    for (unsigned v : m_mshr_live_samples) fprintf(fp, " %u", v);
    fprintf(fp, "\n");
  }

  const bool show_latpc_stats =
      m_latpc_config.regularity_detector_enabled() ||
      m_latpc_compressed_group_allocations > 0 ||
      m_latpc_compressed_group_merges > 0 ||
      m_latpc_completed_walks > 0 ||
      m_latpc_completed_expanded_walks > 0 ||
      m_latpc_total_fill_vpns > 0 ||
      m_latpc_demand_fills > 0 ||
      m_latpc_prefetch_fills > 0;
  if (show_latpc_stats) {
    const bool latc_enabled_here = m_latpc_config.latc_enabled() && m_is_l1_tlb;
    fprintf(fp, "\n--- LATPC Statistics ---\n");
    fprintf(fp, "LATPC Mode:                  %s\n", m_latpc_config.mode_name());
    fprintf(fp, "LATC Enabled:                %u\n",
            latc_enabled_here ? 1u : 0u);
    fprintf(fp, "LATP Enabled:                %u\n",
            m_latpc_config.latp_enabled() ? 1u : 0u);
    fprintf(fp, "LATPC Compressed Groups:     %llu\n",
            m_latpc_compressed_group_allocations);
    fprintf(fp, "LATPC Group Merges:          %llu\n",
            m_latpc_compressed_group_merges);
    fprintf(fp, "LATPC Completed Walks:       %llu\n", m_latpc_completed_walks);
    fprintf(fp, "LATPC Expanded Walks:        %llu\n",
            m_latpc_completed_expanded_walks);
    fprintf(fp, "LATPC Demand Fills:          %llu\n", m_latpc_demand_fills);
    fprintf(fp, "LATPC Prefetch Fills:        %llu\n", m_latpc_prefetch_fills);
    fprintf(fp, "LATPC Total Filled VPNs:     %llu\n", m_latpc_total_fill_vpns);
    fprintf(fp, "LATPC Compressed Orphan Clears: %llu\n",
            m_latpc_compressed_orphan_clears);

    if (m_latpc_completed_walks > 0) {
      const double avg_fill_vpns =
          (double)m_latpc_total_fill_vpns / (double)m_latpc_completed_walks;
      const double expansion_ratio =
          (double)m_latpc_total_fill_vpns / (double)m_latpc_completed_walks;
      fprintf(fp, "LATPC Avg Fill VPNs/Walk:    %.4f\n", avg_fill_vpns);
      fprintf(fp, "LATPC Expansion Ratio:       %.4f\n", expansion_ratio);
    }

    if (m_latpc_completed_expanded_walks > 0) {
      const double avg_prefetch_fills =
          (double)m_latpc_prefetch_fills /
          (double)m_latpc_completed_expanded_walks;
      fprintf(fp, "LATPC Avg Prefetch Fills/Expanded Walk: %.4f\n",
              avg_prefetch_fills);
    }

    if (m_latpc_compressed_group_allocations > 0) {
      const double avg_group_merge =
          1.0 +
          ((double)m_latpc_compressed_group_merges /
           (double)m_latpc_compressed_group_allocations);
      fprintf(fp, "LATPC Avg Requests/Compressed Group: %.4f\n",
              avg_group_merge);
    }
  }

  if (m_name.find("L1D_TLB_") == 0) {
    fprintf(fp, "========================================\n");
  }

}

void tlb_tag_array::print_stats(FILE *fp) const {
  // Print detailed TLB statistics including MSHR stats
  print(fp);
}

void tlb_tag_array::deadlock_debug_dump(FILE *fp,
                                        unsigned long long current_cycle) const {
  if (fp == NULL) return;

  const bool use_forwarded_l2_counters =
      m_has_l2_tlb_prefix &&
      m_has_shared;
  const unsigned long long accesses =
      use_forwarded_l2_counters ? m_forwarded_access_count : m_access_count;
  const unsigned long long misses =
      use_forwarded_l2_counters ? m_forwarded_miss_count : m_miss_count;
  const unsigned long long hits = (accesses >= misses) ? (accesses - misses) : 0;

  fprintf(fp, "\n--- TLB Deadlock Debug: %s ---\n", m_name.c_str());
  if (current_cycle > 0) {
    fprintf(fp, "CurrentCycle=%llu\n", current_cycle);
  }
  fprintf(fp, "Accesses=%llu Hits=%llu Misses=%llu Stalls=%llu\n", accesses, hits,
          misses, m_stall_count);
  fprintf(fp, "L2_Hits=%llu PortStalls=%llu MSHRFailStalls=%llu\n", m_l2_hit_count,
          m_port_stalls, m_mshr_fail_stalls);
  fprintf(fp, "InflightTranslations=%u EvictedVPNTrackingEntries=%lu\n",
          has_inflight_translation() ? 1 : 0,
          (unsigned long)m_bloom_bits_count);

  if (m_page_walk_config.is_enabled()) {
    fprintf(fp,
            "PageWalk: pending_seq=%u active_walkers=%u queue_depth=%u/%u queue_full=%u\n",
            m_page_walk_tracker.num_pending_walks(),
            m_page_walk_tracker.get_num_active_walkers(),
            m_page_walk_tracker.get_walk_queue_depth(),
            m_page_walk_tracker.get_walk_queue_capacity(),
            m_page_walk_tracker.is_parallel_walker_queue_full() ? 1 : 0);
    fprintf(fp,
            "PageWalk: initiated=%llu completed=%llu levels_requested=%llu queue_full_stalls=%llu\n",
            m_page_walk_tracker.get_total_walks_initiated(),
            m_page_walk_tracker.get_total_walks_completed(),
            m_page_walk_tracker.get_total_walk_levels_requested(),
            m_page_walk_tracker.get_queue_full_stalls());
    fprintf(fp, "PageWalk: total_service_cycles=%llu total_queue_latency=%llu\n",
            m_page_walk_tracker.get_total_walk_service_time(),
            m_page_walk_tracker.m_total_queue_latency);
    fprintf(fp, "PWC: hits=%llu misses=%llu\n", m_page_walk_tracker.get_pwc_hits(),
            m_page_walk_tracker.get_pwc_misses());
  }

  if (m_bandwidth_mgmt && m_config.is_port_modeling_enabled()) {
    fprintf(fp, "Ports: occupied=%u free=%u\n",
            m_bandwidth_mgmt->get_occupied_ports(),
            m_bandwidth_mgmt->get_free_ports());
  }

  if (m_enable_dead_entry_stats && m_dead_entry_miss_count > 0) {
    static const char *k_dead_entry_bin_labels[8] = {
        "[0,99]",      "[100,999]",    "[1k,9.9k]",   "[10k,99k]",
        "[100k,999k]", "[1M,9.9M]",    "[10M,99.9M]", "[100M,+inf)"};
    const unsigned long long dead_denom = misses + m_mshr_hits;
    const double dead_ratio =
        (dead_denom > 0) ? ((double)m_dead_entry_miss_count / (double)dead_denom) : 0.0;
    const double avg_delta =
        (m_dead_entry_miss_count > 0)
            ? ((double)m_dead_entry_delta_sum / (double)m_dead_entry_miss_count)
            : 0.0;
    const char *lvl = m_is_l1_tlb ? "L1" : "L2";
    fprintf(fp, "%sDeadEntryMisses=%llu %sDeadEntryMissRatio=%.4f %sAvgDeltaCycles=%.2f\n",
            lvl, m_dead_entry_miss_count, lvl, dead_ratio, lvl, avg_delta);
    for (unsigned i = 0; i < m_dead_entry_delta_histogram.size() && i < 8; ++i) {
      fprintf(fp, "  %sDeadEntryDelta%s=%llu\n", lvl, k_dead_entry_bin_labels[i],
              m_dead_entry_delta_histogram[i]);
    }
  }

  if (m_mshrs) {
    m_mshrs->print_stats(fp);
    m_mshrs->deadlock_debug_dump(fp, current_cycle);
  }
}

bool tlb_tag_array::has_inflight_translation() const {
  if (m_page_walk_config.is_enabled()) {
    if (m_page_walk_tracker.num_pending_walks() > 0) return true;
    if (m_page_walk_tracker.get_num_active_walkers() > 0) return true;
    if (m_page_walk_tracker.get_walk_queue_depth() > 0) return true;
  }
  if (m_mshrs && m_mshrs->get_num_entries() > 0) return true;
  return false;
}

bool tlb_tag_array::is_full() const {
  for (unsigned i = 0; i < m_entries.size(); i++) {
    if (!m_entries[i].m_valid) return false;
  }
  return true;
}

unsigned tlb_tag_array::get_dead_entry_histogram_bin(
    unsigned long long delta) const {
  if (delta < 100ULL) return 0;
  if (delta < 1000ULL) return 1;
  if (delta < 10000ULL) return 2;
  if (delta < 100000ULL) return 3;
  if (delta < 1000000ULL) return 4;
  if (delta < 10000000ULL) return 5;
  if (delta < 100000000ULL) return 6;
  return 7;
}

void tlb_tag_array::tick_sample(unsigned long long cycle) {
  if (m_is_l1_tlb) return;
  const unsigned interval = m_config.get_miss_sample_interval();
  if (interval == 0) return;
  if (m_last_sample_cycle == 0) {
    m_last_sample_cycle = cycle;
    return;
  }
  if (cycle - m_last_sample_cycle >= interval) {
    if (m_miss_arrival_samples.size() < k_max_samples)
      m_miss_arrival_samples.push_back(m_miss_count_since_last_sample);
    if (m_dead_entry_arrival_samples.size() < k_max_samples)
      m_dead_entry_arrival_samples.push_back(m_dead_entry_count_since_last_sample);
    m_miss_count_since_last_sample = 0;
    m_dead_entry_count_since_last_sample = 0;
    m_last_sample_cycle = cycle;
  }
}

void tlb_tag_array::tick_mshr_sample(unsigned long long cycle) {
  if (m_is_l1_tlb || m_mshrs == nullptr) return;
  if (m_last_mshr_sample_cycle == 0) {
    m_last_mshr_sample_cycle = cycle;
    return;
  }
  if (cycle - m_last_mshr_sample_cycle < k_mshr_sample_interval) return;
  m_last_mshr_sample_cycle = cycle;

  unsigned total = m_mshrs->get_num_entries();
  unsigned dead = 0;
  for (const auto &vpn : m_mshrs->get_active_vpns()) {
    if (m_dead_entry_vpn_set.count(vpn)) dead++;
  }
  if (m_mshr_dead_samples.size() < k_max_samples) {
    m_mshr_dead_samples.push_back(dead);
    m_mshr_live_samples.push_back(total - dead);
  }
}

void tlb_tag_array::record_dead_entry_miss(new_addr_type missed_vpn,
                                           unsigned long long cycle) {
  // L2: use exact eviction-history map — no false negatives/positives.
  // L1: fall back to Bloom (32-entry TLB, rare evictions, Bloom never saturates).
  // Delta (eviction-to-rewalk reuse distance) is exact for L2; the L1 Bloom
  // filter has no eviction timestamp, so L1 deltas stay 0.
  unsigned long long delta = 0;
  if (m_is_l1_tlb) {
    if (!bloom_query(missed_vpn)) return;
  } else {
    auto it = m_evicted_vpn_set_stats.find(missed_vpn);
    if (it == m_evicted_vpn_set_stats.end()) return;
    delta = (cycle >= it->second) ? (cycle - it->second) : 0;
  }

  const unsigned bin = get_dead_entry_histogram_bin(delta);
  if (bin < m_dead_entry_delta_histogram.size()) {
    m_dead_entry_delta_histogram[bin]++;
  }
  m_dead_entry_miss_count++;
  m_dead_entry_delta_sum += delta;
  if (!m_is_l1_tlb) {
    m_dead_entry_vpn_set.insert(missed_vpn);
    m_dead_entry_count_since_last_sample++;
  }
}

// ============================================================================
// Bloom filter helpers (dead-entry eviction detection)
// ============================================================================

static inline unsigned bh1(new_addr_type v, unsigned n) {
  return (unsigned)((v * 2654435761ULL) & (n - 1));
}
static inline unsigned bh2(new_addr_type v, unsigned n) {
  return (unsigned)(((v ^ (v >> 7)) * 40503ULL) & (n - 1));
}
static inline unsigned bh3(new_addr_type v, unsigned n) {
  return (unsigned)(((v >> 13) * 2246822519ULL) & (n - 1));
}

void tlb_tag_array::bloom_insert(new_addr_type vpn) {
  unsigned b1 = bh1(vpn, m_bloom_bits_count);
  unsigned b2 = bh2(vpn, m_bloom_bits_count);
  unsigned b3 = bh3(vpn, m_bloom_bits_count);
  m_bloom_bits[b1 / 64] |= (1ULL << (b1 % 64));
  m_bloom_bits[b2 / 64] |= (1ULL << (b2 % 64));
  m_bloom_bits[b3 / 64] |= (1ULL << (b3 % 64));
  m_bloom_inserts++;
}

bool tlb_tag_array::bloom_query(new_addr_type vpn) {
  m_bloom_queries++;
  if (m_bloom_saturate_test) {
    m_bloom_hits++;
    return true;
  }
  unsigned b1 = bh1(vpn, m_bloom_bits_count);
  unsigned b2 = bh2(vpn, m_bloom_bits_count);
  unsigned b3 = bh3(vpn, m_bloom_bits_count);
  bool hit = (m_bloom_bits[b1 / 64] >> (b1 % 64) & 1) &&
             (m_bloom_bits[b2 / 64] >> (b2 % 64) & 1) &&
             (m_bloom_bits[b3 / 64] >> (b3 % 64) & 1);
  if (hit) m_bloom_hits++;
  return hit;
}

void tlb_tag_array::reset_protection_marks() {
  if (!m_enable_dead_entry_protection) return;
  for (auto &entry : m_entries) {
    entry.m_protect_until_cycle = 0;
    entry.m_protect_remaining = 0;
  }
  m_dead_entry_vpn_set.clear();
}

void tlb_tag_array::bloom_reset(unsigned long long cycle) {
  std::fill(m_bloom_bits.begin(), m_bloom_bits.end(), 0);
  m_bloom_last_reset = cycle;
  m_bloom_inserts = 0;  // S6: reset insert counter so next window starts fresh
  m_bloom_resets++;
  // Clear in-flight VPN tracking set so it stays bounded to the current window.
  // Without this, m_dead_entry_vpn_set grows without bound on high-eviction workloads.
  m_dead_entry_vpn_set.clear();
}

// ============================================================================
// Private helper methods
// ============================================================================

int tlb_tag_array::find_entry(new_addr_type vpn) const {
  unsigned set_index = get_set_index(vpn);

  // Search only within the set for this VPN
  for (unsigned way = 0; way < m_config.get_num_ways(); way++) {
    unsigned idx = get_entry_index(set_index, way);

    if (m_entries[idx].m_valid && m_entries[idx].m_vpn == vpn) {
      return idx;
    }
  }

  return -1;  // Not found
}

unsigned tlb_tag_array::find_lru_entry(new_addr_type vpn,
                                       unsigned long long cycle) const {
  assert(m_entries.size() > 0);

  unsigned set_index = get_set_index(vpn);
  unsigned lru_idx = get_entry_index(set_index, 0);
  unsigned long long oldest_time = ULLONG_MAX;

  // Search for invalid entry first (prefer over eviction)
  for (unsigned way = 0; way < m_config.get_num_ways(); way++) {
    unsigned idx = get_entry_index(set_index, way);
    if (!m_entries[idx].m_valid) {
      return idx;
    }
  }

  // All entries valid. With dead-entry protection: prefer unprotected victims.
  if (m_enable_dead_entry_protection) {
    unsigned long long unprotected_oldest = ULLONG_MAX;
    unsigned unprotected_idx = UINT_MAX;
    for (unsigned way = 0; way < m_config.get_num_ways(); way++) {
      unsigned idx = get_entry_index(set_index, way);
      bool is_protected = m_dead_entry_use_event_count
                              ? (m_entries[idx].m_protect_remaining > 0)
                              : (m_entries[idx].m_protect_until_cycle > cycle);
      if (!is_protected) {
        if (m_entries[idx].m_last_access_time < unprotected_oldest) {
          unprotected_oldest = m_entries[idx].m_last_access_time;
          unprotected_idx = idx;
        }
      }
    }
    if (unprotected_idx != UINT_MAX) {
      return unprotected_idx;
    }
    // All entries protected — fall through to plain LRU
  }

  // Plain LRU fallback
  for (unsigned way = 0; way < m_config.get_num_ways(); way++) {
    unsigned idx = get_entry_index(set_index, way);
    if (m_entries[idx].m_last_access_time < oldest_time) {
      oldest_time = m_entries[idx].m_last_access_time;
      lru_idx = idx;
    }
  }
  return lru_idx;
}

void tlb_tag_array::allocate_entry(new_addr_type vpn, new_addr_type ppn,
                                   unsigned long long cycle,
                                   bool is_dead_entry_completion,
                                   bool is_ctf_fill) {
  // Find victim entry (skips protected entries when O3 is enabled)
  unsigned entry_idx = find_lru_entry(vpn, cycle);

  // Event-count protection: this eviction decision is one "contention event"
  // for this set. Age down every valid entry's remaining protection so the
  // window self-normalizes to local contention rate instead of wall-clock
  // time (removes the resonance risk a fixed-cycle deadline can hit).
  if (m_enable_dead_entry_protection && m_dead_entry_use_event_count) {
    unsigned set_index = get_set_index(vpn);
    for (unsigned way = 0; way < m_config.get_num_ways(); way++) {
      unsigned idx = get_entry_index(set_index, way);
      if (m_entries[idx].m_valid && m_entries[idx].m_protect_remaining > 0) {
        m_entries[idx].m_protect_remaining--;
      }
    }
  }

  // If the selected entry is valid, this allocation evicts the current VPN.
  if (m_entries[entry_idx].m_valid && m_entries[entry_idx].m_vpn != vpn) {
    // Track skip count: if the evicted entry was protected, a skip occurred
    bool evicted_was_protected =
        m_dead_entry_use_event_count
            ? (m_entries[entry_idx].m_protect_remaining > 0)
            : (m_entries[entry_idx].m_protect_until_cycle > cycle);
    if (m_enable_dead_entry_protection && evicted_was_protected) {
      m_dead_entry_protection_skip_count++;
    }
    bloom_insert(m_entries[entry_idx].m_vpn);
    // Exact eviction history for stats (L2 only): remember this VPN was evicted.
    if (!m_is_l1_tlb) {
      bool victim_is_ctf = m_entries[entry_idx].m_is_ctf_fill;
      if (!victim_is_ctf)
        m_evicted_vpn_set_stats[m_entries[entry_idx].m_vpn] = cycle;
      if (victim_is_ctf && is_ctf_fill)  m_ctf_ctf_evictions++;
      if (victim_is_ctf && !is_ctf_fill) m_ctf_demand_evictions++;
    }
  }

  // Allocate entry
  m_entries[entry_idx].m_valid = true;
  m_entries[entry_idx].m_vpn = vpn;
  // VPN is now resident in TLB — remove from eviction-history stats set.
  if (!m_is_l1_tlb) m_evicted_vpn_set_stats.erase(vpn);
  m_entries[entry_idx].m_ppn = ppn;
  m_entries[entry_idx].m_last_access_time = cycle;

  // O3: protect only dead-entry miss completions from immediate re-eviction
  if (m_enable_dead_entry_protection && is_dead_entry_completion) {
    if (m_dead_entry_use_event_count) {
      m_entries[entry_idx].m_protect_remaining =
          (unsigned char)std::min<unsigned>(m_dead_entry_protect_events, 255);
      m_entries[entry_idx].m_protect_until_cycle = 0;
    } else {
      m_entries[entry_idx].m_protect_until_cycle = cycle + m_dead_entry_protect_cycles;
      m_entries[entry_idx].m_protect_remaining = 0;
    }
  } else {
    m_entries[entry_idx].m_protect_until_cycle = 0;
    m_entries[entry_idx].m_protect_remaining = 0;
  }

  // Mark whether this entry is a CTF speculative fill (not a demand install).
  // Demand accesses that later hit this entry will clear this flag.
  m_entries[entry_idx].m_is_ctf_fill = is_ctf_fill;
}

void tlb_tag_array::update_stats(bool hit, bool miss, bool stall,
                                 bool count_access) {
  (void)stall;
  // Update per-shader statistics if stats object exists
  if (m_stats && m_is_l1_tlb) {
    if (count_access && m_stats->m_num_tlb_accesses) {
      m_stats->m_num_tlb_accesses[m_core_id]++;
    }
    if (count_access && hit && m_stats->m_num_tlb_hits) {
      m_stats->m_num_tlb_hits[m_core_id]++;
    }
    // Count only true miss events (not retries on pending/reservation fail).
    if (count_access && miss && m_stats->m_num_tlb_misses) {
      m_stats->m_num_tlb_misses[m_core_id]++;
    }
  }
}
//////////////////////////
// TLB MSHR Implementation
//////////////////////////

namespace {

// LATPC paper §5.1: a single compressed L1 MSHR entry represents up to 32
// outstanding misses sharing one <Base VPN, Stride>. The baseline TLB MSHR's
// max_merge (typically 4) caps the per-VPN merge depth and is far too small
// for an entry that is supposed to aggregate a whole warp's regularity group.
// Use 32 (the valid_mask width) as the compressed-entry cap regardless of the
// configured baseline max_merge.
constexpr unsigned kLatpcCompressedMaxMerge = 32;

bool mshr_use_compression(bool compression_enabled,
                          const tlb_mshr_table::request_key &key) {
  return compression_enabled && key.use_compression && key.stride != 0 &&
         key.index < 32;
}

unsigned mshr_index_to_bit(unsigned index) {
  if (index >= 32) return 0;
  return (1u << index);
}

bool latc_mshr_debug_verbose() {
  const char *env = std::getenv("LATPC_MSHR_DEBUG");
  return env != NULL && strcmp(env, "0") != 0 && strcmp(env, "false") != 0 &&
         strcmp(env, "FALSE") != 0 && strcmp(env, "off") != 0 &&
         strcmp(env, "OFF") != 0;
}

unsigned long long latc_mshr_debug_limit() {
  const char *env = std::getenv("LATPC_MSHR_DEBUG_LIMIT");
  if (env == NULL || *env == '\0') return 20000;
  return strtoull(env, NULL, 0);
}

bool latc_mshr_debug_allowed() {
  static unsigned long long emitted = 0;
  const unsigned long long limit = latc_mshr_debug_limit();
  if (limit != 0 && emitted >= limit) return false;
  emitted++;
  return true;
}

}  // namespace

tlb_mshr_table::mshr_entry::request_debug_info
tlb_mshr_table::make_request_debug_info(mem_fetch *mf) {
  mshr_entry::request_debug_info info;
  info.mf_ptr = mf;
  if (mf != NULL) {
    info.uid = mf->get_request_uid();
    info.sid = mf->get_sid();
    info.wid = mf->get_wid();
    info.pc = mf->get_pc();
    info.addr = mf->get_addr();
    info.tlb_req_cycle = mf->get_tlb_request_cycle();
  }
  return info;
}

void tlb_mshr_table::log_compressed_event(
    const char *event, new_addr_type vpn, const compressed_tag &tag,
    const mshr_entry &entry, const mshr_entry::request_debug_info *req,
    bool force) const {
  if (!m_latpc_compression_enabled) return;
  if (!force && !latc_mshr_debug_verbose()) return;
  if (!latc_mshr_debug_allowed()) return;

  fprintf(stderr,
          "LATC_MSHR_%s vpn=0x%llx base=0x%llx stride=%d mask=0x%x "
          "merged=%lu dbg_merged=%lu entries=%lu compressed_entries=%lu "
          "ready_q=%lu",
          event, (unsigned long long)vpn, (unsigned long long)tag.base_vpn,
          tag.stride, entry.m_valid_mask,
          (unsigned long)entry.m_list.size(),
          (unsigned long)entry.m_debug_list.size(),
          (unsigned long)(m_data.size() + m_compressed_data.size()),
          (unsigned long)m_compressed_data.size(),
          (unsigned long)m_ready_mfs.size());

  if (req != NULL) {
    fprintf(stderr,
            " req={ptr=%p uid=%u sid=%u wid=%u pc=0x%llx addr=0x%llx "
            "tlb_req_cycle=%llu}",
            (void *)req->mf_ptr, req->uid, req->sid, req->wid,
            (unsigned long long)req->pc, (unsigned long long)req->addr,
            req->tlb_req_cycle);
  }

  unsigned sample = 0;
  for (std::list<mshr_entry::request_debug_info>::const_iterator it =
           entry.m_debug_list.begin();
       it != entry.m_debug_list.end() && sample < 4; ++it, ++sample) {
    fprintf(stderr,
            " dbg%u={ptr=%p uid=%u sid=%u wid=%u pc=0x%llx addr=0x%llx "
            "tlb_req_cycle=%llu}",
            sample, (void *)it->mf_ptr, it->uid, it->sid, it->wid,
            (unsigned long long)it->pc, (unsigned long long)it->addr,
            it->tlb_req_cycle);
  }
  fprintf(stderr, "\n");
}

void tlb_mshr_table::log_compressed_lookup_miss(const char *event,
                                                new_addr_type vpn) const {
  if (!m_latpc_compression_enabled) return;
  if (m_compressed_data.empty() && m_walk_vpn_to_compressed_tag.empty()) return;
  if (!latc_mshr_debug_allowed()) return;

  fprintf(stderr,
          "LATC_MSHR_%s vpn=0x%llx entries=%lu compressed_entries=%lu "
          "walk_map=%lu ready_q=%lu",
          event, (unsigned long long)vpn,
          (unsigned long)(m_data.size() + m_compressed_data.size()),
          (unsigned long)m_compressed_data.size(),
          (unsigned long)m_walk_vpn_to_compressed_tag.size(),
          (unsigned long)m_ready_mfs.size());
  unsigned sample = 0;
  for (compressed_table::const_iterator it = m_compressed_data.begin();
       it != m_compressed_data.end() && sample < 4; ++it, ++sample) {
    const mshr_entry &entry = it->second;
    fprintf(stderr,
            " sample%u={base=0x%llx stride=%d mask=0x%x merged=%lu "
            "dbg_merged=%lu}",
            sample, (unsigned long long)it->first.base_vpn, it->first.stride,
            entry.m_valid_mask, (unsigned long)entry.m_list.size(),
            (unsigned long)entry.m_debug_list.size());
  }
  fprintf(stderr, "\n");
}

tlb_mshr_table::tlb_mshr_table(unsigned num_entries, unsigned max_merged)
    : m_num_entries(num_entries),
      m_max_merged(max_merged),
      m_latpc_compression_enabled(false) {
  // Initialize empty MSHR table
}

tlb_mshr_table::~tlb_mshr_table() {
  m_data.clear();
  m_compressed_data.clear();
  m_walk_vpn_to_compressed_tag.clear();
  m_ready_mfs.clear();
}

// Compute index i such that base_vpn + stride*i == vpn (paper Alg.1 line 4/16
// tag comparison: (Stride*Index + E.BaseVPN) = VPN). Returns -1 if vpn cannot
// be expressed as a valid index of this group.
//
// Implementation note: the regularity detector encodes stride in a 9-bit
// field (paper §5.2). Strides whose unsigned value is in [256, 511] get
// sign-extended to negative ints when stored in our `int m_stride` member,
// but base_vpn was computed by the detector using the unsigned 9-bit value
// (e.g. stored stride=-254 with actual stride=+258 → base + 258*1 = vpn).
// An algorithmic delta/stride form trips over that mismatch. Brute-force
// the 32-index search and probe both the stored stride and its ±512
// wraparounds — cheap (≤96 iterations per completion) and immune to
// sign / wraparound / modular-arithmetic quirks.
int tlb_mshr_table::compute_index(new_addr_type vpn,
                                  new_addr_type base_vpn, int stride) {
  if (stride == 0) {
    return (vpn == base_vpn) ? 0 : -1;
  }
  const int candidates[3] = {stride, stride + 512, stride - 512};
  for (int c = 0; c < 3; ++c) {
    const long long s = candidates[c];
    if (s == 0) continue;
    for (int i = 0; i < 32; ++i) {
      if ((new_addr_type)((long long)base_vpn + s * i) == vpn) {
        return i;
      }
    }
  }
  return -1;
}

bool tlb_mshr_table::probe(new_addr_type vpn) const {
  if (m_data.find(vpn) != m_data.end()) return true;
  return m_walk_vpn_to_compressed_tag.find(vpn) !=
         m_walk_vpn_to_compressed_tag.end();
}

bool tlb_mshr_table::probe(new_addr_type vpn, const request_key &key) const {
  if (mshr_use_compression(m_latpc_compression_enabled, key)) {
    compressed_tag tag;
    tag.base_vpn = key.base_vpn;
    tag.stride = key.stride;
    return m_compressed_data.find(tag) != m_compressed_data.end();
  }
  return m_data.find(vpn) != m_data.end();
}

bool tlb_mshr_table::has_request(new_addr_type vpn, mem_fetch *mf,
                                 const request_key &key) const {
  if (mshr_use_compression(m_latpc_compression_enabled, key)) {
    compressed_tag tag;
    tag.base_vpn = key.base_vpn;
    tag.stride = key.stride;
    compressed_table::const_iterator iter = m_compressed_data.find(tag);
    if (iter == m_compressed_data.end()) return false;

    const mshr_entry &entry = iter->second;
    for (std::list<std::pair<mem_fetch *, unsigned> >::const_iterator it =
             entry.m_list.begin();
         it != entry.m_list.end(); ++it) {
      if (it->first == mf) return true;
    }
    return false;
  }

  table::const_iterator iter = m_data.find(vpn);
  if (iter == m_data.end()) return false;

  const mshr_entry &entry = iter->second;
  for (std::list<std::pair<mem_fetch *, unsigned> >::const_iterator it =
           entry.m_list.begin();
       it != entry.m_list.end(); ++it) {
    if (it->first == mf) return true;
  }
  return false;
}

bool tlb_mshr_table::has_any_request(mem_fetch *mf) const {
  for (table::const_iterator it = m_data.begin(); it != m_data.end(); ++it) {
    const std::list<std::pair<mem_fetch *, unsigned> > &lst = it->second.m_list;
    for (std::list<std::pair<mem_fetch *, unsigned> >::const_iterator jt =
             lst.begin();
         jt != lst.end(); ++jt) {
      if (jt->first == mf) return true;
    }
  }
  for (compressed_table::const_iterator it = m_compressed_data.begin();
       it != m_compressed_data.end(); ++it) {
    const std::list<std::pair<mem_fetch *, unsigned> > &lst = it->second.m_list;
    for (std::list<std::pair<mem_fetch *, unsigned> >::const_iterator jt =
             lst.begin();
         jt != lst.end(); ++jt) {
      if (jt->first == mf) return true;
    }
  }
  return false;
}

bool tlb_mshr_table::full(new_addr_type vpn, const request_key &key) const {
  if (mshr_use_compression(m_latpc_compression_enabled, key)) {
    compressed_tag tag;
    tag.base_vpn = key.base_vpn;
    tag.stride = key.stride;
    compressed_table::const_iterator iter = m_compressed_data.find(tag);

    if (iter != m_compressed_data.end()) {
      const mshr_entry &entry = iter->second;
      return entry.m_list.size() >= kLatpcCompressedMaxMerge;
    }

    const size_t total_entries = m_data.size() + m_compressed_data.size();
    return total_entries >= m_num_entries;
  }

  table::const_iterator iter = m_data.find(vpn);
  if (iter != m_data.end()) {
    const mshr_entry &entry = iter->second;
    return entry.m_list.size() >= m_max_merged;
  }

  const size_t total_entries = m_data.size() + m_compressed_data.size();
  return total_entries >= m_num_entries;
}

void tlb_mshr_table::add(new_addr_type vpn, mem_fetch *mf,
                         const request_key &key) {
  if (mshr_use_compression(m_latpc_compression_enabled, key)) {
    compressed_tag tag;
    tag.base_vpn = key.base_vpn;
    tag.stride = key.stride;

    compressed_table::iterator iter = m_compressed_data.find(tag);
    if (iter != m_compressed_data.end()) {
      mshr_entry &entry = iter->second;
      assert(entry.m_list.size() < kLatpcCompressedMaxMerge);
      const mshr_entry::request_debug_info debug_info =
          make_request_debug_info(mf);
      entry.m_list.push_back(std::make_pair(mf, key.index));
      entry.m_debug_list.push_back(debug_info);
      // Paper Algorithm 1 line 7: set only THIS request's bit. Predicted
      // siblings get their bits when their own Inserts arrive.
      entry.m_valid_mask |= mshr_index_to_bit(key.index);
      // Paper-faithful: register every participating VPN so a PTW
      // completion for ANY index of this entry routes back to it.
      // Multimap dedupe: skip if this exact (vpn, tag) is already mapped.
      {
        auto range = m_walk_vpn_to_compressed_tag.equal_range(vpn);
        bool already = false;
        for (auto it = range.first; it != range.second; ++it) {
          if (it->second.base_vpn == tag.base_vpn &&
              it->second.stride == tag.stride) {
            already = true;
            break;
          }
        }
        if (!already) m_walk_vpn_to_compressed_tag.insert({vpn, tag});
      }
      log_compressed_event("MERGE", vpn, tag, entry, &debug_info, false);
      return;
    }

    assert((m_data.size() + m_compressed_data.size()) < m_num_entries);
    mshr_entry new_entry;
    const mshr_entry::request_debug_info debug_info =
        make_request_debug_info(mf);
    new_entry.m_list.push_back(std::make_pair(mf, key.index));
    new_entry.m_debug_list.push_back(debug_info);
    new_entry.m_is_compressed = true;
    new_entry.m_base_vpn = key.base_vpn;
    new_entry.m_stride = key.stride;
    // Paper Algorithm 1 line 11: only the current request's bit at alloc.
    new_entry.m_valid_mask = mshr_index_to_bit(key.index);
    m_compressed_data[tag] = new_entry;
    // Multimap dedupe at alloc (same vpn may already be in a different entry).
    {
      auto range = m_walk_vpn_to_compressed_tag.equal_range(vpn);
      bool already = false;
      for (auto it = range.first; it != range.second; ++it) {
        if (it->second.base_vpn == tag.base_vpn &&
            it->second.stride == tag.stride) {
          already = true;
          break;
        }
      }
      if (!already) m_walk_vpn_to_compressed_tag.insert({vpn, tag});
    }
    log_compressed_event("ALLOC", vpn, tag, m_compressed_data[tag],
                         &debug_info, false);
    return;
  }

  table::iterator iter = m_data.find(vpn);
  if (iter != m_data.end()) {
    mshr_entry &entry = iter->second;
    assert(entry.m_list.size() < m_max_merged);
    entry.m_debug_list.push_back(make_request_debug_info(mf));
    entry.m_list.push_back(std::make_pair(mf, 0u));
  } else {
    assert((m_data.size() + m_compressed_data.size()) < m_num_entries);
    mshr_entry new_entry;
    new_entry.m_debug_list.push_back(make_request_debug_info(mf));
    new_entry.m_list.push_back(std::make_pair(mf, 0u));
    new_entry.m_is_compressed = false;
    new_entry.m_base_vpn = vpn;
    new_entry.m_stride = 0;
    new_entry.m_valid_mask = 0x1u;
    m_data[vpn] = new_entry;
  }
}

void tlb_mshr_table::remove(new_addr_type vpn, mem_fetch *mf,
                            const request_key &key) {
  if (mshr_use_compression(m_latpc_compression_enabled, key)) {
    compressed_tag tag;
    tag.base_vpn = key.base_vpn;
    tag.stride = key.stride;
    compressed_table::iterator iter = m_compressed_data.find(tag);
    assert(iter != m_compressed_data.end());

    mshr_entry &entry = iter->second;
    bool removed = false;
    unsigned removed_index = 0;
    std::list<mshr_entry::request_debug_info>::iterator dbg_it =
        entry.m_debug_list.begin();
    for (std::list<std::pair<mem_fetch *, unsigned> >::iterator it =
             entry.m_list.begin();
         it != entry.m_list.end(); ++it) {
      if (it->first == mf) {
        removed_index = it->second;
        entry.m_list.erase(it);
        if (dbg_it != entry.m_debug_list.end()) {
          entry.m_debug_list.erase(dbg_it);
        }
        removed = true;
        break;
      }
      if (dbg_it != entry.m_debug_list.end()) ++dbg_it;
    }
    assert(removed);

    // If no other mf is still subscribed at the removed index, clear that
    // bit of Valid Mask and drop the participating VPN from the map.
    bool any_left_at_index = false;
    for (std::list<std::pair<mem_fetch *, unsigned> >::const_iterator it =
             entry.m_list.begin();
         it != entry.m_list.end(); ++it) {
      if (it->second == removed_index) {
        any_left_at_index = true;
        break;
      }
    }
    if (!any_left_at_index) {
      entry.m_valid_mask &= ~mshr_index_to_bit(removed_index);
      // Multimap: erase only THIS (vpn, tag) pair, not all entries for vpn.
      auto range = m_walk_vpn_to_compressed_tag.equal_range(vpn);
      for (auto it = range.first; it != range.second; ++it) {
        if (it->second.base_vpn == tag.base_vpn &&
            it->second.stride == tag.stride) {
          m_walk_vpn_to_compressed_tag.erase(it);
          break;
        }
      }
    }

    if (entry.m_valid_mask == 0 && entry.m_list.empty()) {
      log_compressed_event("REMOVE_EMPTY", vpn, tag, entry, NULL, false);
      m_compressed_data.erase(iter);
    }
    return;
  }

  table::iterator iter = m_data.find(vpn);
  assert(iter != m_data.end());

  mshr_entry &entry = iter->second;
  bool removed = false;
  std::list<mshr_entry::request_debug_info>::iterator dbg_it =
      entry.m_debug_list.begin();
  for (std::list<std::pair<mem_fetch *, unsigned> >::iterator it =
           entry.m_list.begin();
       it != entry.m_list.end(); ++it) {
    if (it->first == mf) {
      entry.m_list.erase(it);
      if (dbg_it != entry.m_debug_list.end()) {
        entry.m_debug_list.erase(dbg_it);
      }
      removed = true;
      break;
    }
    if (dbg_it != entry.m_debug_list.end()) ++dbg_it;
  }
  assert(removed);

  if (entry.m_list.empty()) {
    m_data.erase(iter);
  }
}

// Paper Algorithm 1 Erase, with the distinction that clear_entry's caller
// (TLB hit during retry) already owns the mf and does NOT need a replay
// signal: this path retires matching subscribers silently rather than
// pushing them onto m_ready_mfs. The bit and entry-lifetime semantics are
// otherwise identical to mark_ready.
void tlb_mshr_table::clear_entry(new_addr_type vpn, const request_key &key) {
  if (mshr_use_compression(m_latpc_compression_enabled, key)) {
    compressed_tag tag;
    tag.base_vpn = key.base_vpn;
    tag.stride = key.stride;
    compressed_table::iterator iter = m_compressed_data.find(tag);
    if (iter == m_compressed_data.end()) return;

    mshr_entry &entry = iter->second;
    const int index = compute_index(vpn, entry.m_base_vpn, entry.m_stride);
    if (index < 0 ||
        (entry.m_valid_mask & mshr_index_to_bit((unsigned)index)) == 0) {
      log_compressed_event("CLEAR_ENTRY_NO_INDEX", vpn, tag, entry, NULL,
                           true);
      return;
    }

    // Drop the bit and retire mfs subscribed at that index silently.
    entry.m_valid_mask &= ~mshr_index_to_bit((unsigned)index);
    std::list<mshr_entry::request_debug_info>::iterator dbg_it =
        entry.m_debug_list.begin();
    for (std::list<std::pair<mem_fetch *, unsigned> >::iterator it =
             entry.m_list.begin();
         it != entry.m_list.end(); ) {
      if (it->second == (unsigned)index) {
        it = entry.m_list.erase(it);
        if (dbg_it != entry.m_debug_list.end())
          dbg_it = entry.m_debug_list.erase(dbg_it);
      } else {
        ++it;
        if (dbg_it != entry.m_debug_list.end()) ++dbg_it;
      }
    }
    // Multimap: erase only THIS (vpn, tag) pair, not all entries for vpn.
    {
      auto range = m_walk_vpn_to_compressed_tag.equal_range(vpn);
      for (auto it = range.first; it != range.second; ++it) {
        if (it->second.base_vpn == tag.base_vpn &&
            it->second.stride == tag.stride) {
          m_walk_vpn_to_compressed_tag.erase(it);
          break;
        }
      }
    }
    log_compressed_event("CLEAR_ENTRY", vpn, tag, entry, NULL, true);

    if (entry.m_valid_mask == 0 && entry.m_list.empty()) {
      m_compressed_data.erase(iter);
    }
    return;
  }

  table::iterator iter = m_data.find(vpn);
  if (iter == m_data.end()) return;
  m_data.erase(iter);
}

// Paper §5.3 / Algorithm 1 Erase: on PTW completion for `vpn`, locate the
// owning entry, resolve which index it corresponds to, clear Valid[Index],
// and move all mfs at that index from m_list onto m_ready_mfs (so the
// caller's drain loop wakes them up). The entry itself stays alive while
// other indices still have outstanding PTW work — it is freed only when
// m_valid_mask becomes 0 and m_list is empty.
void tlb_mshr_table::mark_ready(new_addr_type vpn) {
  table::iterator base_iter = m_data.find(vpn);
  if (base_iter != m_data.end()) {
    mshr_entry &entry = base_iter->second;
    // Move subscribers to ready queue and free the (baseline) entry.
    for (std::list<std::pair<mem_fetch *, unsigned> >::iterator it =
             entry.m_list.begin();
         it != entry.m_list.end(); ++it) {
      m_ready_mfs.push_back(it->first);
    }
    entry.m_list.clear();
    entry.m_debug_list.clear();
    entry.m_valid_mask = 0;
    m_data.erase(base_iter);
    return;
  }

  // Multimap: a VPN can legitimately participate in multiple compressed
  // entries (different (base, stride) groups). Iterate ALL matching tags
  // and clear each entry's bit for this VPN's index. Without this, the
  // earlier alloc's mapping could be silently overwritten by a later
  // alloc for the same VPN, orphaning the prior entry forever (the
  // lonestar-sssp deadlock signature).
  auto range = m_walk_vpn_to_compressed_tag.equal_range(vpn);
  if (range.first == range.second) {
    log_compressed_lookup_miss("MARK_READY_MISS", vpn);
    return;
  }

  bool any_cleared = false;
  for (auto walk_it = range.first; walk_it != range.second; ) {
    const compressed_tag tag = walk_it->second;
    compressed_table::iterator comp_iter = m_compressed_data.find(tag);
    if (comp_iter == m_compressed_data.end()) {
      log_compressed_lookup_miss("MARK_READY_STALE_WALK_MAP", vpn);
      walk_it = m_walk_vpn_to_compressed_tag.erase(walk_it);
      continue;
    }

    mshr_entry &entry = comp_iter->second;
    const int index = compute_index(vpn, entry.m_base_vpn, entry.m_stride);
    if (index < 0 ||
        (entry.m_valid_mask & mshr_index_to_bit((unsigned)index)) == 0) {
      log_compressed_event("MARK_READY_DUP", vpn, tag, entry, NULL, true);
      // Index already cleared — drop the stale mapping and continue.
      walk_it = m_walk_vpn_to_compressed_tag.erase(walk_it);
      continue;
    }

    // Clear bit for this index (paper §5.3 ❹).
    entry.m_valid_mask &= ~mshr_index_to_bit((unsigned)index);

    // Move all mfs at this index from m_list onto m_ready_mfs.
    std::list<mshr_entry::request_debug_info>::iterator dbg_it =
        entry.m_debug_list.begin();
    for (std::list<std::pair<mem_fetch *, unsigned> >::iterator it =
             entry.m_list.begin();
         it != entry.m_list.end(); ) {
      if (it->second == (unsigned)index) {
        m_ready_mfs.push_back(it->first);
        it = entry.m_list.erase(it);
        if (dbg_it != entry.m_debug_list.end())
          dbg_it = entry.m_debug_list.erase(dbg_it);
      } else {
        ++it;
        if (dbg_it != entry.m_debug_list.end()) ++dbg_it;
      }
    }

    log_compressed_event("MARK_READY", vpn, tag, entry, NULL, false);
    any_cleared = true;

    // Erase this (vpn, tag) mapping; the index is resolved.
    walk_it = m_walk_vpn_to_compressed_tag.erase(walk_it);

    if (entry.m_valid_mask == 0 && entry.m_list.empty()) {
      m_compressed_data.erase(comp_iter);
    }
  }

  if (!any_cleared) {
    log_compressed_lookup_miss("MARK_READY_NO_BITS_CLEARED", vpn);
  }
}

std::vector<new_addr_type> tlb_mshr_table::get_pending_vpns() const {
  std::vector<new_addr_type> result;
  // Per-index Erase removes entries as soon as the last index is cleared, so
  // every remaining baseline entry is by definition pending.
  for (const auto &kv : m_data) {
    result.push_back(kv.first);
  }
  return result;
}

std::vector<new_addr_type> tlb_mshr_table::get_pending_compressed_walk_vpns()
    const {
  std::vector<new_addr_type> result;
  // Every participating VPN of a still-pending compressed entry is in the
  // walk_vpn→tag map (entries are removed by Erase on completion).
  for (const auto &kv : m_walk_vpn_to_compressed_tag) {
    result.push_back(kv.first);
  }
  return result;
}

void tlb_mshr_table::force_clear_compressed_walk_vpn(
    new_addr_type walk_vpn) {
  // Multimap: this VPN may have multiple registered tags. Pick the first
  // matching one to identify the entry to force-clear; the loop below then
  // strips every (vpn', tag) pair whose tag matches the entry we erase.
  auto walk_it = m_walk_vpn_to_compressed_tag.find(walk_vpn);
  if (walk_it == m_walk_vpn_to_compressed_tag.end()) return;

  const compressed_tag tag = walk_it->second;
  compressed_table::iterator comp_iter = m_compressed_data.find(tag);
  if (comp_iter != m_compressed_data.end()) {
    log_compressed_event("FORCE_CLEAR", walk_vpn, tag, comp_iter->second, NULL,
                         true);
    // Unregister every (vpn', tag) pair whose tag matches this entry, so
    // probe() and future completions stop pointing at a stale tag.
    const mshr_entry &entry = comp_iter->second;
    for (auto it = m_walk_vpn_to_compressed_tag.begin();
         it != m_walk_vpn_to_compressed_tag.end(); ) {
      if (it->second.base_vpn == entry.m_base_vpn &&
          it->second.stride == entry.m_stride) {
        it = m_walk_vpn_to_compressed_tag.erase(it);
      } else {
        ++it;
      }
    }
    m_compressed_data.erase(comp_iter);
    return;
  }
  m_walk_vpn_to_compressed_tag.erase(walk_it);
}

std::vector<new_addr_type> tlb_mshr_table::get_active_vpns() const {
  std::vector<new_addr_type> result;
  for (const auto &kv : m_data) {
    result.push_back(kv.first);
  }
  return result;
}

mem_fetch *tlb_mshr_table::peek_request(new_addr_type vpn) const {
  table::const_iterator iter = m_data.find(vpn);
  if (iter == m_data.end() || iter->second.m_list.empty()) return NULL;
  return iter->second.m_list.front().first;
}

// Paper §5.3: subscriber wake-up is unchanged from baseline once mark_ready
// has moved mfs to m_ready_mfs. next_access simply drains.
mem_fetch *tlb_mshr_table::next_access() {
  assert(!m_ready_mfs.empty());
  mem_fetch *mf = m_ready_mfs.front();
  m_ready_mfs.pop_front();
  return mf;
}

void tlb_mshr_table::print_stats(FILE *fp) const {
  const size_t total_entries = m_data.size() + m_compressed_data.size();
  fprintf(fp, "  MSHR entries in use: %lu / %u\n", (unsigned long)total_entries,
          m_num_entries);
  fprintf(fp, "  LATC Compression: %s\n",
          m_latpc_compression_enabled ? "on" : "off");
  fprintf(fp, "  Baseline entries: %lu\n", (unsigned long)m_data.size());
  fprintf(fp, "  Compressed entries: %lu\n",
          (unsigned long)m_compressed_data.size());

  unsigned total_requests = 0;
  for (table::const_iterator iter = m_data.begin(); iter != m_data.end();
       ++iter) {
    total_requests += iter->second.m_list.size();
  }
  for (compressed_table::const_iterator iter = m_compressed_data.begin();
       iter != m_compressed_data.end(); ++iter) {
    total_requests += iter->second.m_list.size();
  }

  if (total_entries > 0) {
    fprintf(fp, "  Average requests per MSHR entry: %.2f\n",
            (double)total_requests / (double)total_entries);
  }
}

void tlb_mshr_table::deadlock_debug_dump(FILE *fp,
                                         unsigned long long current_cycle,
                                         unsigned max_entries) const {
  if (fp == NULL) return;

  fprintf(fp, "  Ready response queue depth: %lu\n",
          (unsigned long)m_ready_mfs.size());

  unsigned dumped = 0;
  for (table::const_iterator iter = m_data.begin();
       iter != m_data.end() && dumped < max_entries; ++iter, ++dumped) {
    const mshr_entry &entry = iter->second;
    fprintf(fp,
            "  MSHR[%u] vpn=0x%llx mask=0x%x merged=%lu",
            dumped, (unsigned long long)iter->first, entry.m_valid_mask,
            (unsigned long)entry.m_list.size());
    unsigned sample = 0;
    for (std::list<mshr_entry::request_debug_info>::const_iterator it =
             entry.m_debug_list.begin();
         it != entry.m_debug_list.end() && sample < 3; ++it, ++sample) {
      fprintf(fp,
              " mf%u={ptr=%p uid=%u sid=%u wid=%u pc=0x%llx addr=0x%llx tlb_req_cycle=%llu",
              sample, (void *)it->mf_ptr, it->uid, it->sid, it->wid,
              (unsigned long long)it->pc, (unsigned long long)it->addr,
              it->tlb_req_cycle);
      if (current_cycle > 0 && it->tlb_req_cycle > 0 &&
          current_cycle >= it->tlb_req_cycle) {
        fprintf(fp, " age=%llu",
                current_cycle - it->tlb_req_cycle);
      }
      fprintf(fp, "}");
    }
    fprintf(fp, "\n");
  }

  for (compressed_table::const_iterator iter = m_compressed_data.begin();
       iter != m_compressed_data.end() && dumped < max_entries; ++iter, ++dumped) {
    const mshr_entry &entry = iter->second;
    fprintf(fp,
            "  MSHR[%u] comp base=0x%llx stride=%d mask=0x%x merged=%lu",
            dumped, (unsigned long long)iter->first.base_vpn,
            iter->first.stride, entry.m_valid_mask,
            (unsigned long)entry.m_list.size());
    unsigned sample = 0;
    for (std::list<mshr_entry::request_debug_info>::const_iterator it =
             entry.m_debug_list.begin();
         it != entry.m_debug_list.end() && sample < 3; ++it, ++sample) {
      fprintf(fp,
              " mf%u={ptr=%p uid=%u sid=%u wid=%u pc=0x%llx addr=0x%llx tlb_req_cycle=%llu",
              sample, (void *)it->mf_ptr, it->uid, it->sid, it->wid,
              (unsigned long long)it->pc, (unsigned long long)it->addr,
              it->tlb_req_cycle);
      if (current_cycle > 0 && it->tlb_req_cycle > 0 &&
          current_cycle >= it->tlb_req_cycle) {
        fprintf(fp, " age=%llu",
                current_cycle - it->tlb_req_cycle);
      }
      fprintf(fp, "}");
    }
    fprintf(fp, "\n");
  }

  if ((m_data.size() + m_compressed_data.size()) > max_entries) {
    fprintf(fp, "  ... truncated MSHR entry dump to first %u entries\n",
            max_entries);
  }
}
