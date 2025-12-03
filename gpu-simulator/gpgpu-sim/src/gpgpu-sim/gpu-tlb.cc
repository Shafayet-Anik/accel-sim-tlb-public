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
#include <assert.h>
#include <string.h>
#include "shader.h"

// Helper function to convert status to string
const char *tlb_request_status_str(enum tlb_request_status status) {
  static const char *tlb_request_status_str[] = {
      "TLB_HIT", "TLB_MISS", "TLB_MISS_PENDING", "TLB_RESERVATION_FAIL",
      "TLB_PORT_BUSY", "TLB_READY", "TLB_PENDING"};

  assert(status < NUM_TLB_REQUEST_STATUS);
  return tlb_request_status_str[status];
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
  // Format: <entries>:<page_size_KB>:<lookup_latency>:<miss_penalty>[:<mshr_entries>:<mshr_max_merge>[:<associativity>[:<num_ports>]]]
  // Example: "64:4:1:100" (no MSHR, fully assoc)
  //          "64:4:1:100:16:4" (with MSHR, fully assoc)
  //          "1024:4:5:80:128:8:16" (with MSHR, 16-way set-assoc)
  //          "1024:4:5:80:128:8:16:16" (with MSHR, 16-way set-assoc, 16 ports)
  int ntok = sscanf(config, "%u:%u:%u:%u:%u:%u:%u:%u", &m_num_entries, &m_page_size_KB,
                    &m_lookup_latency, &m_miss_penalty, &m_mshr_entries, &m_mshr_max_merge,
                    &m_num_ways, &m_num_ports);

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
  } else {
    fprintf(stderr,
            "Error: Invalid TLB configuration string '%s'\n"
            "Expected format: "
            "<entries>:<page_size_KB>:<lookup_latency>:<miss_penalty>[:<mshr_entries>:<mshr_max_merge>[:<associativity>[:<num_ports>]]]\n"
            "Example: 64:4:1:100 (fully assoc, no MSHR)\n"
            "         64:4:1:100:16:4 (fully assoc, with MSHR)\n"
            "         1024:4:5:80:128:8:16 (16-way set-assoc, with MSHR)\n"
            "         1024:4:5:80:128:8:16:16 (16-way set-assoc, with MSHR, 16 ports)\n",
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
  // Format: <num_levels>:<L0_latency>:<L1_latency>:<L2_latency>:<L3_latency>:<pwc_enabled>:<pwc_size>
  // Example: "4:20:20:20:20:1:32"
  unsigned pwc_enabled_int = 0;
  int ntok = sscanf(config_str, "%u:%u:%u:%u:%u:%u:%u", &m_num_levels,
                    &m_level_latency[0], &m_level_latency[1],
                    &m_level_latency[2], &m_level_latency[3], &pwc_enabled_int,
                    &m_pwc_size);

  if (ntok != 7) {
    fprintf(stderr,
            "Error: Invalid page walk configuration string '%s'\n"
            "Expected format: "
            "<num_levels>:<L0_lat>:<L1_lat>:<L2_lat>:<L3_lat>:<pwc_en>:<pwc_"
            "size>\n"
            "Example: 4:20:20:20:20:1:32\n",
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

  printf(
      "Page Walk Config: %u levels, latencies [%u, %u, %u, %u], PWC %s (%u "
      "entries)\n",
      m_num_levels, m_level_latency[0], m_level_latency[1], m_level_latency[2],
      m_level_latency[3], m_pwc_enabled ? "enabled" : "disabled", m_pwc_size);
}

// ============================================================================
// page_walk_tracker implementation
// ============================================================================

void page_walk_tracker::init(const page_walk_config &config) {
  m_pwc_enabled = config.is_pwc_enabled();
  m_pwc_size = config.get_pwc_size();

  if (m_pwc_enabled) {
    m_pwc_entries.resize(m_pwc_size);
    for (unsigned i = 0; i < m_pwc_size; i++) {
      m_pwc_entries[i].m_valid = false;
    }
  }

  // Initialize statistics
  m_pwc_hits = 0;
  m_pwc_misses = 0;
  for (unsigned i = 0; i < 4; i++) {
    m_level_accesses[i] = 0;
  }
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

  m_pending_walks[vpn] = pw;
}

void page_walk_tracker::add_pending_request(new_addr_type vpn, mem_fetch *mf) {
  assert(m_pending_walks.find(vpn) != m_pending_walks.end());
  m_pending_walks[vpn].waiting_requests.push_back(mf);
}

void page_walk_tracker::initiate_multilevel_walk(
    new_addr_type vpn, mem_fetch *mf, unsigned long long start_cycle,
    const page_walk_config &config, page_size_t page_size) {
  assert(m_pending_walks.find(vpn) == m_pending_walks.end());

  pending_walk pw;
  pw.vpn = vpn;
  pw.start_cycle = start_cycle;
  pw.waiting_requests.push_back(mf);
  pw.is_multilevel = true;
  pw.page_size = page_size;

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
}

bool page_walk_tracker::pwc_lookup(new_addr_type vpn, unsigned level) {
  if (!m_pwc_enabled) return false;

  // Search PWC for this VPN and level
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

void page_walk_tracker::pwc_fill(new_addr_type vpn, unsigned level,
                                 new_addr_type pte_addr,
                                 unsigned long long cycle) {
  if (!m_pwc_enabled) return;

  // Find LRU entry to evict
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

std::list<new_addr_type> page_walk_tracker::cycle(
    unsigned long long current_cycle) {
  std::list<new_addr_type> completed_vpns;

  for (auto it = m_pending_walks.begin(); it != m_pending_walks.end();) {
    pending_walk &pw = it->second;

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
          // All levels completed - page walk done
          completed_vpns.push_back(pw.vpn);

          // Fill PWC for final level
          if (m_pwc_enabled && pw.current_level < 4) {
            pwc_fill(pw.vpn, pw.current_level, 0, current_cycle);
          }

          it = m_pending_walks.erase(it);
        }
      } else {
        ++it;
      }
    } else {
      // Single-level page walk (legacy)
      if (pw.completion_cycle <= current_cycle) {
        // Page walk completed
        completed_vpns.push_back(pw.vpn);
        it = m_pending_walks.erase(it);
      } else {
        ++it;
      }
    }
  }

  return completed_vpns;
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
    : m_name(name), m_config(config), m_core_id(core_id), m_stats(stats) {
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
  m_stall_count = 0;
  m_l2_hit_count = 0;
  m_mshr_hits = 0;
  m_mshr_merge_fail = 0;
  m_mshr_alloc_fail = 0;
  m_port_stalls = 0;
  m_current_cycle = 0;
  m_lookup_latency_remaining = 0;

  // Print initialization message
  if (m_config.is_fully_associative()) {
    printf("Created TLB %s: %u entries (fully associative), %u KB pages\n",
           m_name, m_config.get_num_entries(), m_config.get_page_size_KB());
  } else {
    printf("Created TLB %s: %u entries (%u sets x %u ways), %u KB pages\n",
           m_name, m_config.get_num_entries(), m_config.get_num_sets(),
           m_config.get_num_ways(), m_config.get_page_size_KB());
  }
}

void tlb_tag_array::set_page_walk_config(const page_walk_config &pw_config) {
  m_page_walk_config = pw_config;

  // Initialize page walk tracker if multi-level is enabled
  if (m_page_walk_config.is_enabled()) {
    m_page_walk_tracker.init(m_page_walk_config);
  }
}

tlb_tag_array::~tlb_tag_array() {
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

enum tlb_request_status tlb_tag_array::access(new_addr_type vaddr,
                                               mem_fetch *mf,
                                               unsigned long long cycle) {
  m_current_cycle = cycle;
  new_addr_type vpn = get_vpn(vaddr);

  // Step 0: Check port availability (before any TLB access)
  if (m_bandwidth_mgmt && !m_bandwidth_mgmt->port_available()) {
    m_port_stalls++;
    return TLB_PORT_BUSY;  // Port contention - retry later
  }

  // Reserve a port for this access
  if (m_bandwidth_mgmt) {
    bool reserved = m_bandwidth_mgmt->reserve_port();
    assert(reserved);  // Should always succeed after port_available() check
  }

  // Update access count
  m_access_count++;

  // Check if VPN is in TLB
  int entry_idx = find_entry(vpn);

  if (entry_idx >= 0) {
    // TLB HIT
    m_entries[entry_idx].m_last_access_time = cycle;
    m_hit_count++;
    update_stats(true, false, false);
    return TLB_HIT;
  }

  // TLB MISS - check L2 TLB if available
  if (m_l2_tlb != NULL) {
    // Check L2 TLB
    enum tlb_request_status l2_status = m_l2_tlb->probe(vaddr);

    if (l2_status == TLB_HIT) {
      // L2 TLB hit - get translation and fill L1
      new_addr_type ppn = m_l2_tlb->get_ppn(vpn);
      fill_from_l2(vpn, ppn, cycle);
      m_l2_hit_count++;

      // Update L2 TLB access time
      m_l2_tlb->access(vaddr, mf, cycle);

      // Return hit since we got the translation
      m_hit_count++;
      update_stats(true, false, false);
      return TLB_HIT;
    }
  }

  // L1 and L2 miss - handle with MSHR if enabled
  if (m_mshrs) {
    // MSHR-based miss handling
    bool mshr_hit = m_mshrs->probe(vpn);
    bool mshr_avail = !m_mshrs->full(vpn);

    if (mshr_hit && mshr_avail) {
      // MSHR HIT: Merge with existing page walk
      m_mshrs->add(vpn, mf);
      m_mshr_hits++;
      m_stall_count++;
      update_stats(false, false, true);
      return TLB_MISS_PENDING;

    } else if (!mshr_hit && mshr_avail) {
      // MSHR MISS: Allocate new entry and start page walk
      m_mshrs->add(vpn, mf);
      m_miss_count++;

      // Initiate page walk
      if (m_page_walk_config.is_enabled()) {
        m_page_walk_tracker.initiate_multilevel_walk(vpn, mf, cycle,
                                                      m_page_walk_config,
                                                      m_config.get_page_size_type());
      } else {
        m_page_walk_tracker.initiate_walk(vpn, mf, cycle,
                                           m_config.get_miss_penalty());
      }

      update_stats(false, true, false);
      return TLB_MISS_PENDING;

    } else {
      // MSHR FULL: Cannot handle this miss now
      if (mshr_hit)
        m_mshr_merge_fail++;
      else
        m_mshr_alloc_fail++;
      m_stall_count++;
      update_stats(false, false, true);
      return TLB_RESERVATION_FAIL;
    }
  } else {
    // Legacy mode: No MSHR, use old page walk tracker coalescing
    if (m_page_walk_tracker.is_walk_pending(vpn)) {
      // Add this request to the pending walk
      m_page_walk_tracker.add_pending_request(vpn, mf);
      m_stall_count++;
      update_stats(false, false, true);
      return TLB_MISS_PENDING;
    }

    // New TLB MISS - initiate page walk
    m_miss_count++;

    // Use multi-level page walk if configured, otherwise use simple walk
    if (m_page_walk_config.is_enabled()) {
      m_page_walk_tracker.initiate_multilevel_walk(vpn, mf, cycle,
                                                    m_page_walk_config,
                                                    m_config.get_page_size_type());
    } else {
      m_page_walk_tracker.initiate_walk(vpn, mf, cycle,
                                         m_config.get_miss_penalty());
    }

    update_stats(false, true, false);
    return TLB_MISS;
  }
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

  // Allocate new entry
  allocate_entry(vpn, ppn, cycle);
}

void tlb_tag_array::fill_from_l2(new_addr_type vpn, new_addr_type ppn,
                                 unsigned long long cycle) {
  // Fill L1 TLB from L2 (no page walk needed)
  // This is called when L1 misses but L2 hits
  allocate_entry(vpn, ppn, cycle);
}

void tlb_tag_array::cycle(unsigned long long current_cycle) {
  m_current_cycle = current_cycle;

  // Replenish TLB port bandwidth
  if (m_bandwidth_mgmt) {
    m_bandwidth_mgmt->replenish();
  }

  // Process page walks
  std::list<new_addr_type> completed_vpns =
      m_page_walk_tracker.cycle(current_cycle);

  // Fill TLB for completed page walks
  for (auto vpn : completed_vpns) {
    // Simulate translation (identity mapping for now)
    new_addr_type ppn = simulate_translation(vpn);

    // Fill this TLB entry
    fill(vpn, ppn, current_cycle);

    // If this is an L1 TLB and L2 exists, also fill L2
    if (m_l2_tlb != NULL) {
      m_l2_tlb->fill(vpn, ppn, current_cycle);
    }

    // Mark MSHR entry as ready if MSHR is enabled and VPN is in MSHR
    if (m_mshrs && m_mshrs->probe(vpn)) {
      m_mshrs->mark_ready(vpn);
    }

    // Note: The waiting mem_fetch requests are handled by the caller
    // (ldst_unit), which will retry the TLB access next cycle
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
  fprintf(fp, "\n============= %s Statistics (Core %u) =============\n", m_name,
          m_core_id);
  fprintf(fp, "Total Accesses:  %llu\n", m_access_count);
  fprintf(fp, "Total Hits:      %llu\n", m_hit_count);
  fprintf(fp, "Total Misses:    %llu\n", m_miss_count);
  fprintf(fp, "Total Stalls:    %llu\n", m_stall_count);

  if (m_l2_tlb != NULL) {
    fprintf(fp, "L2 Hits:         %llu\n", m_l2_hit_count);
  }

  if (m_access_count > 0) {
    float hit_rate = (float)m_hit_count / (float)m_access_count;
    float miss_rate = (float)m_miss_count / (float)m_access_count;
    fprintf(fp, "Hit Rate:        %.4f (%.2f%%)\n", hit_rate,
            hit_rate * 100.0f);
    fprintf(fp, "Miss Rate:       %.4f (%.2f%%)\n", miss_rate,
            miss_rate * 100.0f);

    if (m_l2_tlb != NULL && m_miss_count > 0) {
      float l2_hit_rate = (float)m_l2_hit_count / (float)m_miss_count;
      fprintf(fp, "L2 Hit Rate:     %.4f (%.2f%%) [of L1 misses]\n",
              l2_hit_rate, l2_hit_rate * 100.0f);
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

  // Print port configuration and statistics if enabled
  if (m_config.is_port_modeling_enabled()) {
    fprintf(fp, "\n--- Port Configuration ---\n");
    fprintf(fp, "Num Ports:       %u\n", m_config.get_num_ports());
    fprintf(fp, "Port Latency:    %u cycle(s)\n", m_config.get_port_latency());
    fprintf(fp, "Port Stalls:     %llu\n", m_port_stalls);

    if (m_access_count > 0) {
      float port_stall_rate = (float)m_port_stalls / (float)m_access_count;
      fprintf(fp, "Port Stall Rate: %.4f (%.2f%%)\n", port_stall_rate,
              port_stall_rate * 100.0f);
    }

    if (m_bandwidth_mgmt) {
      fprintf(fp, "Current Free Ports: %u / %u\n",
              m_bandwidth_mgmt->get_free_ports(), m_config.get_num_ports());
    }
  }

  // Print multi-level page walk statistics if enabled
  if (m_page_walk_config.is_enabled()) {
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
    for (unsigned i = 0; i < m_page_walk_config.get_num_levels(); i++) {
      const char *level_names[] = {"PML4", "PDPT", "PD", "PT"};
      fprintf(fp, "  Level %u (%s): %llu\n", i, level_names[i],
              m_page_walk_tracker.get_level_accesses(i));
    }

    if (m_page_walk_config.is_pwc_enabled()) {
      fprintf(fp, "\nPage Walk Cache (PWC) Statistics:\n");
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

  // Print occupancy
  unsigned valid_entries = 0;
  for (unsigned i = 0; i < m_entries.size(); i++) {
    if (m_entries[i].m_valid) valid_entries++;
  }
  fprintf(fp, "\nOccupancy:       %u / %u (%.2f%%)\n", valid_entries,
          m_config.get_num_entries(),
          (float)valid_entries / (float)m_config.get_num_entries() * 100.0f);
}

void tlb_tag_array::print_stats(FILE *fp) const {
  // Print detailed TLB statistics including MSHR stats
  print(fp);
}

bool tlb_tag_array::is_full() const {
  for (unsigned i = 0; i < m_entries.size(); i++) {
    if (!m_entries[i].m_valid) return false;
  }
  return true;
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

unsigned tlb_tag_array::find_lru_entry(new_addr_type vpn) const {
  assert(m_entries.size() > 0);

  unsigned set_index = get_set_index(vpn);
  unsigned lru_idx = get_entry_index(set_index, 0);
  unsigned long long oldest_time = ULLONG_MAX;

  // Search for invalid entry first (prefer over eviction)
  for (unsigned way = 0; way < m_config.get_num_ways(); way++) {
    unsigned idx = get_entry_index(set_index, way);

    if (!m_entries[idx].m_valid) {
      return idx;  // Use invalid entry
    }

    // Track LRU among valid entries
    if (m_entries[idx].m_last_access_time < oldest_time) {
      oldest_time = m_entries[idx].m_last_access_time;
      lru_idx = idx;
    }
  }

  // All entries valid, return LRU
  return lru_idx;
}

void tlb_tag_array::allocate_entry(new_addr_type vpn, new_addr_type ppn,
                                   unsigned long long cycle) {
  // Find LRU entry in the set for this VPN
  unsigned entry_idx = find_lru_entry(vpn);

  // Allocate entry
  m_entries[entry_idx].m_valid = true;
  m_entries[entry_idx].m_vpn = vpn;
  m_entries[entry_idx].m_ppn = ppn;
  m_entries[entry_idx].m_last_access_time = cycle;
}

void tlb_tag_array::update_stats(bool hit, bool miss, bool stall) {
  // Update per-shader statistics if stats object exists
  if (m_stats) {
    if (m_stats->m_num_tlb_accesses) {
      m_stats->m_num_tlb_accesses[m_core_id]++;
    }
    if (hit && m_stats->m_num_tlb_hits) {
      m_stats->m_num_tlb_hits[m_core_id]++;
    }
    if (!hit && m_stats->m_num_tlb_misses) {
      m_stats->m_num_tlb_misses[m_core_id]++;
    }
  }
}

//////////////////////////
// TLB MSHR Implementation
//////////////////////////

tlb_mshr_table::tlb_mshr_table(unsigned num_entries, unsigned max_merged)
    : m_num_entries(num_entries), m_max_merged(max_merged) {
  // Initialize empty MSHR table
}

tlb_mshr_table::~tlb_mshr_table() {
  // Clean up any remaining entries
  m_data.clear();
  m_current_response.clear();
}

bool tlb_mshr_table::probe(new_addr_type vpn) const {
  // Check if VPN already has an MSHR entry
  return m_data.find(vpn) != m_data.end();
}

bool tlb_mshr_table::full(new_addr_type vpn) const {
  table::const_iterator iter = m_data.find(vpn);
  
  if (iter != m_data.end()) {
    // Entry exists - check if we can merge
    const mshr_entry &entry = iter->second;
    return entry.m_list.size() >= m_max_merged;
  } else {
    // No entry - check if we can allocate a new one
    return m_data.size() >= m_num_entries;
  }
}

void tlb_mshr_table::add(new_addr_type vpn, mem_fetch *mf) {
  table::iterator iter = m_data.find(vpn);
  
  if (iter != m_data.end()) {
    // Merge with existing entry
    mshr_entry &entry = iter->second;
    assert(entry.m_list.size() < m_max_merged);
    entry.m_list.push_back(mf);
  } else {
    // Allocate new entry
    assert(m_data.size() < m_num_entries);
    mshr_entry new_entry;
    new_entry.m_list.push_back(mf);
    new_entry.m_ready = false;
    m_data[vpn] = new_entry;
  }
}

void tlb_mshr_table::mark_ready(new_addr_type vpn) {
  table::iterator iter = m_data.find(vpn);
  assert(iter != m_data.end());  // Entry must exist
  
  mshr_entry &entry = iter->second;
  assert(!entry.m_ready);  // Should not already be ready
  entry.m_ready = true;
  
  // Add to ready queue
  m_current_response.push_back(vpn);
}

mem_fetch *tlb_mshr_table::next_access() {
  assert(!m_current_response.empty());
  
  // Get next ready VPN
  new_addr_type vpn = m_current_response.front();
  
  table::iterator iter = m_data.find(vpn);
  assert(iter != m_data.end());
  mshr_entry &entry = iter->second;
  assert(entry.m_ready);
  assert(!entry.m_list.empty());
  
  // Pop one request from the list
  mem_fetch *mf = entry.m_list.front();
  entry.m_list.pop_front();
  
  // If list is empty, remove entry
  if (entry.m_list.empty()) {
    m_data.erase(iter);
    m_current_response.pop_front();
  }
  
  return mf;
}

void tlb_mshr_table::print_stats(FILE *fp) const {
  fprintf(fp, "  MSHR entries in use: %lu / %u\n", m_data.size(), m_num_entries);
  
  unsigned total_requests = 0;
  for (table::const_iterator iter = m_data.begin(); iter != m_data.end(); ++iter) {
    total_requests += iter->second.m_list.size();
  }
  
  if (!m_data.empty()) {
    fprintf(fp, "  Average requests per MSHR entry: %.2f\n",
            (double)total_requests / m_data.size());
  }
}
