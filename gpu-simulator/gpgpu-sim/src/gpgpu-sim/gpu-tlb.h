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

#ifndef GPU_TLB_H
#define GPU_TLB_H

#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <list>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <zlib.h>
#include "../abstract_hardware_model.h"
#include "mem_fetch.h"
#include "TLB_models/LatPC.h"
#include "TLB_models/LatPCRegularity.h"
#include "stats.h"

// Forward declarations
class shader_core_stats;

// TLB request status is defined in stats.h

// TLB replacement policy
enum tlb_replacement_policy_t { TLB_LRU, TLB_FIFO };

// Page size types
enum page_size_t {
  PAGE_4KB = 0,   // 12-bit offset, 4096 bytes
  PAGE_2MB = 1,   // 21-bit offset, 2097152 bytes
  PAGE_1GB = 2    // 30-bit offset (future support)
};

// Page size information
struct page_size_info {
  page_size_t type;
  unsigned size_KB;           // Size in kilobytes
  unsigned size_bytes;        // Size in bytes
  unsigned offset_bits;       // Number of bits for page offset
  new_addr_type offset_mask;  // Mask for extracting page offset
  const char *name;           // Human-readable name
};

const char *tlb_request_status_str(enum tlb_request_status status);
const char *page_size_str(page_size_t ps);
page_size_info get_page_size_info(page_size_t ps);

// TLB entry structure
struct tlb_entry {
  tlb_entry() {
    m_valid = false;
    m_vpn = 0;
    m_ppn = 0;
    m_last_access_time = 0;
    m_protect_until_cycle = 0;
    m_protect_remaining = 0;
    m_is_ctf_fill = false;
  }

  bool m_valid;
  new_addr_type m_vpn;           // Virtual Page Number
  new_addr_type m_ppn;           // Physical Page Number
  unsigned long long m_last_access_time;   // For LRU replacement
  unsigned long long m_protect_until_cycle; // Dead-entry eviction protection (cycle-deadline mode)
  unsigned char m_protect_remaining;        // Dead-entry eviction protection (event-count mode):
                                             // contention events remaining before unprotected; 0 = unprotected
  // True while this entry was installed by CTF (contiguous prefetch), not a
  // demand access.  Cleared to false on the first demand hit.  CTF fills skip
  // sets where no invalid or CTF-marked victim exists, so demand entries are
  // never evicted by CTF.
  bool m_is_ctf_fill;
};

// TLB configuration class
class tlb_config {
 public:
  tlb_config() {
    m_valid = false;
    m_disabled = false;
    m_config_string = NULL;
    m_num_entries = 0;
    m_page_size_KB = 4;
    m_page_size_bytes = 4096;
    m_page_size_type = PAGE_4KB;
    m_page_offset_bits = 12;
    m_page_offset_mask = 0xFFF;
    m_lookup_latency = 1;
    m_miss_penalty = 100;
    m_replacement_policy = TLB_LRU;
    m_mshr_enabled = false;
    m_mshr_entries = 0;
    m_mshr_max_merge = 0;
    // Set-associative configuration (default: fully associative)
    m_num_ways = 0;
    m_num_sets = 1;
    m_fully_associative = true;
    // Port configuration (default: unlimited ports - no contention)
    m_num_ports = UINT_MAX;
    m_port_latency = 1;
    m_port_modeling_enabled = false;
    // Temporal miss sampling
    m_miss_sample_interval = 1000;
  }

  void init(char *config);

  bool disabled() const {
    // TLB is disabled if explicitly disabled OR if not initialized
    return m_disabled || !m_valid;
  }
  unsigned get_num_entries() const { return m_num_entries; }
  unsigned get_page_size_KB() const { return m_page_size_KB; }
  unsigned get_page_size_bytes() const { return m_page_size_bytes; }
  page_size_t get_page_size_type() const { return m_page_size_type; }
  unsigned get_page_offset_bits() const { return m_page_offset_bits; }
  new_addr_type get_page_offset_mask() const { return m_page_offset_mask; }
  unsigned get_lookup_latency() const { return m_lookup_latency; }
  unsigned get_miss_penalty() const { return m_miss_penalty; }
  tlb_replacement_policy_t get_replacement_policy() const {
    return m_replacement_policy;
  }
  bool mshr_enabled() const { return m_mshr_enabled; }
  unsigned get_mshr_entries() const { return m_mshr_entries; }
  unsigned get_mshr_max_merge() const { return m_mshr_max_merge; }

  // Set-associative accessors
  unsigned get_num_ways() const { return m_num_ways; }
  unsigned get_num_sets() const { return m_num_sets; }
  bool is_fully_associative() const { return m_fully_associative; }

  // Port accessors
  unsigned get_num_ports() const { return m_num_ports; }
  unsigned get_port_latency() const { return m_port_latency; }
  bool is_port_modeling_enabled() const { return m_port_modeling_enabled; }

  // Temporal miss sampling accessor
  unsigned get_miss_sample_interval() const { return m_miss_sample_interval; }

  char *m_config_string;

 private:
  void exit_parse_error();

  bool m_valid;
  bool m_disabled;
  unsigned m_num_entries;
  unsigned m_page_size_KB;
  unsigned m_page_size_bytes;
  page_size_t m_page_size_type;
  unsigned m_page_offset_bits;       // Number of bits for page offset (12 for 4KB, 21 for 2MB)
  new_addr_type m_page_offset_mask;  // Mask for extracting offset (0xFFF for 4KB, 0x1FFFFF for 2MB)
  unsigned m_lookup_latency;
  unsigned m_miss_penalty;
  tlb_replacement_policy_t m_replacement_policy;
  // MSHR (Miss Status Holding Register) configuration
  bool m_mshr_enabled;               // Whether MSHR is enabled
  unsigned m_mshr_entries;           // Max concurrent TLB misses (16 for L1, 128 for L2)
  unsigned m_mshr_max_merge;         // Max requests per MSHR entry (4 typical)
  // Set-associative configuration
  unsigned m_num_ways;               // Ways per set (associativity)
  unsigned m_num_sets;               // Number of sets
  bool m_fully_associative;          // True if num_sets == 1
  // Port configuration
  unsigned m_num_ports;              // Number of parallel lookup ports
  unsigned m_port_latency;           // Cycles port remains occupied
  bool m_port_modeling_enabled;      // Whether to model port contention
  // Temporal miss sampling
  unsigned m_miss_sample_interval;   // Cycles per sampling window (9th config field)
};

// Page walk configuration for multi-level page tables
class page_walk_config {
 public:
  page_walk_config() {
    m_config_string = NULL;
    m_enabled = false;
    m_num_levels = 4;  // x86-64 4-level page table
    m_level_latency[0] = 20;  // PML4
    m_level_latency[1] = 20;  // PDPT
    m_level_latency[2] = 20;  // PD
    m_level_latency[3] = 20;  // PT
    m_pwc_enabled = false;
    m_pwc_size = 32;  // Page Walk Cache size
    // Multi-level PWC configuration (default: single-level)
    m_pwc_multilevel = false;
    m_pwc_l1_size = 16;  // PML4 level cache
    m_pwc_l2_size = 16;  // PDPT level cache
    m_pwc_l3_size = 16;  // PD level cache
    // Parallel walker configuration (default: sequential mode)
    m_parallel_walkers_enabled = false;
    m_num_walkers = 1;           // Sequential by default
    m_page_walk_queue_size = 16; // Small queue for sequential mode
    m_memory_ports = 16;         // Memory ports for PT access
    m_pwc_latency = 20;          // Default PWC latency
  }

  void init(const char *config_str);

  bool is_enabled() const { return m_enabled; }
  unsigned get_num_levels() const { return m_num_levels; }
  unsigned get_level_latency(unsigned level) const {
    return (level < 4) ? m_level_latency[level] : 0;
  }
  unsigned get_total_latency() const {
    unsigned total = 0;
    for (unsigned i = 0; i < m_num_levels; i++) {
      total += m_level_latency[i];
    }
    return total;
  }
  bool is_pwc_enabled() const { return m_pwc_enabled; }
  unsigned get_pwc_size() const { return m_pwc_size; }

  // Multi-level PWC accessors
  bool is_pwc_multilevel() const { return m_pwc_multilevel; }
  unsigned get_pwc_l1_size() const { return m_pwc_l1_size; }
  unsigned get_pwc_l2_size() const { return m_pwc_l2_size; }
  unsigned get_pwc_l3_size() const { return m_pwc_l3_size; }

  // Parallel walker accessors
  bool is_parallel_walkers_enabled() const { return m_parallel_walkers_enabled; }
  unsigned get_num_walkers() const { return m_num_walkers; }
  unsigned get_page_walk_queue_size() const { return m_page_walk_queue_size; }
  unsigned get_memory_ports() const { return m_memory_ports; }
  unsigned get_pwc_latency() const { return m_pwc_latency; }

  const char *m_config_string;

 private:
  bool m_enabled;
  unsigned m_pwc_latency; // Latency for PWC hit
  unsigned m_num_levels;      // Number of page table levels (default 4 for x86-64)
  unsigned m_level_latency[4]; // Latency for each level access
  bool m_pwc_enabled;         // Page Walk Cache enabled
  unsigned m_pwc_size;        // PWC entries (single-level)
  // Multi-level PWC configuration
  bool m_pwc_multilevel;      // Multi-level PWC enabled
  unsigned m_pwc_l1_size;     // L1 PWC size (PML4 level)
  unsigned m_pwc_l2_size;     // L2 PWC size (PDPT level)
  unsigned m_pwc_l3_size;     // L3 PWC size (PD level)
  // Parallel walker configuration
  bool m_parallel_walkers_enabled;  // Enable parallel page walkers
  unsigned m_num_walkers;           // Number of concurrent walkers (16)
  unsigned m_page_walk_queue_size;  // Page walk queue size (128)
  unsigned m_memory_ports;          // Memory ports for PT access (16)
};

// Page walk request structure for parallel walker queue
struct page_walk_request {
  page_walk_request() {
    vpn = 0;
    page_size = PAGE_4KB;
    total_levels = 4;
    page_fault_latency = 0;
    mf = NULL;
    enqueue_cycle = 0;
    priority = 0;
  }

  new_addr_type vpn;               // Virtual Page Number being walked
  page_size_t page_size;           // Page size (determines walk depth)
  unsigned total_levels;           // Total levels to walk (4 for 4KB, 3 for 2MB)
  unsigned page_fault_latency;     // Extra latency after PT walk completion
  mem_fetch *mf;                   // Associated memory fetch
  unsigned long long enqueue_cycle; // Cycle when enqueued
  unsigned priority;               // Priority for scheduling (higher = more urgent)
  std::vector<new_addr_type> latp_fill_vpns; // Demand+prefetch VPNs satisfied by this walk
  latpc_regularity_info latp_info; // Regularity metadata used to derive the fill set
};

struct completed_page_walk {
  completed_page_walk() : walk_vpn(0) {}

  new_addr_type walk_vpn;                // VPN token used to release the MSHR entry
  std::vector<new_addr_type> fill_vpns;  // All VPNs returned by this PTW
  latpc_regularity_info latp_info;       // Metadata used to derive the fill set
};

// Page walk queue - manages pending page walk requests
class page_walk_queue {
 public:
  page_walk_queue(unsigned max_size);

  // Queue status queries
  bool full() const { return m_queue.size() >= m_max_size; }
  bool empty() const { return m_queue.empty(); }
  unsigned size() const { return m_queue.size(); }
  unsigned get_max_size() const { return m_max_size; }

  // Queue operations
  void enqueue(const page_walk_request &req);
  page_walk_request dequeue();  // Returns next request (FIFO order)

  // Check if a walk for a given VPN is already queued
  bool contains(new_addr_type vpn) const {
    for (const auto &req : m_queue) {
      if (req.vpn == vpn) return true;
    }
    return false;
  }

  // Statistics
  unsigned long long get_enqueued_count() const { return m_enqueued_count; }
  unsigned long long get_dequeued_count() const { return m_dequeued_count; }
  unsigned long long get_queue_full_stalls() const { return m_queue_full_stalls; }

 private:
  unsigned m_max_size;
  std::list<page_walk_request> m_queue;

  // Statistics
  unsigned long long m_enqueued_count;
  unsigned long long m_dequeued_count;
  unsigned long long m_queue_full_stalls;
};

// Memory port arbiter - manages memory ports for page table accesses
class memory_port_arbiter {
 public:
  memory_port_arbiter(unsigned num_ports);

  // Try to reserve a memory port for page table access
  bool reserve_port();

  // Release a port (called when PT access completes)
  void release_port();

  // Query port availability
  bool port_available() const;
  unsigned get_free_ports() const;
  unsigned get_occupied_ports() const { return m_occupied_ports; }
  unsigned get_num_ports() const { return m_num_ports; }

  // Statistics
  unsigned long long get_port_conflicts() const { return m_port_conflicts; }

 private:
  unsigned m_num_ports;
  unsigned m_occupied_ports;
  unsigned long long m_port_conflicts;  // Count of failed reserve attempts
};

// Page Walk Cache entry (caches intermediate page table entries)
struct pwc_entry {
  pwc_entry() {
    m_valid = false;
    m_vpn = 0;
    m_level = 0;
    m_pte_addr = 0;
    m_last_access = 0;
    m_vpn_mask = 0;
  }

  bool m_valid;
  new_addr_type m_vpn;           // VPN bits for this level
  unsigned m_level;              // Which PT level this caches (0=PML4, 1=PDPT, 2=PD, 3=PT)
  new_addr_type m_pte_addr;      // Page table entry address
  unsigned long long m_last_access;
  new_addr_type m_vpn_mask;      // VPN mask for this level (for multi-level PWC)
};

// Page walk tracker - handles TLB miss page table walks with multi-level support
class page_walk_tracker {
 public:
  page_walk_tracker() {
    m_pwc_enabled = false;
    m_pwc_size = 0;
    m_parallel_mode_enabled = false;
    m_walk_queue = NULL;
    m_memory_arbiter = NULL;
    m_num_walkers = 1;
    m_parallel_walks_initiated = 0;
    m_parallel_walks_completed = 0;
    m_walker_utilization_cycles = 0;
    m_pwc_latency = 20;
    m_total_walks_initiated = 0;
    m_total_walks_completed = 0;
    m_total_walk_levels_requested = 0;
    m_page_fault_latency_4kb = 0;
    m_page_fault_latency_2mb = 0;
    m_page_faults_4kb = 0;
    m_page_faults_2mb = 0;
  }

  // Initialize with page walk configuration
  void init(const page_walk_config &config);
  void set_page_fault_latencies(unsigned latency_4kb, unsigned latency_2mb);

  // Check if a page walk is pending for this VPN
  bool is_walk_pending(new_addr_type vpn) const {
    // Sequential mode: check pending_walks map
    if (m_pending_walks.find(vpn) != m_pending_walks.end()) return true;
    // Parallel mode: check walker slots and walk queue
    for (const auto &slot : m_walker_slots) {
      if (slot.active && slot.vpn == vpn) return true;
    }
    if (m_walk_queue != NULL && m_walk_queue->contains(vpn)) return true;
    return false;
  }

  // Initiate a new page walk (single-level, legacy)
  void initiate_walk(new_addr_type vpn, mem_fetch *mf,
                     unsigned long long start_cycle, unsigned latency);

  // Initiate a multi-level page walk (x86-64 4-level for 4KB, 3-level for 2MB)
  void initiate_multilevel_walk(new_addr_type vpn, mem_fetch *mf,
                                unsigned long long start_cycle,
                                const page_walk_config &config,
                                page_size_t page_size = PAGE_4KB,
                                unsigned latpc_extra_latency = 0,
                                const latpc_regularity_info &latp_info =
                                    latpc_regularity_info());

  // Add a request to an existing pending walk
  void add_pending_request(new_addr_type vpn, mem_fetch *mf);

  // Parallel walker methods
  bool initiate_parallel_walk(new_addr_type vpn, mem_fetch *mf,
                              unsigned long long cycle,
                              const page_walk_config &config,
                              page_size_t page_size = PAGE_4KB,
                              unsigned latpc_extra_latency = 0,
                              const latpc_regularity_info &latp_info =
                                  latpc_regularity_info());
  bool is_parallel_walker_queue_full() const;
  unsigned get_num_active_walkers() const;
  unsigned get_walk_queue_depth() const;
  unsigned get_walk_queue_capacity() const;

  // Process page walks - returns completed walk tokens and all VPNs they fill.
  std::list<completed_page_walk> cycle(unsigned long long current_cycle);

  // Get waiting requests for a completed walk
  std::list<mem_fetch *> get_waiting_requests(new_addr_type vpn);

  // Get number of pending walks
  unsigned num_pending_walks() const { return m_pending_walks.size(); }

  // Statistics wrapper
  unsigned long long get_queue_full_stalls() const;
  unsigned long long get_total_walk_service_time() const { return m_total_walk_service_time; }
  unsigned long long get_total_walks_initiated() const {
    return m_total_walks_initiated;
  }
  unsigned long long get_total_walks_completed() const {
    return m_total_walks_completed;
  }
  unsigned long long get_total_walk_levels_requested() const {
    return m_total_walk_levels_requested;
  }
  unsigned long long get_total_page_faults() const {
    return m_page_faults_4kb + m_page_faults_2mb;
  }
  unsigned long long get_page_faults_4kb() const { return m_page_faults_4kb; }
  unsigned long long get_page_faults_2mb() const { return m_page_faults_2mb; }

  // Statistics for queueing analysis
  unsigned long long m_total_queue_latency;
  unsigned long long m_total_concurrent_walkers;
  unsigned m_max_queue_depth;

  // PWC operations
  bool pwc_lookup(new_addr_type vpn, unsigned level);
  void pwc_fill(new_addr_type vpn, unsigned level, new_addr_type pte_addr,
                unsigned long long cycle);

  // Statistics
  unsigned long long get_pwc_hits() const { return m_pwc_hits; }
  unsigned long long get_pwc_misses() const { return m_pwc_misses; }
  unsigned long long get_level_accesses(unsigned level) const {
    return (level < 4) ? m_level_accesses[level] : 0;
  }

  // Multi-level PWC statistics
  unsigned long long get_pwc_l1_hits() const { return m_pwc_l1_hits; }
  unsigned long long get_pwc_l1_misses() const { return m_pwc_l1_misses; }
  unsigned long long get_pwc_l2_hits() const { return m_pwc_l2_hits; }
  unsigned long long get_pwc_l2_misses() const { return m_pwc_l2_misses; }
  unsigned long long get_pwc_l3_hits() const { return m_pwc_l3_hits; }
  unsigned long long get_pwc_l3_misses() const { return m_pwc_l3_misses; }

  // Parallel walker statistics
  unsigned long long get_parallel_walks_initiated() const {
    return m_parallel_walks_initiated;
  }
  unsigned long long get_parallel_walks_completed() const {
    return m_parallel_walks_completed;
  }
  unsigned long long get_walker_utilization_cycles() const {
    return m_walker_utilization_cycles;
  }

 private:
  struct pending_walk {
    new_addr_type vpn;
    unsigned long long start_cycle;
    unsigned long long completion_cycle;
    std::list<mem_fetch *> waiting_requests;

    // Multi-level page walk state
    bool is_multilevel;
    page_size_t page_size;       // Page size for this walk (determines walk depth)
    unsigned current_level;      // Current level being accessed
    unsigned total_levels;       // Total levels to walk (4 for 4KB, 3 for 2MB)
    unsigned levels_remaining;   // Levels left to access
    unsigned level_latency[4];   // Latency for each level
    unsigned page_fault_latency; // Extra latency after walk completion
    unsigned long long page_fault_complete_cycle; // 0 means no fault stage pending
    std::vector<new_addr_type> latp_fill_vpns;
    latpc_regularity_info latp_info;
  };

  // Parallel page walk state - tracks concurrent walks
  struct parallel_pending_walk {
    parallel_pending_walk() {
      vpn = 0;
      page_size = PAGE_4KB;
      total_levels = 4;
      current_level = 0;
      page_fault_latency = 0;
      page_fault_complete_cycle = 0;
      walker_id = 0;
      mf = NULL;
      active = false;
      for (int i = 0; i < 4; i++) {
        level_start_cycle[i] = 0;
        level_complete_cycle[i] = 0;
        level_port_reserved[i] = false;
        level_pwc_lookup_done[i] = false;
      }
    }

    new_addr_type vpn;
    page_size_t page_size;
    unsigned total_levels;
    unsigned current_level;           // Current level being processed
    unsigned page_fault_latency;      // Extra latency after walk completion
    unsigned long long page_fault_complete_cycle; // 0 means no fault stage pending
    unsigned walker_id;               // Which walker is processing this
    mem_fetch *mf;                    // Associated memory fetch
    bool active;                      // Is this walker slot active?
    std::vector<new_addr_type> latp_fill_vpns;
    latpc_regularity_info latp_info;

    // Per-level state
    unsigned long long level_start_cycle[4];
    unsigned long long level_complete_cycle[4]; // When each level completes
    bool level_port_reserved[4];      // Has port been reserved for this level?
    bool level_pwc_lookup_done[4];    // Has PWC lookup been performed/skipped?
    unsigned long long start_cycle; // When the walk actually started (service start)
  };

  std::map<new_addr_type, pending_walk> m_pending_walks;

  // Parallel walker infrastructure
  bool m_parallel_mode_enabled;
  page_walk_queue *m_walk_queue;
  memory_port_arbiter *m_memory_arbiter;
  std::vector<parallel_pending_walk> m_walker_slots;  // One slot per walker
  unsigned m_num_walkers;

  // Parallel walker statistics
  unsigned long long m_parallel_walks_initiated;
  unsigned long long m_parallel_walks_completed;
  unsigned long long m_walker_utilization_cycles;  // Sum of cycles with active walkers
  unsigned long long m_total_walk_service_time; // Time from start of service to completion
  unsigned long long m_total_walks_initiated;   // Walks that successfully entered the walker pipeline
  unsigned long long m_total_walks_completed;   // Walks that fully completed all levels
  unsigned long long m_total_walk_levels_requested;  // Sum of configured levels across initiated walks

  // Page Walk Cache
  bool m_pwc_enabled;
  unsigned m_pwc_size;
  std::vector<pwc_entry> m_pwc_entries;

  // Multi-level PWC (per-level caches)
  std::vector<pwc_entry> m_pwc_l1;  // PML4 (level 0) cache
  std::vector<pwc_entry> m_pwc_l2;  // PDPT (level 1) cache
  std::vector<pwc_entry> m_pwc_l3;  // PD (level 2) cache

  // Statistics
  unsigned long long m_pwc_hits;
  unsigned long long m_pwc_misses;
  unsigned long long m_level_accesses[4];  // Accesses per PT level
  unsigned m_level_latency[4];             // Latency for each level
  unsigned m_pwc_latency;                  // PWC hit latency

  // Multi-level PWC statistics
  unsigned long long m_pwc_l1_hits;
  unsigned long long m_pwc_l1_misses;
  unsigned long long m_pwc_l2_hits;
  unsigned long long m_pwc_l2_misses;
  unsigned long long m_pwc_l3_hits;
  unsigned long long m_pwc_l3_misses;

  // Helper method to get VPN mask for level-specific PWC lookups
  new_addr_type get_vpn_mask_for_level(unsigned level) const;
  unsigned get_page_fault_latency(new_addr_type vpn, page_size_t page_size);
  unsigned m_page_fault_latency_4kb;
  unsigned m_page_fault_latency_2mb;
  unsigned long long m_page_faults_4kb;
  unsigned long long m_page_faults_2mb;
  std::unordered_set<new_addr_type> m_resident_vpn_4kb;
  std::unordered_set<new_addr_type> m_resident_vpn_2mb;
};

// MSHR (Miss Status Holding Register) table for TLB
// Manages concurrent TLB misses and request coalescing
class tlb_mshr_table {
 public:
  struct request_key {
    request_key()
        : use_compression(false),
          base_vpn(0),
          stride(0),
          index(0),
          valid_mask(0x1u) {}

    bool use_compression;
    new_addr_type base_vpn;
    int stride;
    unsigned index;
    unsigned valid_mask;
  };

  tlb_mshr_table(unsigned num_entries, unsigned max_merged);
  ~tlb_mshr_table();

  void set_latpc_compression(bool enabled) { m_latpc_compression_enabled = enabled; }

  // Check if an entry exists for this walk VPN (completion path).
  bool probe(new_addr_type vpn) const;

  // Check if a matching entry exists for this request.
  bool probe(new_addr_type vpn, const request_key &key) const;

  // Check if this exact request is already merged for the matching entry.
  bool has_request(new_addr_type vpn, mem_fetch *mf, const request_key &key) const;

  // Key-agnostic check: is this mf tracked in any entry (compressed or not)?
  // Used by the fast retry path to avoid calling classify() on every retry.
  bool has_any_request(mem_fetch *mf) const;

  // Check if can allocate/merge for this request.
  bool full(new_addr_type vpn, const request_key &key) const;

  // Add or merge request.
  void add(new_addr_type vpn, mem_fetch *mf, const request_key &key);

  // Remove a previously added request (used to rollback failed walk enqueue).
  void remove(new_addr_type vpn, mem_fetch *mf, const request_key &key);

  // Clear an entire VPN entry, regardless of which requests remain merged into it.
  void clear_entry(new_addr_type vpn, const request_key &key);

  // Mark page walk complete, entry ready to release merged requests.
  void mark_ready(new_addr_type vpn);

  // Get next ready request.
  mem_fetch *next_access();

  // Check for ready entries (mfs whose index has been erased).
  bool access_ready() const { return !m_ready_mfs.empty(); }

  // Get number of entries currently in use.
  unsigned get_num_entries() const {
    return m_data.size() + m_compressed_data.size();
  }

  // Return all VPNs with non-ready MSHR entries (for proactive orphan recovery).
  std::vector<new_addr_type> get_pending_vpns() const;

  // Return every participating VPN of every still-pending compressed entry
  // (each entry contributes one VPN per still-set bit of its Valid Mask).
  // Used by tlb_tag_array::cycle() to sweep for orphans that might have
  // slipped past the per-index Erase path.
  std::vector<new_addr_type> get_pending_compressed_walk_vpns() const;

  // Force-remove the compressed entry that owns `walk_vpn`, dropping all of
  // its participating VPN→tag mappings. Safe to call only after the caller
  // has confirmed the entry is orphaned (translation already available in
  // tags / no walk pending in the backend).
  void force_clear_compressed_walk_vpn(new_addr_type walk_vpn);

  // Return all currently active VPNs (for MSHR occupancy sampling).
  std::vector<new_addr_type> get_active_vpns() const;

  // Return first mem_fetch for a VPN without removing it (for orphan re-forward).
  mem_fetch *peek_request(new_addr_type vpn) const;

  // Statistics
  void print_stats(FILE *fp) const;
  void deadlock_debug_dump(FILE *fp, unsigned long long current_cycle = 0,
                           unsigned max_entries = 8) const;

 private:
  const unsigned m_num_entries;
  const unsigned m_max_merged;
  bool m_latpc_compression_enabled;

  struct compressed_tag {
    new_addr_type base_vpn;
    int stride;

    bool operator<(const compressed_tag &rhs) const {
      if (base_vpn != rhs.base_vpn) return base_vpn < rhs.base_vpn;
      return stride < rhs.stride;
    }
  };

  struct mshr_entry {
    // Each merged request is tagged with the index it targeted in the
    // compressed group. For baseline entries the index is always 0.
    // Paper §5.3: completion path uses Index to reset the corresponding bit
    // of Valid Mask; subscribers tied to that index are then replayed.
    std::list<std::pair<mem_fetch *, unsigned> > m_list;
    struct request_debug_info {
      request_debug_info()
          : mf_ptr(NULL),
            uid(0),
            sid(0),
            wid(0),
            pc(0),
            addr(0),
            tlb_req_cycle(0) {}

      mem_fetch *mf_ptr;
      unsigned uid;
      unsigned sid;
      unsigned wid;
      new_addr_type pc;
      new_addr_type addr;
      unsigned long long tlb_req_cycle;
    };
    std::list<request_debug_info> m_debug_list;  // parallel to m_list
    bool m_is_compressed;
    new_addr_type m_base_vpn;
    int m_stride;
    // Bit i = 1 iff index i is still in flight (paper §5.3 Valid Mask).
    // Entry is freed only when m_valid_mask becomes 0 and m_list is empty.
    unsigned m_valid_mask;
  };

  typedef std::map<new_addr_type, mshr_entry> table;
  typedef std::map<compressed_tag, mshr_entry> compressed_table;

  // Baseline VPN-keyed MSHR entries.
  table m_data;

  // LATC-style compressed entries keyed by <base_vpn, stride>.
  compressed_table m_compressed_data;
  // Every participating VPN of a compressed entry is registered here so a
  // PTW completion for ANY of the entry's indices routes back to its tag.
  // Populated on both allocation and merge in add(); entries are removed as
  // each index is erased (per-index Erase semantics from Algorithm 1).
  // multimap: a single demand VPN can legitimately participate in multiple
  // compressed entries (different (base, stride) interpretations across warp
  // instructions). Using a plain map caused later add()s to silently
  // overwrite earlier mappings, orphaning the prior compressed entry and
  // pinning the L1 MSHR until deadlock (observed on lonestar-sssp).
  std::multimap<new_addr_type, compressed_tag>
      m_walk_vpn_to_compressed_tag;

  // Per-index Erase moves mfs from m_list into m_ready_mfs as their index's
  // PTW completion arrives. next_access() drains this queue. Replaces the
  // old m_current_response (which keyed by entry-wide walk_vpn).
  std::list<mem_fetch *> m_ready_mfs;

  // Compute index i s.t. base_vpn + stride*i == vpn, or -1 if not
  // representable (non-multiple, out of [0,31], or stride mismatch).
  static int compute_index(new_addr_type vpn, new_addr_type base_vpn,
                            int stride);

  static mshr_entry::request_debug_info make_request_debug_info(mem_fetch *mf);
  void log_compressed_event(const char *event, new_addr_type vpn,
                            const compressed_tag &tag,
                            const mshr_entry &entry,
                            const mshr_entry::request_debug_info *req,
                            bool force) const;
  void log_compressed_lookup_miss(const char *event,
                                  new_addr_type vpn) const;
};

// TLB bandwidth/port management
class tlb_bandwidth_management {
 public:
  tlb_bandwidth_management(const tlb_config &config);

  // Try to reserve a lookup port
  bool reserve_port();

  // Called each cycle to free up ports
  void replenish();

  // Query port availability
  bool port_available() const;
  unsigned get_free_ports() const;
  unsigned get_occupied_ports() const { return m_occupied_ports; }

 private:
  const tlb_config &m_config;
  unsigned m_occupied_ports;  // Number of currently busy ports

  struct port_reservation {
    unsigned cycles_remaining;
  };
  std::vector<port_reservation> m_ports;
};

// Main TLB class
class tlb_tag_array {
 public:
  tlb_tag_array(const char *name, const tlb_config &config, unsigned core_id,
                shader_core_stats *stats);
  ~tlb_tag_array();
  void close_trace_files();

  // Set L2 TLB for hierarchical lookups
  void set_l2_tlb(tlb_tag_array *l2_tlb) { m_l2_tlb = l2_tlb; }

  // Set page walk configuration
  void set_page_walk_config(const page_walk_config &pw_config);
  void set_page_fault_latencies(unsigned latency_4kb, unsigned latency_2mb);
  void set_latpc_config(const latpc_config &latpc_cfg);
  void set_dead_entry_stats_enabled(bool enabled) {
    m_enable_dead_entry_stats = enabled;
  }
  void set_dead_entry_protection_enabled(bool enabled) {
    m_enable_dead_entry_protection = enabled;
  }
  void set_dead_entry_protect_cycles(unsigned cycles) {
    m_dead_entry_protect_cycles = cycles;
  }
  void set_dead_entry_use_event_count(bool enabled) {
    m_dead_entry_use_event_count = enabled;
  }
  void set_dead_entry_protect_events(unsigned events) {
    m_dead_entry_protect_events = events;
  }
  void set_bloom_bits_count(unsigned n) {
    m_bloom_bits_count = n;
    m_bloom_bits.assign(n / 64, 0);
  }
  void set_bloom_saturate_test(bool enabled) {
    m_bloom_saturate_test = enabled;
  }
  void set_ctf_config(bool enabled, unsigned n) {
    m_ctf_enabled = enabled;
    m_ctf_n = n;
  }
  void reset_protection_marks();

  // Main access interface
  enum tlb_request_status access(new_addr_type vaddr, mem_fetch *mf,
                                  unsigned long long cycle);

  // Check if address would hit (probe without updating)
  enum tlb_request_status probe(new_addr_type vaddr) const;

  // Record probe stats (used for shared L2 TLB accounting)
  void record_probe(bool hit);
  void debug_dump_request_state(FILE *fp, new_addr_type vaddr,
                                mem_fetch *mf) const;

  // Translate virtual address to physical address
  new_addr_type translate(new_addr_type vaddr) const;

  // Fill TLB entry after page walk completes
  void fill(new_addr_type vpn, new_addr_type ppn, unsigned long long cycle);

  // Fill TLB entry from L2 (no page walk needed)
  void fill_from_l2(new_addr_type vpn, new_addr_type ppn,
                    unsigned long long cycle);

  // Process TLB cycles (page walks, pending requests)
  void cycle(unsigned long long current_cycle);

  // Print TLB statistics
  void print(FILE *fp) const;

  // Print detailed TLB statistics including MSHR stats
  void print_stats(FILE *fp) const;

  // Compact state dump used by GPU deadlock diagnostics.
  void deadlock_debug_dump(FILE *fp,
                           unsigned long long current_cycle = 0) const;
  bool has_inflight_translation() const;

  // Get VPN from virtual address (using bit shift for efficiency)
  new_addr_type get_vpn(new_addr_type vaddr) const {
    return vaddr >> m_config.get_page_offset_bits();
  }

  // Get page offset from virtual address (using bit mask for efficiency)
  new_addr_type get_page_offset(new_addr_type vaddr) const {
    return vaddr & m_config.get_page_offset_mask();
  }

  // Get PPN for a given VPN (for L2 TLB filling L1)
  new_addr_type get_ppn(new_addr_type vpn) const;

  // Get page size type
  page_size_t get_page_size_type() const {
    return m_config.get_page_size_type();
  }

  // Check if TLB is full
  bool is_full() const;

  // L2 MSHR occupancy fraction [0,1]; walks down to L2 if called on L1
  float get_l2_tlb_mshr_occupancy_fraction() const {
    if (m_l2_tlb != nullptr)
      return m_l2_tlb->get_l2_tlb_mshr_occupancy_fraction();
    if (!m_mshrs) return 0.0f;
    unsigned cap = m_config.get_mshr_entries();
    return cap > 0 ? (float)m_mshrs->get_num_entries() / (float)cap : 0.0f;
  }

 private:
  // Set-associative helper functions
  unsigned get_set_index(new_addr_type vpn) const {
    if (m_config.is_fully_associative()) {
      return 0;  // Single set for fully associative
    }
    // Simple modulo hash for set indexing
    return vpn % m_config.get_num_sets();
  }

  unsigned get_entry_index(unsigned set_index, unsigned way) const {
    return set_index * m_config.get_num_ways() + way;
  }

  // Find entry for given VPN
  int find_entry(new_addr_type vpn) const;

  // Find LRU entry for eviction; skips protected entries when possible
  unsigned find_lru_entry(new_addr_type vpn, unsigned long long cycle) const;
  void bloom_insert(new_addr_type vpn);
  bool bloom_query(new_addr_type vpn);
  void bloom_reset(unsigned long long cycle);

  // Allocate a new entry; is_dead_entry_completion marks that this install
  // is completing a dead-entry miss walk (eligible for O3 protection).
  // is_ctf_fill marks a CTF contiguous-prefetch install; these entries are
  // preferentially evicted so demand entries are never displaced.
  void allocate_entry(new_addr_type vpn, new_addr_type ppn,
                      unsigned long long cycle, bool is_dead_entry_completion,
                      bool is_ctf_fill = false);

  // Update statistics
  void update_stats(bool hit, bool miss, bool stall, bool count_access = true);
  void tick_sample(unsigned long long cycle);
  void tick_mshr_sample(unsigned long long cycle);
  void record_dead_entry_miss(new_addr_type missed_vpn,
                              unsigned long long cycle);
  unsigned get_dead_entry_histogram_bin(unsigned long long delta) const;
  void emit_l1_access_trace(new_addr_type vaddr, mem_fetch *mf,
                            unsigned long long cycle,
                            enum tlb_request_status classification_status,
                            enum tlb_request_status state_status);
  void emit_mem_request_trace(new_addr_type vaddr, mem_fetch *mf,
                              unsigned long long cycle);
  void emit_latp_trace(const char *phase, unsigned long long cycle,
                       new_addr_type walk_vpn,
                       const latpc_regularity_info &info,
                       const std::vector<new_addr_type> &fill_vpns);

  // Simulate address translation (identity mapping for now)
  new_addr_type simulate_translation(new_addr_type vpn) const {
    // Simple identity mapping: physical page = virtual page
    // Future: can implement more sophisticated translation
    return vpn;
  }
  unsigned get_page_fault_latency_cycles() const;

  // Configuration
  std::string m_name;
  // Cached name-prefix/substring flags (set once after m_name is finalized);
  // avoids per-call std::string::find on the hot retry path.
  bool m_is_l1_tlb;
  bool m_is_l1_tlb_4kb;
  bool m_has_l2_tlb_prefix;
  bool m_has_shared;
  bool m_is_l2_tlb_4kb_shared;
  tlb_config m_config;
  page_walk_config m_page_walk_config;
  latpc_config m_latpc_config;
  LatPC m_latpc_model;
  LatPCRegularityDetector m_latpc_regularity_detector;
  unsigned m_core_id;
  unsigned m_page_fault_latency_4kb;
  unsigned m_page_fault_latency_2mb;

  // TLB entries (fully associative)
  std::vector<tlb_entry> m_entries;

  // Page walk tracker
  page_walk_tracker m_page_walk_tracker;

  // MSHR table for concurrent TLB misses
  tlb_mshr_table *m_mshrs;

  // Bandwidth/port management
  tlb_bandwidth_management *m_bandwidth_mgmt;

  // Lookup latency queue (for pipelined access)
  std::list<mem_fetch *> m_lookup_queue;
  unsigned m_lookup_latency_remaining;

  // L2 TLB (for hierarchical lookups)
  tlb_tag_array *m_l2_tlb;

  // Statistics
  shader_core_stats *m_stats;
  unsigned long long m_access_count;
  unsigned long long m_hit_count;
  unsigned long long m_miss_count;
  // Per-PC histogram of L2 tag-array miss events (incl. MSHR merges), used to
  // attribute translation misses to source instructions (e.g., indirect loads).
  mutable std::map<new_addr_type, unsigned long long> m_miss_pc_hist;
  // Shared-L2 semantic counters: count one forwarded request from L1 once per mem_fetch.
  unsigned long long m_forwarded_access_count;
  unsigned long long m_forwarded_hit_count;
  unsigned long long m_forwarded_miss_count;
  // Per-set counters for shared-L2 forwarded requests (one count per mem_fetch).
  std::vector<unsigned long long> m_forwarded_set_access_count;
  std::vector<unsigned long long> m_forwarded_set_miss_count;
  unsigned long long m_stall_count;
  unsigned long long m_l2_hit_count;  // Hits in L2 after L1 miss
  // MSHR statistics
  unsigned long long m_mshr_hits;
  unsigned long long m_mshr_merge_fail;
  unsigned long long m_mshr_alloc_fail;
  // Port contention statistics
  unsigned long long m_port_stalls;
  unsigned long long m_mshr_fail_stalls;
  unsigned long long m_total_tlb_reservation_cycles; // Accumulated latency for reservation (queueing + conflicts)
  unsigned long long m_last_total_walk_service_cycles;
  unsigned long long m_last_total_queue_latency_cycles;
  unsigned long long m_last_total_tlb_reservation_cycles;
  unsigned long long m_last_total_port_stalls;
  unsigned long long m_last_total_mshr_fail_stalls;
  // Bloom filter for dead-entry eviction detection.
  // Hardware cost: 2048 bits = 256 bytes + 3 hash functions (XOR/multiply).
  // No false negatives: every evicted VPN is always detected on re-access.
  // False positives: some non-evicted VPNs are flagged — harmless (extra protection).
  // Standard Bloom filter for dead-entry eviction detection.
  // 8192 bits (1 KB) + 3 hash functions → ~3% FP rate at 1024 inserts.
  // Periodic reset every k_bloom_reset_interval cycles clears cold accumulation.
  // No deletion: avoids false negatives from concurrent walk completion races.
  unsigned m_bloom_bits_count;              // R13: configurable via -gpgpu_bloom_bits (must be power of 2)
  static const unsigned k_bloom_k              = 3;
  static const unsigned k_bloom_reset_interval = 500000; // legacy cycle-based (unused by S6)
  static const unsigned k_bloom_reset_inserts  = 1024;   // S6: reset after N inserts to bound FP rate
  std::vector<uint64_t> m_bloom_bits;       // heap-allocated, size m_bloom_bits_count/64
  bool m_bloom_saturate_test;               // R_FP: always return true from bloom_query for FP upper-bound
  unsigned long long m_bloom_last_reset;
  unsigned long long m_bloom_inserts;
  unsigned long long m_bloom_queries;
  unsigned long long m_bloom_hits;
  unsigned long long m_bloom_resets;
  unsigned long long m_latpc_compressed_group_allocations;
  unsigned long long m_latpc_compressed_group_merges;
  unsigned long long m_latpc_completed_walks;
  unsigned long long m_latpc_completed_expanded_walks;
  unsigned long long m_latpc_total_fill_vpns;
  unsigned long long m_latpc_demand_fills;
  unsigned long long m_latpc_prefetch_fills;
  unsigned long long m_latpc_compressed_orphan_clears;  // Option 3 recovery
  std::map<new_addr_type, unsigned long long> m_last_evicted_cycle_by_vpn;
  bool m_enable_dead_entry_stats;
  unsigned long long m_dead_entry_miss_count;
  unsigned long long m_dead_entry_delta_sum;
  std::vector<unsigned long long> m_dead_entry_delta_histogram;

  // O3: dead-entry eviction protection
  bool m_enable_dead_entry_protection;
  unsigned long long m_dead_entry_protection_skip_count;
  unsigned m_dead_entry_protect_cycles;     // R12: configurable via -gpgpu_dead_entry_protect_cycles
  // Event-count protection: an alternative to the fixed-cycle deadline above.
  // Protects a re-installed dead entry for K contention events (eviction
  // decisions on its set) rather than N cycles. Self-normalizes to local
  // contention rate, so it cannot resonate with a workload's periodicity the
  // way an independent wall-clock deadline can. See -gpgpu_dead_entry_use_event_count.
  bool m_dead_entry_use_event_count;
  unsigned m_dead_entry_protect_events;

  // Temporal miss arrival sampling (L2 only)
  static const unsigned k_max_samples = 65536;  // cap all time-series vectors to bound memory
  unsigned long long m_last_sample_cycle;
  unsigned long long m_miss_count_since_last_sample;
  unsigned long long m_dead_entry_count_since_last_sample;
  std::vector<unsigned long long> m_miss_arrival_samples;
  std::vector<unsigned long long> m_dead_entry_arrival_samples;

  // Exact eviction history for DE ratio stats (L2 only).
  // Independent of the O3 Bloom filter — never reset, so every eviction is
  // remembered until the VPN is re-installed.  Bounded in size by the TLB
  // working set (≤ TLB entries × working-set churn).
  // Maps evicted VPN -> eviction cycle, so dead-entry re-walks can report
  // the eviction-to-rewalk delta (reuse distance) in the delta histogram.
  std::unordered_map<new_addr_type, unsigned long long> m_evicted_vpn_set_stats;

  // MSHR occupancy sampling (L2 only)
  std::unordered_set<new_addr_type> m_dead_entry_vpn_set;
  unsigned long long m_last_mshr_sample_cycle;
  std::vector<unsigned> m_mshr_dead_samples;
  std::vector<unsigned> m_mshr_live_samples;

  // S7: CTF (Contiguous TLB Fill) — install spatially-adjacent entries on PTW completion
  bool m_ctf_enabled;
  unsigned m_ctf_n;              // number of adjacent entries to prefill (default 2)
  unsigned long long m_ctf_fills;           // stat: CTF neighbor entries installed
  unsigned long long m_ctf_hits;            // stat: CTF entries served a demand hit before eviction
  unsigned long long m_ctf_demand_evictions;// stat: demand fill evicted a CTF entry
  unsigned long long m_ctf_ctf_evictions;   // stat: CTF fill evicted another CTF entry

  // Current cycle
  unsigned long long m_current_cycle;
  FILE *m_l1_trace_fp;
  gzFile m_l1_trace_gzfp;
  bool m_l1_trace_use_gzip;
  FILE *m_mem_req_trace_fp;
  gzFile m_mem_req_trace_gzfp;
  bool m_mem_req_trace_use_gzip;
  FILE *m_latp_trace_fp;
};

#endif  // GPU_TLB_H
