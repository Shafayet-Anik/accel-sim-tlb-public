#include "LatPCRegularity.h"

#if GPGPUSIM_ENABLE_LATPC

#include <vector>

namespace {

int diff9(new_addr_type curr_vpn, new_addr_type prev_vpn) {
  unsigned raw =
      (unsigned)((curr_vpn & 0x1ffull) - (prev_vpn & 0x1ffull)) & 0x1ffu;
  return (raw & 0x100u) ? ((int)raw - 512) : (int)raw;
}

unsigned make_valid_mask(unsigned group_len) {
  if (group_len == 0) return 0;
  if (group_len >= 32) return 0xffffffffu;
  return (1u << group_len) - 1u;
}

}  // namespace

latpc_regularity_info LatPCRegularityDetector::classify(
    const warp_inst_t &inst, const active_mask_t &access_mask,
    new_addr_type request_vpn, unsigned page_offset_bits) const {
  latpc_regularity_info fallback;
  fallback.valid = true;
  fallback.base_vpn = request_vpn;

  // Fixed-size arrays — MAX_WARP_SIZE is 32, no heap allocation needed.
  new_addr_type unique_vpns[MAX_WARP_SIZE];
  unsigned num_unique = 0;
  new_addr_type seen[MAX_WARP_SIZE];
  unsigned num_seen = 0;

  // LatPC's Regularity Detector operates on the warp instruction's unique
  // VPN sequence in thread-index order. Using the coalesced mem_fetch lane
  // mask here loses that warp-level view and prevents LATC/LATP from
  // triggering on split transactions. Keep the full active warp footprint.
  (void)access_mask;

  for (unsigned thread = 0; thread < MAX_WARP_SIZE; ++thread) {
    if (!inst.active(thread)) continue;

    new_addr_type addr = inst.get_addr(thread);
    if (addr == 0) continue;

    new_addr_type vpn = addr >> page_offset_bits;
    bool already_seen = false;
    for (unsigned k = 0; k < num_seen; ++k) {
      if (seen[k] == vpn) { already_seen = true; break; }
    }
    if (!already_seen) {
      seen[num_seen++] = vpn;
      unique_vpns[num_unique++] = vpn;
    }
  }

  if (num_unique == 0) {
    return fallback;
  }

  unsigned request_pos = num_unique;
  for (unsigned i = 0; i < num_unique; ++i) {
    if (unique_vpns[i] == request_vpn) {
      request_pos = i;
      break;
    }
  }

  if (request_pos == num_unique) {
    unique_vpns[num_unique++] = request_vpn;
    request_pos = num_unique - 1;
  }

  latpc_regularity_info infos[MAX_WARP_SIZE + 1];

  unsigned i = 0;
  while (i < num_unique) {
    const new_addr_type base_vpn = unique_vpns[i];

    if (i + 1 >= num_unique) {
      infos[i].valid = true;
      infos[i].base_vpn = base_vpn;
      ++i;
      continue;
    }

    const int stride = diff9(unique_vpns[i + 1], unique_vpns[i]);
    const bool initial_high_match =
        (unique_vpns[i + 1] >> 9) == (base_vpn >> 9);

    if (!initial_high_match || stride == 0) {
      infos[i].valid = true;
      infos[i].base_vpn = base_vpn;
      ++i;
      continue;
    }

    unsigned end = i + 1;
    while (end + 1 < num_unique) {
      const int next_stride = diff9(unique_vpns[end + 1], unique_vpns[end]);
      const bool high_match = (unique_vpns[end + 1] >> 9) == (base_vpn >> 9);
      if (!high_match || next_stride != stride) break;
      ++end;
    }

    const unsigned group_len = end - i + 1;
    const unsigned valid_mask = make_valid_mask(group_len);

    for (unsigned j = i; j <= end; ++j) {
      infos[j].valid = true;
      infos[j].base_vpn = base_vpn;
      infos[j].stride = stride;
      infos[j].index = j - i;
      infos[j].valid_mask = valid_mask;
      infos[j].compressible = (group_len > 1) && (infos[j].index < 32);
    }

    i = end + 1;
  }

  if (request_pos < num_unique && infos[request_pos].valid) {
    return infos[request_pos];
  }

  return fallback;
}

#endif
