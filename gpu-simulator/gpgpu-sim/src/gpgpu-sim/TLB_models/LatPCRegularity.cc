#include "LatPCRegularity.h"

#if GPGPUSIM_ENABLE_LATPC

#include <set>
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

  std::vector<new_addr_type> unique_vpns;
  unique_vpns.reserve(MAX_WARP_SIZE);
  std::set<new_addr_type> seen;

  for (unsigned thread = 0; thread < MAX_WARP_SIZE; ++thread) {
    if (!inst.active(thread)) continue;

    // LatPC's Regularity Detector operates on the warp instruction's unique
    // VPN sequence in thread-index order. Using the coalesced mem_fetch lane
    // mask here loses that warp-level view and prevents LATC/LATP from
    // triggering on split transactions. Keep the full active warp footprint.
    (void)access_mask;

    new_addr_type addr = inst.get_addr(thread);
    if (addr == 0) continue;

    new_addr_type vpn = addr >> page_offset_bits;
    if (seen.insert(vpn).second) {
      unique_vpns.push_back(vpn);
    }
  }

  if (unique_vpns.empty()) {
    return fallback;
  }

  size_t request_pos = unique_vpns.size();
  for (size_t i = 0; i < unique_vpns.size(); ++i) {
    if (unique_vpns[i] == request_vpn) {
      request_pos = i;
      break;
    }
  }

  if (request_pos == unique_vpns.size()) {
    unique_vpns.push_back(request_vpn);
    request_pos = unique_vpns.size() - 1;
  }

  std::vector<latpc_regularity_info> infos(unique_vpns.size());

  size_t i = 0;
  while (i < unique_vpns.size()) {
    const new_addr_type base_vpn = unique_vpns[i];

    if (i + 1 >= unique_vpns.size()) {
      latpc_regularity_info info;
      info.valid = true;
      info.base_vpn = base_vpn;
      infos[i] = info;
      ++i;
      continue;
    }

    const int stride = diff9(unique_vpns[i + 1], unique_vpns[i]);
    const bool initial_high_match =
        (unique_vpns[i + 1] >> 9) == (base_vpn >> 9);

    if (!initial_high_match || stride == 0) {
      latpc_regularity_info info;
      info.valid = true;
      info.base_vpn = base_vpn;
      infos[i] = info;
      ++i;
      continue;
    }

    size_t end = i + 1;
    while (end + 1 < unique_vpns.size()) {
      const int next_stride = diff9(unique_vpns[end + 1], unique_vpns[end]);
      const bool high_match = (unique_vpns[end + 1] >> 9) == (base_vpn >> 9);
      if (!high_match || next_stride != stride) break;
      ++end;
    }

    const unsigned group_len = (unsigned)(end - i + 1);
    const unsigned valid_mask = make_valid_mask(group_len);

    for (size_t j = i; j <= end; ++j) {
      latpc_regularity_info info;
      info.valid = true;
      info.base_vpn = base_vpn;
      info.stride = stride;
      info.index = (unsigned)(j - i);
      info.valid_mask = valid_mask;
      info.compressible = (group_len > 1) && (info.index < 32);
      infos[j] = info;
    }

    i = end + 1;
  }

  if (request_pos < infos.size() && infos[request_pos].valid) {
    return infos[request_pos];
  }

  return fallback;
}

#endif
