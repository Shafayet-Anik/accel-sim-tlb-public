#ifndef LATPC_REGULARITY_MODEL_H
#define LATPC_REGULARITY_MODEL_H

#include "../../abstract_hardware_model.h"

#ifndef GPGPUSIM_ENABLE_LATPC
#define GPGPUSIM_ENABLE_LATPC 0
#endif

struct latpc_regularity_info {
  latpc_regularity_info()
      : valid(false),
        compressible(false),
        base_vpn(0),
        stride(0),
        index(0),
        valid_mask(0x1u) {}

  bool valid;
  bool compressible;
  new_addr_type base_vpn;
  int stride;
  unsigned index;
  unsigned valid_mask;
};

class LatPCRegularityDetector {
 public:
  LatPCRegularityDetector() {}

  // Returns Regularity Detector output for one VPN request.
  // Grouping is done on unique VPNs in thread-index order across the active
  // warp footprint for the instruction.
#if GPGPUSIM_ENABLE_LATPC
  latpc_regularity_info classify(const warp_inst_t &inst,
                                 const active_mask_t &access_mask,
                                 new_addr_type request_vpn,
                                 unsigned page_offset_bits) const;
#else
  latpc_regularity_info classify(const warp_inst_t &, const active_mask_t &,
                                 new_addr_type request_vpn,
                                 unsigned) const {
    latpc_regularity_info fallback;
    fallback.valid = true;
    fallback.base_vpn = request_vpn;
    return fallback;
  }
#endif
};

#endif  // LATPC_REGULARITY_MODEL_H
