// Copyright (c) 2009-2011, Tor M. Aamodt, Inderpreet Singh
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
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

#include <stdio.h>
#include <stdlib.h>
#include <deque>
#include <set>
#include <vector>
#include <map>
#include "assert.h"

#ifndef SCOREBOARD_H_
#define SCOREBOARD_H_

#include "../abstract_hardware_model.h"

class Scoreboard {
 public:
  Scoreboard(unsigned sid, unsigned n_warps, class gpgpu_t *gpu);

  void reserveRegisters(const warp_inst_t *inst);
  void releaseRegisters(const warp_inst_t *inst);
  void releaseRegister(unsigned wid, unsigned regnum);

  bool checkCollision(unsigned wid, const inst_t *inst) const;
  unsigned numCollisions(unsigned wid, const inst_t *inst) const;
  void dumpCollisionRegs(FILE *fout, unsigned wid, const inst_t *inst,
                         unsigned max_regs) const;
  bool pendingWrites(unsigned wid) const;
  unsigned numPendingWrites(unsigned wid) const;
  void dumpWarpPendingOwners(FILE *fout, unsigned wid, unsigned max_regs) const;
  void dumpWarpPendingWrites(FILE *fout, unsigned wid, unsigned max_regs) const;
  void dumpWarpDebugHistory(FILE *fout, unsigned wid, unsigned max_events) const;
  void printContents() const;
  const bool islongop(unsigned warp_id, unsigned regnum);

 private:
  struct pending_reg_debug_event_t {
    unsigned long long cycle;
    unsigned regnum;
    address_type pc;
    unsigned op;
    unsigned space_type;
    const char *action;
  };

  void reserveRegister(unsigned wid, unsigned regnum);
  void recordDebugEvent(unsigned wid, unsigned regnum, const char *action);
  int get_sid() const { return m_sid; }

  unsigned m_sid;

  // keeps track of pending writes to registers
  // indexed by warp id, reg_id => pending write count
  std::vector<std::set<unsigned> > reg_table;
  struct pending_reg_owner_t {
    address_type pc;
    unsigned op;
    unsigned space_type;
  };
  std::vector<std::map<unsigned, pending_reg_owner_t> > reg_owner_table;
  std::vector<std::deque<pending_reg_debug_event_t> > reg_debug_history;
  // Register that depend on a long operation (global, local or tex memory)
  std::vector<std::set<unsigned> > longopregs;

  class gpgpu_t *m_gpu;
};

#endif /* SCOREBOARD_H_ */
