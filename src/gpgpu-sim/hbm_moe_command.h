#ifndef FLASHGPU_HBM_MOE_COMMAND_H
#define FLASHGPU_HBM_MOE_COMMAND_H

#include <cstdint>

struct hbm_moe_config {
  uint64_t inputs, gate;
  unsigned tiles, rows, width, experts, macs_per_cycle;
  unsigned dynamic;
};

struct hbm_moe_command {
  enum kind { route, take, finish, retire };
  kind op;
  uint64_t operand;
};

struct hbm_moe_job {
  static constexpr unsigned max_rows = 32;
  unsigned expert, count;
  unsigned token[max_rows], branch[max_rows];
  float score[max_rows];
};

#endif
