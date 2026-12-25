#ifndef FLASHGPU_HBM_TILE_COMMAND_H
#define FLASHGPU_HBM_TILE_COMMAND_H

#include <cstdint>

struct hbm_tile_command {
  enum kind { arm, acquire, release, arm_immutable, arm_read, read_when_valid,
              arm_read_immutable };
  kind op;
  uint64_t base, bytes, epoch;
  uint32_t consumers;
  uint32_t delayed_offset, delay_cycles;
};

#endif
