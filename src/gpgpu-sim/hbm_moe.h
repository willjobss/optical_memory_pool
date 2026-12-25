#ifndef FLASHGPU_HBM_MOE_H
#define FLASHGPU_HBM_MOE_H

#include <deque>
#include <vector>

#include "hbm_moe_command.h"

class hbm_pool;

class hbm_moe {
 public:
  hbm_moe(hbm_pool &pool, const hbm_moe_config &config);
  bool execute(const hbm_moe_command &command, unsigned gpu, uint64_t cycle);
  void cycle(uint64_t now);
  bool pending() const { return !m_routes.empty(); }
  void print_stats() const;

 private:
  void route(unsigned tile, uint64_t cycle);
  bool assign(unsigned gpu, uint64_t cycle);
  uint64_t tile_base(unsigned tile) const;
  struct routing_job { unsigned tile; uint64_t done; };

  hbm_pool &m_pool;
  const hbm_moe_config m_config;
  std::vector<float> m_gate;
  std::vector<bool> m_submitted;
  std::vector<std::deque<hbm_moe_job>> m_expert_queues;
  std::vector<unsigned> m_gpu_load;
  std::vector<hbm_moe_job> m_running;
  std::vector<std::vector<bool>> m_acquired;
  std::deque<routing_job> m_routes;
  unsigned m_completed_routes = 0;
  unsigned m_dispatched = 0, m_completed = 0, m_migrated = 0;
  unsigned m_active_assignments = 0;
};

#endif
