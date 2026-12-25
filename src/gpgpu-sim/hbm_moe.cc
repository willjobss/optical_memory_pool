#include "hbm_moe.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>

#include "../abstract_hardware_model.h"
#include "hbm_pool.h"

hbm_moe::hbm_moe(hbm_pool &pool, const hbm_moe_config &config)
    : m_pool(pool), m_config(config), m_gate(size_t(config.experts) * config.width),
      m_submitted(config.tiles), m_expert_queues(config.experts),
      m_gpu_load(pool.gpu_count()), m_running(pool.gpu_count()),
      m_acquired(pool.gpu_count(), std::vector<bool>(config.tiles)) {
  m_pool.global_memory->data->read(config.gate, m_gate.size() * sizeof(float), m_gate.data());
}

uint64_t hbm_moe::tile_base(unsigned tile) const {
  return m_config.inputs + uint64_t(tile) * m_config.rows * m_config.width * sizeof(float);
}

bool hbm_moe::execute(const hbm_moe_command &cmd, unsigned gpu, uint64_t now) {
  auto *memory = m_pool.global_memory->data;
  if (cmd.op == hbm_moe_command::route) {
    assert(cmd.operand < m_config.tiles);
    const unsigned tile = cmd.operand;
    assert(!m_submitted[tile]);
    if (!m_pool.tiles.valid(tile_base(tile), 1)) return false;
    m_submitted[tile] = true;
    const uint64_t macs = uint64_t(m_config.rows) * m_config.width * m_config.experts;
    const uint64_t gate_cycles = (macs + m_config.macs_per_cycle - 1) / m_config.macs_per_cycle;
    const uint64_t start = m_routes.empty() ? now : std::max(now, m_routes.back().done);
    m_routes.push_back({tile, start + gate_cycles});
    return true;
  }
  auto &running = m_running[gpu];
  if (cmd.op == hbm_moe_command::retire) {
    assert(!running.count);
    for (unsigned tile = 0; tile < m_config.tiles; ++tile) {
      if (!m_acquired[gpu][tile]) continue;
      const hbm_tile_command release{hbm_tile_command::release, tile_base(tile), 0, 1, 0, 0, 0};
      const bool released = m_pool.tiles.execute(release, gpu, now);
      assert(released);
      m_acquired[gpu][tile] = false;
    }
    return true;
  }
  if (cmd.op == hbm_moe_command::finish) {
    if (running.count) {
      ++m_completed;
      m_active_assignments -= running.count;
      m_gpu_load[gpu] -= running.count;
      running = {};
    }
    return true;
  }
  if (!running.count && !assign(gpu, now)) {
    if (m_completed_routes < m_config.tiles ||
        std::any_of(m_expert_queues.begin(), m_expert_queues.end(),
                    [](const auto &queue) { return !queue.empty(); }))
      return false;
  }
  if (running.count) {
    const unsigned tile = running.token[0] / m_config.rows;
    if (!m_acquired[gpu][tile]) {
      const hbm_tile_command request{
          hbm_tile_command::read_when_valid, tile_base(tile), 0, 1, 0, 0, 0};
      if (!m_pool.tiles.execute(request, gpu, now)) return false;
      m_acquired[gpu][tile] = true;
    }
  }
  memory->write(cmd.operand, sizeof(running), &running, nullptr, nullptr);
  return true;
}

bool hbm_moe::assign(unsigned gpu, uint64_t now) {
  auto &running = m_running[gpu];
  for (unsigned expert = 0; expert < m_config.experts; ++expert) {
    auto &queue = m_expert_queues[expert];
    if (queue.empty()) continue;
    const auto &job = queue.front();
    const unsigned home = expert % m_pool.gpu_count();
    unsigned target = home;
    if (m_config.dynamic)
      for (unsigned candidate = 0; candidate < m_pool.gpu_count(); ++candidate)
        if (m_gpu_load[candidate] < m_gpu_load[target]) target = candidate;
    if (gpu != target) continue;
    running = job;
    queue.pop_front();
    m_gpu_load[gpu] += running.count;
    m_active_assignments += running.count;
    ++m_dispatched;
    if (gpu != home) m_migrated += running.count;
    printf("POOL_MOE_TAKE cycle=%llu gpu=%u expert=%u tokens=%u home=%u\n",
           (unsigned long long)now, gpu, expert, running.count, home);
    return true;
  }
  return false;
}

void hbm_moe::cycle(uint64_t now) {
  if (m_routes.empty() || m_routes.front().done > now) return;
  route(m_routes.front().tile, now);
  m_routes.pop_front();
  ++m_completed_routes;
}

void hbm_moe::route(unsigned tile, uint64_t cycle) {
  std::vector<float> tokens(size_t(m_config.rows) * m_config.width);
  const unsigned first = tile * m_config.rows;
  m_pool.global_memory->data->read(tile_base(tile), tokens.size() * sizeof(float), tokens.data());
  std::vector<hbm_moe_job> jobs(m_config.experts);
  for (unsigned row = 0; row < m_config.rows; ++row) {
    unsigned best[2] = {};
    float scores[2] = {-std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity()};
    for (unsigned expert = 0; expert < m_config.experts; ++expert) {
      float score = 0;
      for (unsigned i = 0; i < m_config.width; ++i)
        score += tokens[row * m_config.width + i] * m_gate[expert * m_config.width + i];
      if (score > scores[0]) {
        scores[1] = scores[0];
        best[1] = best[0];
        scores[0] = score;
        best[0] = expert;
      } else if (score > scores[1]) {
        scores[1] = score;
        best[1] = expert;
      }
    }
    const float ratio = std::exp(scores[1] - scores[0]);
    const float weight[2] = {1.0f / (1 + ratio), ratio / (1 + ratio)};
    for (unsigned branch = 0; branch < 2; ++branch) {
      auto &job = jobs[best[branch]];
      job.expert = best[branch];
      const unsigned index = job.count++;
      job.token[index] = first + row;
      job.branch[index] = branch;
      job.score[index] = weight[branch];
    }
  }
  for (const auto &job : jobs) {
    if (!job.count) continue;
    m_expert_queues[job.expert].push_back(job);
    printf("POOL_MOE_QUEUE cycle=%llu expert=%u tokens=%u\n",
           (unsigned long long)cycle, job.expert, job.count);
  }
}

void hbm_moe::print_stats() const {
  printf("POOL_MOE_STATS tiles=%u jobs=%u completed=%u migrated_tokens=%u active=%u dynamic=%u\n",
         m_completed_routes, m_dispatched, m_completed, m_migrated, m_active_assignments,
         m_config.dynamic);
}
