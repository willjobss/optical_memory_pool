#ifndef FLASHGPU_HBM_POOL_H
#define FLASHGPU_HBM_POOL_H

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include "addrdec.h"
#include "hbm_moe_command.h"
#include "hbm_tile.h"
#include "sym_clock.h"

class dram_t;
class hbm_moe;
class gpgpu_sim;
class gpgpu_sim_config;
class mem_fetch;
class memory_config;
class memory_stats_manager_t;
class memory_sub_partition;
struct gpu_global_memory;

class shared_tlb {
 public:
  explicit shared_tlb(unsigned stacks) : m_stacks(stacks) {}
  new_addr_type translate(new_addr_type addr);
  new_addr_type untranslate(new_addr_type addr) const;
  static constexpr unsigned page_bits = 12;

  struct counters {
    uint64_t lookups;
    uint64_t misses;
  };
  counters stats() const;

 private:
  static constexpr unsigned entries = 4096;
  static constexpr unsigned stack_bits = 8;
  unsigned map_stack(new_addr_type group, unsigned index, bool inverse) const;
  const unsigned m_stacks;
  // Zero denotes an empty slot. Otherwise the entry is (VPN << stack_bits | HBM) + 1.
  std::array<std::atomic<uint64_t>, entries> m_entries{};
  std::atomic<uint64_t> m_lookups{0};
  std::atomic<uint64_t> m_misses{0};
};

class hbm_pool {
 public:
  static constexpr unsigned max_gpus = 32;
  static constexpr unsigned default_stacks = 16;
  static constexpr unsigned single_gpu_stacks = 17;
  static constexpr unsigned expanded_stacks = 40;
  static constexpr unsigned large_stacks = 130;
  static constexpr unsigned channels_per_stack = 16;

  explicit hbm_pool(const gpgpu_sim_config &config);
  ~hbm_pool();
  void attach(unsigned device, const gpgpu_sim &gpu);
  void cycle(unsigned domains);
  void print_stats() const;
  void print_dram_stats(FILE *out) const;
  bool busy(unsigned device) const { return m_device[device].pending != 0; }
  bool control_pending() const;
  void configure_moe(const hbm_moe_config &config);
  bool moe_configured() const { return bool(m_moe); }
  bool moe_command(const hbm_moe_command &command, unsigned gpu);

  hbm_tile_protocol tiles;
  unsigned gpu_count() const { return m_gpu_count; }
  void assign_home(uint64_t addr, uint64_t bytes, unsigned gpu);
  sym_clock clock;
  shared_tlb tlb;
  std::shared_ptr<gpu_global_memory> global_memory;

 private:
  struct request {
    mem_fetch *mf;
    memory_sub_partition *slice;
    unsigned device;
    unsigned home;
    bool publish_store;
    uint64_t enqueued;
  };
  struct delayed_request {
    mem_fetch *mf;
    uint64_t ready_cycle;
  };
  struct link_response {
    request packet;
    uint64_t arrival;
  };
  struct channel {
    std::unique_ptr<dram_t> dram;
    std::deque<delayed_request> input;
    uint64_t requests = 0;
  };
  struct link_queues {
    std::deque<request> input;
    std::deque<request> output;
    std::deque<link_response> in_flight;
  };
  struct device_stats {
    uint64_t pending = 0;
    uint64_t issued = 0;
    uint64_t completed = 0;
    uint64_t writes = 0;
    uint64_t read_bytes = 0;
  };

  void collect_requests(std::array<uint64_t, max_gpus> *slots = nullptr);
  void send_requests(std::array<uint64_t, max_gpus> slots);
  void cycle_channels();
  void deliver_responses(std::array<uint64_t, max_gpus> slots,
                         std::array<uint64_t, max_gpus> peer_slots);
  bool response_can_arrive(const request &packet) const;
  void complete_response(const request &packet);
  unsigned home_of(uint64_t addr, unsigned fallback) const;
  unsigned link_of(const request &req) const {
    return m_per_gpu_bytes_per_second ? req.device : m_private ? req.home : 0;
  }
  link_queues &queues_for(unsigned device) {
    return m_queues[m_per_gpu_bytes_per_second ? device : 0];
  }
  addrdec_t decode(new_addr_type addr) const;
  uint64_t link_slots(uint64_t &fraction, uint64_t rate) const;

  struct allocation { uint64_t end; unsigned gpu; };
  std::map<uint64_t, allocation> m_allocations;
  mutable std::mutex m_allocation_mutex;

  std::unique_ptr<memory_config> m_config;
  std::unique_ptr<memory_stats_manager_t> m_stats;
  std::unique_ptr<hbm_moe> m_moe;
  const unsigned m_stack_count;
  const unsigned m_channel_hash_shift;
  std::vector<channel> m_channels;
  std::array<device_stats, max_gpus> m_device{};
  const unsigned m_gpu_count;
  const bool m_private;
  const bool m_priority;
  std::vector<memory_sub_partition *> m_slices;
  unsigned m_slices_per_gpu = 0;
  unsigned m_next_slice = 0;
  unsigned m_next_channel = 0;
  unsigned m_next_link = 0;
  const uint64_t m_per_gpu_bytes_per_second;
  std::vector<link_queues> m_queues;
  const unsigned m_queue_depth;
  const unsigned m_packet_bytes;
  const unsigned m_channel_queue_depth;
  const uint64_t m_bytes_per_second;
  const uint64_t m_response_bytes_per_second;
  const uint64_t m_link_latency;
  const uint64_t m_bytes_denominator;
  const uint64_t m_peer_bytes_per_second;
  std::array<uint64_t, max_gpus> m_request_fraction{}, m_response_fraction{};
  std::array<uint64_t, max_gpus> m_peer_fraction{};
  uint64_t m_peer_packets = 0;
  uint64_t m_priority_grants = 0;
  std::array<uint64_t, 4097> m_read_latency{};
  uint64_t m_read_latency_samples = 0;
  unsigned m_request_grants = 0;
  uint64_t m_request_bw_stalls = 0;
  uint64_t m_response_bw_stalls = 0;
  uint64_t m_input_full_cycles = 0;
  uint64_t m_output_full_cycles = 0;
};

#endif
