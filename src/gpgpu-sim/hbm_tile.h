#ifndef FLASHGPU_HBM_TILE_H
#define FLASHGPU_HBM_TILE_H

#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <vector>

#include "../cuda-sim/memory.h"

#include "hbm_tile_command.h"

class hbm_tile_protocol {
 public:
  explicit hbm_tile_protocol(bool multicast, unsigned read_depth = 64,
                             uint64_t link_latency = 0)
      : m_multicast(multicast), m_read_depth(read_depth), m_link_latency(link_latency) {}
  void set_memory(memory_space *memory) { m_memory = memory; }
  bool execute(const hbm_tile_command &command, unsigned gpu, uint64_t cycle);
  bool stage(uint64_t addr, size_t size, const void *data, unsigned gpu);
  void check_read(uint64_t addr, size_t size, int gpu = -1);
  bool bypass_cache(uint64_t addr) const;
  bool tracked(uint64_t addr) const;
  bool valid(uint64_t base, uint64_t epoch) const;
  uint64_t write_delay(uint64_t addr) const;
  void complete_write(uint64_t addr, const mem_access_byte_mask_t &mask,
                      unsigned gpu, unsigned channel, uint64_t cycle);
  bool send_notice(uint64_t cycle);
  bool send_read_request(uint64_t cycle);
  bool send_read_reply(uint64_t cycle);
  void deliver_notices(uint64_t cycle);
  bool pending() const {
    return !m_notices.empty() || !m_reads.empty() || !m_notice_arrivals.empty();
  }
  void print_stats() const;

 private:
  struct tile {
    uint64_t epoch = 0;
    uint64_t arm_cycle = 0;
    unsigned producer = 0;
    bool immutable = false, pull = false;
    uint32_t consumers = 0, acquired = 0, released = 0, notified = 0;
    uint32_t delayed_offset = 0, delay_cycles = 0;
    size_t remaining = 0;
    std::vector<unsigned char> payload;
    // Per-byte state: unwritten, written by PTX, retired by a DRAM channel.
    std::vector<unsigned char> state;
  };
  struct notification {
    uint64_t base, epoch, ready;
    uint32_t consumers;
    bool completes_read = false;
  };
  struct read_request {
    uint64_t base, epoch, submitted, arrival = 0;
    unsigned gpu;
    bool reply_sent = false;
  };
  bool read(const hbm_tile_command &cmd, unsigned gpu, uint64_t cycle);
  void dispatch_notice(notification notice, uint64_t cycle);
  void apply_notice(const notification &notice);
  std::map<uint64_t, tile>::iterator find(uint64_t addr);
  std::map<uint64_t, tile>::const_iterator find(uint64_t addr) const;
  static void require(bool condition, const char *message, uint64_t addr,
                      uint64_t epoch = 0);
  std::map<uint64_t, tile> m_tiles;
  std::deque<notification> m_notices;
  std::deque<notification> m_notice_arrivals;
  std::deque<read_request> m_reads;
  const bool m_multicast;
  const unsigned m_read_depth;
  const uint64_t m_link_latency;
  mutable std::mutex m_mutex;
  memory_space *m_memory = nullptr;
  std::atomic<bool> m_enabled{false};
  uint64_t m_publications = 0, m_notifications = 0, m_notice_packets = 0, m_bytes = 0;
  uint64_t m_read_requests = 0, m_read_replies = 0, m_read_wait = 0;
  unsigned m_read_peak = 0;
};

#endif
