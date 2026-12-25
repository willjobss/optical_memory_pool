#include "hbm_tile.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

void hbm_tile_protocol::require(bool condition, const char *message,
                                uint64_t addr, uint64_t epoch) {
  if (condition) return;
  fprintf(stderr, "HBM tile protocol: %s (base=%llx epoch=%llu)\n", message,
          (unsigned long long)addr, (unsigned long long)epoch);
  abort();
}

std::map<uint64_t, hbm_tile_protocol::tile>::const_iterator
hbm_tile_protocol::find(uint64_t addr) const {
  auto it = m_tiles.upper_bound(addr);
  if (it == m_tiles.begin()) return m_tiles.end();
  --it;
  return addr - it->first < it->second.payload.size() ? it : m_tiles.end();
}

std::map<uint64_t, hbm_tile_protocol::tile>::iterator
hbm_tile_protocol::find(uint64_t addr) {
  auto it = m_tiles.upper_bound(addr);
  if (it == m_tiles.begin()) return m_tiles.end();
  --it;
  return addr - it->first < it->second.payload.size() ? it : m_tiles.end();
}

bool hbm_tile_protocol::execute(const hbm_tile_command &cmd, unsigned gpu,
                                uint64_t cycle) {
  std::lock_guard<std::mutex> lock(m_mutex);
  if (cmd.op == hbm_tile_command::read_when_valid) return read(cmd, gpu, cycle);
  const uint32_t bit = 1U << gpu;
  auto found = m_tiles.find(cmd.base);
  if (cmd.op == hbm_tile_command::arm || cmd.op == hbm_tile_command::arm_immutable ||
      cmd.op == hbm_tile_command::arm_read || cmd.op == hbm_tile_command::arm_read_immutable) {
    if (found != m_tiles.end()) {
      const auto &old = found->second;
      require(!old.immutable && cmd.epoch == old.epoch + 1 && gpu == old.producer &&
                  cmd.bytes == old.payload.size(), "invalid reuse", cmd.base, cmd.epoch);
      if (old.remaining || old.released != old.consumers) return false;
    } else {
      const auto next = m_tiles.lower_bound(cmd.base);
      require(find(cmd.base) == m_tiles.end() &&
                  (next == m_tiles.end() || cmd.base + cmd.bytes <= next->first),
              "overlapping ranges", cmd.base, cmd.epoch);
    }
    auto &entry = m_tiles[cmd.base];
    entry = tile{};
    entry.epoch = cmd.epoch;
    entry.arm_cycle = cycle;
    entry.producer = gpu;
    entry.immutable = cmd.op == hbm_tile_command::arm_immutable ||
                      cmd.op == hbm_tile_command::arm_read_immutable;
    entry.pull = cmd.op == hbm_tile_command::arm_read ||
                 cmd.op == hbm_tile_command::arm_read_immutable;
    entry.consumers = cmd.consumers;
    entry.delayed_offset = cmd.delayed_offset;
    entry.delay_cycles = cmd.delay_cycles;
    entry.remaining = cmd.bytes;
    entry.payload.resize(cmd.bytes);
    entry.state.resize(cmd.bytes);
    m_enabled.store(true, std::memory_order_release);
    return true;
  }

  if (found == m_tiles.end() || found->second.epoch < cmd.epoch) return false;
  auto &entry = found->second;
  require(entry.epoch == cmd.epoch && (entry.consumers & bit),
          "stale version or unregistered consumer", cmd.base, cmd.epoch);
  if (cmd.op == hbm_tile_command::acquire) {
    require(!entry.pull, "acquire on request-driven tile", cmd.base, cmd.epoch);
    if (!(entry.notified & bit)) return false;
    require(!(entry.acquired & bit), "duplicate acquire", cmd.base, cmd.epoch);
    entry.acquired |= bit;
    printf("TILE_ACQUIRE cycle=%llu base=%llx epoch=%llu gpu=%u\n",
           (unsigned long long)cycle, (unsigned long long)cmd.base,
           (unsigned long long)cmd.epoch, gpu);
  } else {
    require((entry.acquired & bit) && !(entry.released & bit),
            "release without active acquire", cmd.base, cmd.epoch);
    entry.released |= bit;
  }
  return true;
}

bool hbm_tile_protocol::read(const hbm_tile_command &cmd, unsigned gpu,
                             uint64_t cycle) {
  const uint32_t bit = 1U << gpu;
  auto found = m_tiles.find(cmd.base);
  if (found != m_tiles.end() && found->second.epoch >= cmd.epoch) {
    auto &entry = found->second;
    require(entry.epoch == cmd.epoch && entry.pull && (entry.consumers & bit),
            "invalid read request", cmd.base, cmd.epoch);
    if (entry.notified & bit) {
      require(!(entry.acquired & bit), "duplicate read token", cmd.base, cmd.epoch);
      entry.acquired |= bit;
      printf("TILE_READ_GRANTED cycle=%llu base=%llx epoch=%llu gpu=%u\n",
             (unsigned long long)cycle, (unsigned long long)cmd.base,
             (unsigned long long)cmd.epoch, gpu);
      return true;
    }
  }
  if (m_reads.size() == m_read_depth) return false;
  for (const auto &request : m_reads)
    if (request.base == cmd.base && request.epoch == cmd.epoch && request.gpu == gpu)
      return false;
  m_reads.push_back({cmd.base, cmd.epoch, cycle, 0, gpu});
  m_read_peak = std::max(m_read_peak, static_cast<unsigned>(m_reads.size()));
  return false;
}

bool hbm_tile_protocol::send_read_request(uint64_t cycle) {
  for (auto &request : m_reads) {
    if (request.arrival) continue;
    request.arrival = cycle + 4 + m_link_latency;
    ++m_read_requests;
    printf("TILE_READ_REQUEST cycle=%llu base=%llx epoch=%llu gpu=%u\n",
           (unsigned long long)cycle, (unsigned long long)request.base,
           (unsigned long long)request.epoch, request.gpu);
    return true;
  }
  return false;
}

bool hbm_tile_protocol::send_read_reply(uint64_t cycle) {
  for (auto it = m_reads.begin(); it != m_reads.end(); ++it) {
    if (!it->arrival || it->arrival > cycle || it->reply_sent) continue;
    const auto found = m_tiles.find(it->base);
    if (found == m_tiles.end() || found->second.epoch < it->epoch) continue;
    auto &entry = found->second;
    const uint32_t bit = 1U << it->gpu;
    require(entry.epoch == it->epoch && entry.pull && (entry.consumers & bit),
            "invalid pending read", it->base, it->epoch);
    if (entry.remaining) continue;
    dispatch_notice({it->base, it->epoch, cycle, bit, true}, cycle);
    ++m_read_replies;
    m_read_wait += cycle + m_link_latency - it->submitted;
    if (m_link_latency) {
      it->reply_sent = true;
    } else {
      m_reads.erase(it);
    }
    return true;
  }
  return false;
}

bool hbm_tile_protocol::tracked(uint64_t addr) const {
  if (!m_enabled.load(std::memory_order_acquire)) return false;
  std::lock_guard<std::mutex> lock(m_mutex);
  return find(addr) != m_tiles.end();
}

bool hbm_tile_protocol::valid(uint64_t base, uint64_t epoch) const {
  std::lock_guard<std::mutex> lock(m_mutex);
  const auto found = m_tiles.find(base);
  return found != m_tiles.end() && found->second.epoch == epoch && !found->second.remaining;
}

bool hbm_tile_protocol::bypass_cache(uint64_t addr) const {
  if (!m_enabled.load(std::memory_order_acquire)) return false;
  std::lock_guard<std::mutex> lock(m_mutex);
  const auto it = find(addr);
  return it != m_tiles.end() && !it->second.immutable;
}

bool hbm_tile_protocol::stage(uint64_t addr, size_t size, const void *data,
                             unsigned gpu) {
  if (!m_enabled.load(std::memory_order_acquire)) return false;
  std::lock_guard<std::mutex> lock(m_mutex);
  const auto it = find(addr);
  if (it == m_tiles.end()) return false;
  auto &entry = it->second;
  const auto offset = addr - it->first;
  require(gpu == entry.producer && size <= entry.payload.size() - offset &&
              entry.remaining, "store outside producer's active version", addr, entry.epoch);
  for (size_t i = offset; i < offset + size; ++i) {
    require(entry.state[i] == 0, "multiple writes to one byte", addr, entry.epoch);
    entry.state[i] = 1;
  }
  memcpy(entry.payload.data() + offset, data, size);
  return true;
}

void hbm_tile_protocol::check_read(uint64_t addr, size_t size, int gpu) {
  if (!m_enabled.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lock(m_mutex);
  auto it = find(addr);
  if (it == m_tiles.end()) it = m_tiles.lower_bound(addr);
  for (; it != m_tiles.end() && it->first < addr + size; ++it) {
    const auto &entry = it->second;
    require(!entry.remaining, "read before publication", addr, entry.epoch);
    if (gpu >= 0) {
      const unsigned bit = 1U << gpu;
      require((entry.acquired & bit) && !(entry.released & bit),
              "read without matching acquire", addr, entry.epoch);
    }
  }
}

uint64_t hbm_tile_protocol::write_delay(uint64_t addr) const {
  if (!m_enabled.load(std::memory_order_acquire)) return 0;
  std::lock_guard<std::mutex> lock(m_mutex);
  const auto it = find(addr);
  if (it == m_tiles.end()) return 0;
  const auto &entry = it->second;
  return (addr - it->first) / 32 == entry.delayed_offset / 32 ? entry.delay_cycles : 0;
}

void hbm_tile_protocol::complete_write(uint64_t addr,
                                       const mem_access_byte_mask_t &mask,
                                       unsigned gpu, unsigned channel, uint64_t cycle) {
  if (!m_enabled.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lock(m_mutex);
  const auto it = find(addr);
  if (it == m_tiles.end()) return;
  auto &entry = it->second;
  const auto line = addr & ~uint64_t{127};
  for (unsigned i = 0; i < mask.size(); ++i) {
    if (!mask.test(i)) continue;
    const auto offset = line + i - it->first;
    require(gpu == entry.producer && offset < entry.state.size() &&
                entry.state[offset] == 1, "DRAM completion without staged data", addr, entry.epoch);
    entry.state[offset] = 2;
    --entry.remaining;
  }
  if (entry.remaining) return;

  m_memory->write(it->first, entry.payload.size(), entry.payload.data(), nullptr, nullptr);
  ++m_publications;
  m_bytes += entry.payload.size();
  printf("TILE_READY cycle=%llu base=%llx epoch=%llu gpu=%u channel=%u arm=%llu bytes=%zu\n",
         (unsigned long long)cycle, (unsigned long long)it->first,
         (unsigned long long)entry.epoch, gpu, channel,
         (unsigned long long)entry.arm_cycle, entry.payload.size());
  if (entry.pull) return;
  if (m_multicast) {
    m_notices.push_back({it->first, entry.epoch, cycle + 8, entry.consumers});
  } else {
    for (unsigned dest = 0; dest < 32; ++dest) {
      const uint32_t bit = 1U << dest;
      if (entry.consumers & bit)
        m_notices.push_back({it->first, entry.epoch, cycle + 8, bit});
    }
  }
}

bool hbm_tile_protocol::send_notice(uint64_t cycle) {
  if (m_notices.empty() || m_notices.front().ready > cycle) return false;
  std::lock_guard<std::mutex> lock(m_mutex);
  const auto notice = m_notices.front();
  dispatch_notice(notice, cycle);
  m_notices.pop_front();
  m_notifications += __builtin_popcount(notice.consumers);
  ++m_notice_packets;
  return true;
}

void hbm_tile_protocol::dispatch_notice(notification notice, uint64_t cycle) {
  if (!m_link_latency) {
    apply_notice(notice);
    return;
  }
  notice.ready = cycle + m_link_latency;
  m_notice_arrivals.push_back(notice);
}

void hbm_tile_protocol::apply_notice(const notification &notice) {
  auto &entry = m_tiles.at(notice.base);
  require(entry.epoch == notice.epoch, "notification for retired version",
          notice.base, notice.epoch);
  entry.notified |= notice.consumers;
}

void hbm_tile_protocol::deliver_notices(uint64_t cycle) {
  if (m_notice_arrivals.empty() || m_notice_arrivals.front().ready > cycle) return;
  std::lock_guard<std::mutex> lock(m_mutex);
  do {
    const auto &notice = m_notice_arrivals.front();
    apply_notice(notice);
    if (notice.completes_read) {
      const auto request = std::find_if(m_reads.begin(), m_reads.end(),
          [&](const read_request &pending) {
            return pending.base == notice.base && pending.epoch == notice.epoch &&
                   (1U << pending.gpu) == notice.consumers;
          });
      require(request != m_reads.end() && request->reply_sent,
              "read reply without pending request", notice.base, notice.epoch);
      m_reads.erase(request);
    }
    m_notice_arrivals.pop_front();
  } while (!m_notice_arrivals.empty() && m_notice_arrivals.front().ready <= cycle);
}

void hbm_tile_protocol::print_stats() const {
  if (!m_enabled.load(std::memory_order_acquire)) return;
  printf("TILE_STATS publications=%llu notifications=%llu bytes=%llu packets=%llu multicast=%u\n",
         (unsigned long long)m_publications, (unsigned long long)m_notifications,
         (unsigned long long)m_bytes, (unsigned long long)m_notice_packets, m_multicast);
  if (m_read_requests)
    printf("TILE_READ_STATS requests=%llu replies=%llu waiting_cycles=%llu peak=%u depth=%u pending=%zu\n",
           (unsigned long long)m_read_requests, (unsigned long long)m_read_replies,
           (unsigned long long)m_read_wait, m_read_peak, m_read_depth, m_reads.size());
}
