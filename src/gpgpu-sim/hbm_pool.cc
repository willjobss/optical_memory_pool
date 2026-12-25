#include "hbm_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "dram.h"
#include "gpu-sim.h"
#include "hashing.h"
#include "hbm_moe.h"
#include "l2cache.h"
#include "mem_fetch.h"
#include "mem_latency_stat.h"

unsigned shared_tlb::map_stack(new_addr_type group, unsigned index, bool inverse) const {
  if (m_stacks == hbm_pool::default_stacks)
    return ipoly_hash_function(group, index, hbm_pool::default_stacks);

  if (m_stacks == hbm_pool::single_gpu_stacks) {
    // Rotate each group of 17 pages. Inverting the rotation recovers the VPN
    // while preserving every 4 KiB page offset, including across allocations.
    const unsigned shift = (group ^ (group >> 7)) % m_stacks;
    return (index + (inverse ? m_stacks - shift : shift)) % m_stacks;
  }

  // Permute a group as five sets of eight pages or 65 sets of two pages.
  const unsigned width = m_stacks == hbm_pool::expanded_stacks ? 8 : 2;
  const unsigned sets = m_stacks / width;
  const unsigned low =
      (index % width) ^ (ipoly_hash_function(group, 0, 16) & (width - 1));
  const unsigned shift = (group ^ (group >> 7)) % sets;
  const unsigned high = (index / width + (inverse ? sets - shift : shift)) % sets;
  return high * width + low;
}

new_addr_type shared_tlb::translate(new_addr_type addr) {
  const auto vpn = addr >> page_bits;
  auto &entry = m_entries[vpn % entries];
  const uint64_t cached = entry.load(std::memory_order_relaxed);
  m_lookups.fetch_add(1, std::memory_order_relaxed);
  unsigned stack;
  const auto group = vpn / m_stacks;
  if (cached && ((cached - 1) >> stack_bits) == vpn) {
    stack = (cached - 1) & ((1U << stack_bits) - 1);
  } else {
    stack = map_stack(group, vpn % m_stacks, false);
    entry.store(((vpn << stack_bits) | stack) + 1, std::memory_order_relaxed);
    m_misses.fetch_add(1, std::memory_order_relaxed);
  }
  const auto pfn = group * m_stacks + stack;
  return (pfn << page_bits) | (addr & ((1U << page_bits) - 1));
}

new_addr_type shared_tlb::untranslate(new_addr_type addr) const {
  const auto pfn = addr >> page_bits;
  const auto group = pfn / m_stacks;
  const auto vpn = group * m_stacks + map_stack(group, pfn % m_stacks, true);
  return (vpn << page_bits) |
         (addr & ((1U << page_bits) - 1));
}

shared_tlb::counters shared_tlb::stats() const {
  return {m_lookups.load(std::memory_order_relaxed),
          m_misses.load(std::memory_order_relaxed)};
}

hbm_pool::hbm_pool(const gpgpu_sim_config &config)
    : tiles(config.m_hbm_tile_multicast, std::min(64U, config.m_hbm_pool_queue_depth),
            config.m_hbm_pool_link_latency),
      clock(config.core_period, config.l2_period, config.dram_period,
            config.icnt_period),
      tlb(config.m_hbm_pool_stack_count),
      global_memory(std::make_shared<gpu_global_memory>()),
      m_config(new memory_config(config.m_memory_config)),
      m_stack_count(config.m_hbm_pool_stack_count),
      m_channel_hash_shift(config.m_hbm_pool_channel_hash_shift),
      m_channels(m_stack_count * channels_per_stack),
      m_gpu_count(config.m_hbm_pool_gpu_count),
      m_private(config.m_hbm_private),
      m_priority(config.m_hbm_tile_priority),
      m_per_gpu_bytes_per_second(
          std::llround(config.m_hbm_pool_per_gpu_bandwidth_tbps * 1e12)),
      m_queues(m_per_gpu_bytes_per_second ? m_gpu_count : 1),
      m_queue_depth(config.m_hbm_pool_queue_depth),
      m_packet_bytes(config.m_hbm_pool_packet_bytes),
      m_channel_queue_depth(m_config->gpgpu_frfcfs_dram_sched_queue_size
                                ? m_config->gpgpu_frfcfs_dram_sched_queue_size
                                : m_queue_depth),
      m_bytes_per_second(config.m_hbm_pool_request_bandwidth_tbps > 0
                            ? std::llround(config.m_hbm_pool_request_bandwidth_tbps * 1e12)
                            : uint64_t(m_gpu_count) * 100'000'000'000'000ULL),
      m_response_bytes_per_second(
          std::llround(config.m_hbm_pool_bandwidth_tbps * 1e12)),
      m_link_latency(config.m_hbm_pool_link_latency),
      m_bytes_denominator(std::llround(config.icnt_freq * m_packet_bytes)),
      m_peer_bytes_per_second(std::llround(config.m_hbm_peer_bandwidth_tbps * 1e12)) {
  if (m_channel_hash_shift >= sizeof(new_addr_type) * 8) {
    std::fprintf(stderr, "-gpgpu_hbm_pool_channel_hash_shift must be 0 through 63\n");
    std::abort();
  }
  std::printf("HBM_POOL_CHANNEL_HASH shift=%u\n", m_channel_hash_shift);
  tiles.set_memory(global_memory->data);
  global_memory->data->set_tile_protocol(&tiles);
  m_config->m_n_mem = m_channels.size();
  m_config->m_n_mem_sub_partition = m_channels.size();
  m_config->m_n_sub_partition_per_memory_channel = 1;
  // The pool decodes the HBM and channel before decoding the channel-local
  // column, bank and row with the existing DRAM address mapping.
  m_config->m_address_mapping.init_channel_address();
  m_stats.reset(new memory_stats_manager_t(
      config.num_shader(), m_config.get(), &config.m_shader_config, nullptr));
  for (unsigned id = 0; id < m_channels.size(); ++id)
    m_channels[id].dram.reset(
        new dram_t(id, m_config.get(), m_stats.get(), clock));

  printf("HBM_POOL_CONFIG gpus=%u stacks=%u channels=%u bw_tbps=%.6g "
         "link_hz=%.0f packet_bytes=%u queue_depth=%u\n",
         gpu_count(), m_stack_count, m_config->m_n_mem,
         m_per_gpu_bytes_per_second ? m_gpu_count * m_per_gpu_bytes_per_second / 1e12
                                    : config.m_hbm_pool_bandwidth_tbps,
         config.icnt_freq, m_packet_bytes, m_queue_depth);
  const auto aggregate_rate = m_gpu_count * m_per_gpu_bytes_per_second;
  printf("HBM_POOL_LINK request_tbps=%.6g response_tbps=%.6g one_way_cycles=%llu\n",
         (aggregate_rate ? aggregate_rate : m_bytes_per_second) / 1e12,
         (aggregate_rate ? aggregate_rate : m_response_bytes_per_second) / 1e12,
         (unsigned long long)m_link_latency);
  if (m_per_gpu_bytes_per_second)
    printf("HBM_GPU_LINK request_tbps=%.6g response_tbps=%.6g queue_depth=%u\n",
           m_per_gpu_bytes_per_second / 1e12, m_per_gpu_bytes_per_second / 1e12,
           m_queue_depth);
}

hbm_pool::~hbm_pool() = default;

bool hbm_pool::control_pending() const {
  return tiles.pending() || (m_moe && m_moe->pending());
}

void hbm_pool::configure_moe(const hbm_moe_config &config) {
  m_moe.reset(new hbm_moe(*this, config));
}

bool hbm_pool::moe_command(const hbm_moe_command &command, unsigned gpu) {
  return m_moe->execute(command, gpu, clock.cycle());
}

void hbm_pool::attach(unsigned device, const gpgpu_sim &gpu) {
  m_slices_per_gpu = gpu.m_memory_config->m_n_mem_sub_partition;
  assert(m_slices.size() == device * m_slices_per_gpu);
  m_slices.insert(m_slices.end(), gpu.m_memory_sub_partition,
                  gpu.m_memory_sub_partition + m_slices_per_gpu);
}

void hbm_pool::assign_home(uint64_t addr, uint64_t bytes, unsigned gpu) {
  if (!m_private || !bytes) return;
  std::lock_guard<std::mutex> lock(m_allocation_mutex);
  m_allocations.emplace(addr, allocation{addr + bytes, gpu});
}

unsigned hbm_pool::home_of(uint64_t addr, unsigned fallback) const {
  if (!m_private) return 0;
  std::lock_guard<std::mutex> lock(m_allocation_mutex);
  auto it = m_allocations.upper_bound(addr);
  if (it == m_allocations.begin()) return fallback;
  --it;
  return addr < it->second.end ? it->second.gpu : fallback;
}

addrdec_t hbm_pool::decode(new_addr_type addr) const {
  constexpr unsigned line_bits = 7;
  constexpr unsigned channel_bits = 4;
  constexpr unsigned line_mask = (1U << line_bits) - 1;
  const auto page = addr >> shared_tlb::page_bits;
  const unsigned offset = addr & ((1U << shared_tlb::page_bits) - 1);
  const unsigned stack = page % m_stack_count;
  const auto group = page / m_stack_count;
  // A shift of two keeps four consecutive page groups on the same channel
  // permutation as the channel-local column address advances.
  const unsigned channel_in_stack =
      ipoly_hash_function(group >> m_channel_hash_shift,
                          (offset >> line_bits) & (channels_per_stack - 1),
                          channels_per_stack);
  const new_addr_type channel_addr =
      (((group << (shared_tlb::page_bits - line_bits - channel_bits)) |
        (offset >> (line_bits + channel_bits))) << line_bits) |
      (offset & line_mask);
  addrdec_t result;
  m_config->m_address_mapping.addrdec_tlx(channel_addr, &result);
  result.chip = stack * channels_per_stack + channel_in_stack;
  return result;
}

uint64_t hbm_pool::link_slots(uint64_t &fraction, uint64_t rate) const {
  fraction += rate;
  const uint64_t slots = fraction / m_bytes_denominator;
  fraction %= m_bytes_denominator;
  return slots;
}

void hbm_pool::collect_requests(std::array<uint64_t, max_gpus> *slots) {
  const unsigned total = m_slices.size();
  unsigned next = m_next_slice;
  bool input_full = false, bandwidth_stall = false;
  for (unsigned i = 0; i < total; ++i) {
    const unsigned index = (m_next_slice + i) % total;
    const unsigned device = index / m_slices_per_gpu;
    auto &input = queues_for(device).input;
    if (input.size() == m_queue_depth) {
      input_full = true;
      if (!slots) break;
      continue;
    }
    auto *slice = m_slices[index];
    if (slice->L2_dram_queue_empty()) continue;
    if (slots && !(*slots)[device]) {
      bandwidth_stall = true;
      continue;
    }
    auto *mf = slice->L2_dram_queue_top();
    const auto gpu_address = mf->get_addr();
    auto pool_address = gpu_address;
    const auto access = mf->get_access_type();
    // This range also identifies local data in writebacks and write allocations.
    if (gpu_address >= LOCAL_GENERIC_START && gpu_address < SHARED_GENERIC_START) {
      constexpr unsigned device_bits = 5;
      static_assert(max_gpus == (1u << device_bits));
      pool_address |= new_addr_type{device} << (64 - device_bits);
    }
    // Keep the GPU address in the mem_fetch for the L2 fill and reply.
    auto address = decode(tlb.translate(pool_address));
    const unsigned home = home_of(gpu_address, device);
    if (m_private) {
      const unsigned channels_per_gpu = m_channels.size() / gpu_count();
      address.chip = home * channels_per_gpu + address.chip % channels_per_gpu;
    }
    mf->set_pool_route(address, slice, device);
    mf->set_pool_ingress(clock.cycle());
    const bool publishing = m_priority && access == GLOBAL_ACC_W &&
                            tiles.tracked(gpu_address);
    mf->set_status(IN_HBM_POOL_INPUT_QUEUE, clock.cycle());
    input.push_back({mf, slice, device, home, publishing, clock.cycle()});
    input_full |= input.size() == m_queue_depth;
    slice->L2_dram_queue_pop();
    if (slots) --(*slots)[device];
    ++m_device[device].pending;
    next = (index + 1) % total;
  }
  m_next_slice = next;
  if (input_full) ++m_input_full_cycles;
  if (bandwidth_stall) ++m_request_bw_stalls;
}

void hbm_pool::send_requests(std::array<uint64_t, max_gpus> slots) {
  auto can_send = [&](const request &req) {
    return (m_per_gpu_bytes_per_second || slots[link_of(req)]) &&
           m_channels[req.mf->get_dram_addr().chip].input.size() < m_channel_queue_depth;
  };
  bool bandwidth_stall = false;
  for (unsigned i = 0; i < m_queues.size(); ++i) {
    auto &input = m_queues[(m_next_link + i) % m_queues.size()].input;
    while (!input.empty()) {
      auto it = input.end();
      if (m_priority && m_request_grants % 4 == 0) {
        it = std::find_if(input.begin(), input.end(),
                          [&](const request &req) { return req.publish_store && can_send(req); });
        if (it != input.end() && it != input.begin()) ++m_priority_grants;
      }
      if (it == input.end()) it = std::find_if(input.begin(), input.end(), can_send);
      if (it == input.end()) break;

      auto &target = m_channels[it->mf->get_dram_addr().chip];
      it->mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE, clock.cycle());
      const auto delay = it->mf->get_access_type() == GLOBAL_ACC_W
          ? tiles.write_delay(it->mf->get_addr()) : 0;
      target.input.push_back(
          {it->mf, clock.cycle() + m_link_latency + m_config->dram_latency + delay});
      ++m_device[it->device].issued;
      ++target.requests;
      if (!m_per_gpu_bytes_per_second) --slots[link_of(*it)];
      input.erase(it);
      ++m_request_grants;
    }
    if (!m_per_gpu_bytes_per_second)
      bandwidth_stall |= std::any_of(input.begin(), input.end(), [&](const request &req) {
        return !slots[link_of(req)];
      });
  }
  m_next_link = (m_next_link + 1) % m_queues.size();
  if (bandwidth_stall) ++m_request_bw_stalls;
}

void hbm_pool::cycle_channels() {
  const unsigned start = m_next_channel;
  const unsigned channel_count = m_channels.size();
  bool output_full = false;
  for (unsigned i = 0; i < channel_count; ++i) {
    const unsigned id = (start + i) % channel_count;
    auto &target = m_channels[id];
    auto &dram = *target.dram;
    if (auto *mf = dram.return_queue_top()) {
      auto &output = queues_for(mf->pool_device()).output;
      if (output.size() < m_queue_depth) {
        if (mf->get_access_type() == GLOBAL_ACC_W)
          tiles.complete_write(mf->get_addr(),
                               mf->get_access_byte_mask(), mf->pool_device(),
                               id, clock.cycle());
        const unsigned home = m_private ? id / (channel_count / gpu_count()) : 0;
        output.push_back({mf, mf->pool_slice(), mf->pool_device(), home, false,
                          mf->pool_ingress()});
        mf->set_status(IN_HBM_POOL_OUTPUT_QUEUE, clock.cycle());
        dram.return_queue_pop();
        m_next_channel = (id + 1) % channel_count;
      }
      output_full |= output.size() == m_queue_depth;
    }
    dram.cycle();
    if (!target.input.empty() && target.input.front().ready_cycle <= clock.cycle() &&
        !dram.full(target.input.front().mf->get_is_write())) {
      dram.push(target.input.front().mf);
      target.input.pop_front();
    }
  }
  if (output_full) ++m_output_full_cycles;
}

bool hbm_pool::response_can_arrive(const request &packet) const {
  const auto access = packet.mf->get_access_type();
  return access == L1_WRBK_ACC || access == L2_WRBK_ACC ||
         !packet.slice->dram_L2_queue_full();
}

void hbm_pool::complete_response(const request &packet) {
  auto *mf = packet.mf;
  auto &stats = m_device[packet.device];
  if (mf->get_is_write()) {
    ++stats.writes;
  } else {
    stats.read_bytes += mf->get_data_size();
    const auto latency = clock.cycle() - packet.enqueued;
    ++m_read_latency[std::min<uint64_t>(latency, m_read_latency.size() - 1)];
    ++m_read_latency_samples;
  }
  if (mf->get_access_type() == L1_WRBK_ACC || mf->get_access_type() == L2_WRBK_ACC) {
    packet.slice->set_done(mf);
    delete mf;
  } else {
    mf->set_status(IN_PARTITION_DRAM_TO_L2_QUEUE, clock.cycle());
    packet.slice->dram_L2_queue_push(mf);
  }
  --stats.pending;
  ++stats.completed;
}

void hbm_pool::deliver_responses(std::array<uint64_t, max_gpus> slots,
                                 std::array<uint64_t, max_gpus> peer_slots) {
  bool bandwidth_stall = false;
  for (auto &queues : m_queues) {
    auto &in_flight = queues.in_flight;
    auto &output = queues.output;
    for (auto it = in_flight.begin();
         it != in_flight.end() && it->arrival <= clock.cycle();) {
      if (response_can_arrive(it->packet)) {
        complete_response(it->packet);
        it = in_flight.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = output.begin(); it != output.end();) {
      if (m_link_latency && in_flight.size() == m_queue_depth) break;
      const auto link = link_of(*it);
      const bool remote = m_private && it->home != it->device;
      if (!slots[link] || (remote && !peer_slots[it->device])) {
        ++it;
        continue;
      }
      if (m_link_latency) {
        in_flight.push_back({*it, clock.cycle() + m_link_latency});
      } else if (response_can_arrive(*it)) {
        complete_response(*it);
      } else {
        ++it;
        continue;
      }
      --slots[link];
      if (remote) {
        --peer_slots[it->device];
        ++m_peer_packets;
      }
      it = output.erase(it);
    }
    bandwidth_stall |= std::any_of(output.begin(), output.end(), [&](const request &req) {
      return !slots[link_of(req)];
    });
  }
  if (bandwidth_stall) ++m_response_bw_stalls;
}

void hbm_pool::cycle(unsigned domains) {
  if (m_moe && (domains & sym_clock::CORE)) m_moe->cycle(clock.cycle());
  if (domains & sym_clock::ICNT) {
    tiles.deliver_notices(clock.cycle());
    std::array<uint64_t, max_gpus> requests{}, responses{}, peer{};
    const unsigned links = (m_private || m_per_gpu_bytes_per_second) ? gpu_count() : 1;
    const auto request_rate = m_per_gpu_bytes_per_second
                                  ? m_per_gpu_bytes_per_second : m_bytes_per_second / links;
    const auto response_rate = m_per_gpu_bytes_per_second
                                   ? m_per_gpu_bytes_per_second : m_response_bytes_per_second / links;
    for (unsigned id = 0; id < links; ++id) {
      requests[id] = link_slots(m_request_fraction[id], request_rate);
      responses[id] = link_slots(m_response_fraction[id], response_rate);
      if (m_private) peer[id] = link_slots(m_peer_fraction[id], m_peer_bytes_per_second);
    }
    if (requests[0] && tiles.send_read_request(clock.cycle())) --requests[0];
    if (responses[0] &&
        (tiles.send_read_reply(clock.cycle()) || tiles.send_notice(clock.cycle())))
      --responses[0];
    deliver_responses(responses, peer);
    send_requests(requests);
    if (m_per_gpu_bytes_per_second) collect_requests(&requests);
  }
  if (domains & sym_clock::DRAM) cycle_channels();
  if ((domains & sym_clock::L2) && !m_per_gpu_bytes_per_second) collect_requests();
}

void hbm_pool::print_stats() const {
  flockfile(stdout);
  if (m_moe) m_moe->print_stats();
  auto translation = tlb.stats();
  printf("HBM_POOL_STATS cycles=%llu tlb_lookups=%llu tlb_misses=%llu "
         "request_bw_stalls=%llu response_bw_stalls=%llu "
         "input_full_cycles=%llu output_full_cycles=%llu\n",
         clock.cycle(), (unsigned long long)translation.lookups,
         (unsigned long long)translation.misses,
         (unsigned long long)m_request_bw_stalls,
         (unsigned long long)m_response_bw_stalls,
         (unsigned long long)m_input_full_cycles,
         (unsigned long long)m_output_full_cycles);
  for (unsigned device = 0; device < gpu_count(); ++device) {
    const auto &s = m_device[device];
    printf("HBM_GPU_STATS gpu=%u issued=%llu completed=%llu "
           "writes=%llu read_bytes=%llu pending=%llu\n",
           device, (unsigned long long)s.issued, (unsigned long long)s.completed,
           (unsigned long long)s.writes, (unsigned long long)s.read_bytes,
           (unsigned long long)s.pending);
  }
  for (unsigned stack = 0; stack < m_stack_count; ++stack) {
    printf("HBM_STACK_STATS stack=%u requests_per_channel=", stack);
    for (unsigned ch = 0; ch < channels_per_stack; ++ch) {
      printf("%s%llu", ch ? "," : "",
             (unsigned long long)m_channels[stack * channels_per_stack + ch].requests);
    }
    printf("\n");
  }
  unsigned p95_read = 0;
  if (m_read_latency_samples) {
    uint64_t count = m_read_latency[0];
    const uint64_t rank = m_read_latency_samples - m_read_latency_samples / 20;
    while (count < rank) count += m_read_latency[++p95_read];
  }
  printf("COLLECTIVE_FABRIC private=%u peer_packets=%llu priority_grants=%llu "
         "p95_pool_read_cycles=%u\n", m_private, (unsigned long long)m_peer_packets,
         (unsigned long long)m_priority_grants, p95_read);
  tiles.print_stats();
  funlockfile(stdout);
}

void hbm_pool::print_dram_stats(FILE *out) const {
  uint64_t totals[9] = {};
  for (const auto &ch : m_channels) {
    unsigned s[9];
    ch.dram->set_dram_power_stats(s[0], s[1], s[2], s[3], s[4], s[5],
                                  s[6], s[7], s[8]);
    for (unsigned i = 0; i < 9; ++i) totals[i] += s[i];
  }
  fprintf(out, "HBM_DRAM_STATS commands=%llu activates=%llu reads=%llu "
               "writes=%llu requests=%llu\n",
          (unsigned long long)totals[0], (unsigned long long)totals[3],
          (unsigned long long)totals[5], (unsigned long long)(totals[6] + totals[7]),
          (unsigned long long)totals[8]);
}
