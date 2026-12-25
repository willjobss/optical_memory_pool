#include "sym_clock.h"

#include <algorithm>
#include <iterator>

sym_clock::sym_clock(double core_period, double l2_period, double dram_period,
                     double icnt_period)
    : m_periods{core_period, l2_period, dram_period, icnt_period} {}

unsigned sym_clock::next_domains() {
  m_current_time = m_next_time;
  unsigned domains = 0;
  for (unsigned i = 0; i < 4; ++i) {
    if (m_edges[i] <= m_current_time) {
      domains |= 1U << i;
      m_edges[i] += m_periods[i];
    }
  }
  m_next_time = *std::min_element(std::begin(m_edges), std::end(m_edges));
  return domains;
}

void sym_clock::reset(unsigned long long cycle) {
  std::fill(std::begin(m_edges), std::end(m_edges), 0);
  m_current_time = m_next_time = 0;
  m_cycle = m_epoch_start = cycle;
}
