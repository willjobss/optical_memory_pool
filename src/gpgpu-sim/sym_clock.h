#ifndef FLASHGPU_SYM_CLOCK_H
#define FLASHGPU_SYM_CLOCK_H

// GPUs and the HBM pool sample the same domain edges before finishing a step.
class sym_clock {
 public:
  enum domain { CORE = 1, L2 = 2, DRAM = 4, ICNT = 8 };

  sym_clock(double core_period, double l2_period, double dram_period,
            double icnt_period);
  unsigned next_domains();
  void finish_step(unsigned domains) {
    if (domains & CORE) ++m_cycle;
  }
  void reset(unsigned long long cycle = 0);
  void begin_epoch() { m_epoch_start = m_cycle; }

  unsigned long long cycle() const { return m_cycle; }
  unsigned long long epoch_cycle() const { return m_cycle - m_epoch_start; }
  double step_seconds() const { return m_next_time - m_current_time; }

 private:
  const double m_periods[4];
  double m_edges[4] = {};
  double m_current_time = 0;
  double m_next_time = 0;
  unsigned long long m_cycle = 0;
  unsigned long long m_epoch_start = 0;
};

#endif
