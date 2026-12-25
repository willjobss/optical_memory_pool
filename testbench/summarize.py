#!/usr/bin/env python3
import argparse
import csv
import re
import subprocess
from pathlib import Path


def fields(line):
    return dict(part.split("=", 1) for part in line.split()[1:])


def section(log, name):
    return [fields(line) for line in log.splitlines() if line.startswith(name + " ")]


def require(condition, description):
    if not condition:
        raise SystemExit(description)


def load_result(path):
    log = path.read_text(errors="replace")
    name, mode = path.parent.name.rsplit("-", 1)
    require(f"PASS {name}\n" in log, f"{path}: CUDA validation failed")
    require(log.count("FlashGPU-Sim [build ") == 1, f"{path}: overlapping runs in the log")
    kernels = section(log, "HBM_KERNEL")
    builds = re.findall(r"^.*FlashGPU-Sim \[build ([^]]+)\]", log, re.M)
    pools = section(log, "HBM_POOL_STATS")
    devices = section(log, "HBM_GPU_STATS")
    stack_rows = [
        fields(line) for line in re.findall(
            r"^HBM_STACK_STATS stack=\d+ requests_per_channel=(?:\d+,){15}\d+$",
            log, re.M)
    ]
    matrix = section(log, "MATRIX")
    tp_input = section(log, "TP_INPUT")
    record = {
        "test": name,
        "mode": mode,
        "status": "PASS",
        "simulator_build": builds[0] if builds else "",
        "core_cycles": "",
        "kernel_count": len(kernels) if mode != "baseline" else 1,
        "tp_input": tp_input[-1]["matrices"] if tp_input else "",
        "gpu0_requests": "",
        "gpu1_requests": "",
        "gpu0_writes": "",
        "gpu1_writes": "",
        "gpu0_read_bytes": "",
        "gpu1_read_bytes": "",
        "tlb_lookups": "",
        "tlb_misses": "",
        "request_bw_stalls": "",
        "response_bw_stalls": "",
        "input_full_cycles": "",
        "output_full_cycles": "",
        "stacks_used": "",
        "channels_used": "",
        "max_abs_error": matrix[-1]["max_abs_error"] if matrix else "",
    }
    if mode == "baseline":
        record["core_cycles"] = int(re.findall(r"^gpu_sim_cycle = (\d+)", log, re.M)[-1])
    else:
        require(pools and kernels and len(devices) >= 2 and len(stack_rows) >= 16,
                f"{path}: missing timing statistics")
        final = pools[-1]
        config = section(log, "HBM_POOL_CONFIG")[-1]
        require((config["gpus"], config["stacks"], config["channels"]) == ("2", "16", "256"),
                f"{path}: pool topology")
        outcomes = devices[-2:]
        for device in outcomes:
            gpu = device["gpu"]
            require(device["pending"] == "0" and device["issued"] == device["completed"],
                    f"{path}: undelivered HBM requests")
            record[f"gpu{gpu}_requests"] = int(device["completed"])
            record[f"gpu{gpu}_writes"] = int(device["writes"])
            record[f"gpu{gpu}_read_bytes"] = int(device["read_bytes"])
        stacks = [list(map(int, s["requests_per_channel"].split(","))) for s in stack_rows[-16:]]
        require(sum(map(sum, stacks)) == sum(int(d["issued"]) for d in outcomes),
                f"{path}: channel and GPU request counts disagree")
        record.update({key: int(final[key]) for key in
                       ("tlb_lookups", "tlb_misses", "request_bw_stalls", "response_bw_stalls")})
        for key in ("input_full_cycles", "output_full_cycles"):
            if key in final:
                record[key] = int(final[key])
        record["core_cycles"] = int(final["cycles"])
        record["stacks_used"] = sum(any(stack) for stack in stacks)
        record["channels_used"] = sum(value > 0 for stack in stacks for value in stack)
        if name.startswith("01"):
            require(len(kernels) == 1 and kernels[0]["gpu"] == "0",
                    "01: expected one GPU 0 GEMM")
        if name.startswith("02"):
            require(record["gpu0_writes"] > 0 and record["gpu1_read_bytes"] == 262144,
                    "02: expected GPU 0 writes and GPU 1 reads")
        if name.startswith("03"):
            require(record["tp_input"] in ("structured", "dense"),
                    "03: missing TP input mode")
            require(len(kernels) == 5 and sum(k["gpu"] == "1" for k in kernels) == 2,
                    "03: expected four GEMMs and one reduction")
        if name.startswith("05"):
            first, second = [d for d in devices if d["gpu"] == "1"][:2]
            require(first["read_bytes"] == second["read_bytes"] == "131072",
                    "05: the second pass should hit L2")
        if name.startswith("06"):
            require(record["stacks_used"] == 16, "06: 64 KiB stride should reach every HBM")
        if name.startswith(("03", "04", "07", "08", "09")):
            on_gpu0 = [k for k in kernels if k["gpu"] == "0"]
            on_gpu1 = [k for k in kernels if k["gpu"] == "1"]
            require(any(max(int(a["start"]), int(b["start"])) <
                        min(int(a["end"]), int(b["end"]))
                        for a in on_gpu0 for b in on_gpu1), f"{name}: GPU kernels did not overlap")
        if name.startswith("09"):
            require(config["queue_depth"] == "4" and record["gpu0_requests"]
                    and record["gpu1_requests"] and record["input_full_cycles"]
                    and record["output_full_cycles"], "09: expected both queues to back up")
        if name.startswith("10"):
            first, second = pools[:2]
            require(int(second["tlb_lookups"]) > int(first["tlb_lookups"]) and
                    int(second["tlb_misses"]) - int(first["tlb_misses"]) == 256,
                    "10: GPU 1 should miss only on its 256 new output pages")
    evidence = [
        line.strip() for line in log.splitlines()
        if "FlashGPU-Sim [build " in line or re.match(
            r"^(HBM_(POOL_CONFIG|POOL_STATS|GPU_STATS|DRAM_STATS|KERNEL)|"
            r"gpu_sim_cycle =|gpu_tot_sim_cycle =|WORKLOAD_READ_BYTES|TP_INPUT|MATRIX|PASS )",
            line)
    ]
    if stack_rows:
        for row in stack_rows[-16:]:
            evidence.append(f'HBM_STACK_STATS stack={row["stack"]} '
                            f'requests_per_channel={row["requests_per_channel"]}')
    return record, kernels, evidence, log


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_bandwidth(path, rows):
    # Plot the measured read bandwidth on a zero-based axis.
    data = "\n".join(f'{i} {row["gpu_read_gb_s"]} "{row["link_tbps"]} TB/s"'
                     for i, row in enumerate(rows))
    commands = f"""
set terminal svg size 640,400 font "sans,12"
set encoding utf8
set title "Two-GPU streaming read throughput"
set xlabel "Configured HBM link bandwidth per direction"
set ylabel "GPU read throughput (GB/s)"
set border 3
set tics nomirror
set grid ytics lc rgb "#d9e0e8"
set xrange [-0.6:1.6]
set yrange [0:{max(float(row['gpu_read_gb_s']) for row in rows) * 1.22}]
set boxwidth 0.55
set style fill solid 0.9 noborder
unset key
$throughput << EOD
{data}
EOD
plot $throughput using 1:2:xticlabels(3) with boxes lc rgb "#2563a8", \
     $throughput using 1:($2 * 1.045):(sprintf("%.1f", $2)) with labels
"""
    with path.open("w") as output:
        subprocess.run(["gnuplot"], input=commands, text=True, stdout=output, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    paths = sorted(args.logs.glob("[0-9][0-9]_*/simulation.log"))
    require(len(paths) == 12, "expected 10 test cases and 12 runs")
    args.results.mkdir(parents=True, exist_ok=True)
    rows, bandwidth = [], []
    for path in paths:
        record, kernels, evidence, log = load_result(path)
        rows.append(record)
        (args.results / (path.parent.name + ".txt")).write_text("\n".join(evidence) + "\n")
        if record["test"].startswith("04"):
            measured_bytes = int(re.search(r"^WORKLOAD_READ_BYTES (\d+)", log, re.M)[1])
            core_mhz = float(re.findall(r"^-gpgpu_clock_domains\s+(\d+):", log, re.M)[-1])
            require(record["gpu0_read_bytes"] + record["gpu1_read_bytes"] == measured_bytes,
                    "04: the HBM reads should match the streaming input size")
            bandwidth.append({
                "link_tbps": int(record["mode"][0]),
                "cycles": record["core_cycles"],
                "gpu0_kernel_cycles": next(k["cycles"] for k in kernels if k["gpu"] == "0"),
                "gpu1_kernel_cycles": next(k["cycles"] for k in kernels if k["gpu"] == "1"),
                "read_bytes": measured_bytes,
                "gpu_read_gb_s": f"{measured_bytes * core_mhz / record['core_cycles'] / 1000:.3f}",
                "request_bw_stalls": record["request_bw_stalls"],
                "response_bw_stalls": record["response_bw_stalls"],
            })
    write_csv(args.results / "summary.csv", rows)
    bandwidth.sort(key=lambda row: row["link_tbps"], reverse=True)
    write_csv(args.results / "bandwidth.csv", bandwidth)
    plot_bandwidth(args.results / "bandwidth.svg", bandwidth)


if __name__ == "__main__":
    main()
