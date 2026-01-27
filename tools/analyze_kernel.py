#!/usr/bin/env python3
import argparse
import os
import sys
from collections import Counter, defaultdict

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(ROOT_DIR, "tests")
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, TESTS_DIR)

from frozen_problem import Machine, Tree, Input, N_CORES, VLEN, build_mem_image
from perf_takehome import KernelBuilder
from problem import SLOT_LIMITS


def build_machine(args: argparse.Namespace) -> tuple[Machine, list[dict]]:
    forest = Tree.generate(args.forest_height)
    inp = Input.generate(forest, args.batch_size, args.rounds)
    mem = build_mem_image(forest, inp)
    kb = KernelBuilder(
        unroll=args.unroll,
        load_interleave=args.load_interleave,
        compute_schedule=args.compute_schedule,
        hash_interleave=args.hash_interleave,
        block_group=args.block_group,
        gather_strategy=args.gather_strategy,
        ii_target=args.ii_target,
        clamp_strategy=args.clamp_strategy,
        skip_clamp_rounds=args.skip_clamp_rounds,
        small_level_max_depth=args.small_level_max_depth,
    )
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), args.rounds)
    instrs = kb.instrs
    machine = Machine(mem, instrs, kb.debug_info(), n_cores=N_CORES)
    machine.enable_pause = False
    machine.enable_debug = False
    return machine, instrs


def analyze_instrs(instrs: list[dict]) -> dict:
    slot_counts = Counter()
    bundle_counts = Counter()
    bundle_sizes = []
    op_counts = Counter()
    for instr in instrs:
        bundle_sizes.append(sum(len(slots) for slots in instr.values()))
        for engine, slots in instr.items():
            slot_counts[engine] += len(slots)
            for slot in slots:
                if slot:
                    op_counts[(engine, slot[0])] += 1
        bundle_counts[len(instr)] += 1
    totals = sum(slot_counts.values())
    return {
        "slot_counts": slot_counts,
        "bundle_counts": bundle_counts,
        "bundle_sizes": bundle_sizes,
        "op_counts": op_counts,
        "total_slots": totals,
    }


def summarize_utilization(instrs: list[dict]) -> dict:
    engine_slots = defaultdict(int)
    engine_cycles = defaultdict(int)
    for instr in instrs:
        for engine in instr:
            engine_cycles[engine] += 1
        for engine, slots in instr.items():
            engine_slots[engine] += len(slots)
    return {
        "engine_cycles": engine_cycles,
        "engine_slots": engine_slots,
    }


def summarize_bundle_capacity(instrs: list[dict]) -> dict[str, float]:
    if not instrs:
        return {}
    totals = defaultdict(int)
    for instr in instrs:
        for engine, slots in instr.items():
            totals[engine] += len(slots)
    averages = {}
    for engine, total in totals.items():
        averages[engine] = total / len(instrs)
    return averages


def report_bottleneck(avg_slots: dict[str, float]) -> tuple[str, float, int]:
    best_engine = ""
    best_ratio = 0.0
    best_limit = 0
    for engine, avg in avg_slots.items():
        limit = SLOT_LIMITS.get(engine, 1)
        ratio = (avg / limit) if limit else 0.0
        if ratio > best_ratio:
            best_ratio = ratio
            best_engine = engine
            best_limit = limit
    return best_engine, best_ratio, best_limit


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze kernel instruction mix.")
    parser.add_argument("--forest-height", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--unroll", type=int, default=7)
    parser.add_argument("--load-interleave", type=int, default=1)
    parser.add_argument("--compute-schedule", default="stagewise")
    parser.add_argument("--hash-interleave", type=int, nargs=3, default=None)
    parser.add_argument("--block-group", type=int, default=1)
    parser.add_argument("--gather-strategy", default="by_buffer")
    parser.add_argument("--ii-target", type=int, default=None)
    parser.add_argument("--clamp-strategy", default="valu")
    parser.add_argument("--skip-clamp-rounds", action="store_true")
    parser.add_argument("--small-level-max-depth", type=int, default=2)
    parser.add_argument("--run", action="store_true", help="Run machine to collect cycles.")
    args = parser.parse_args()

    machine, instrs = build_machine(args)
    analysis = analyze_instrs(instrs)
    utilization = summarize_utilization(instrs)
    avg_slots = summarize_bundle_capacity(instrs)

    print("Instruction bundles:", len(instrs))
    print("Average bundle size:", sum(analysis["bundle_sizes"]) / len(instrs))
    print("Slot counts by engine:")
    for engine, count in analysis["slot_counts"].most_common():
        share = count / analysis["total_slots"] if analysis["total_slots"] else 0
        print(f"  {engine}: {count} ({share:.1%})")
    print("Bundle type counts (engines per bundle):")
    for bundle_size, count in sorted(analysis["bundle_counts"].items()):
        print(f"  {bundle_size}: {count}")
    print("Engine cycles (bundles with engine present):")
    for engine, count in sorted(utilization["engine_cycles"].items()):
        print(f"  {engine}: {count}")
    print("Engine slot totals:")
    for engine, count in sorted(utilization["engine_slots"].items()):
        print(f"  {engine}: {count}")
    print("Average slots per bundle (utilization vs limits):")
    for engine, avg in sorted(avg_slots.items()):
        limit = SLOT_LIMITS.get(engine, 1)
        pct = (avg / limit) if limit else 0
        print(f"  {engine}: {avg:.2f}/{limit} ({pct:.1%})")
    bottleneck_engine, ratio, limit = report_bottleneck(avg_slots)
    if bottleneck_engine:
        print(
            f"Bottleneck: {bottleneck_engine} at {ratio:.1%} of limit "
            f"({avg_slots[bottleneck_engine]:.2f}/{limit})."
        )
    print("Top instruction ops:")
    for (engine, op), count in analysis["op_counts"].most_common(10):
        print(f"  {engine}:{op} -> {count}")

    if args.run:
        machine.run()
        print("Cycles:", machine.cycle)


if __name__ == "__main__":
    main()
