import argparse
import csv
import itertools
import os
import random
import sys
from datetime import datetime

currentdir = os.path.dirname(os.path.abspath(__file__))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

from problem import (
    Machine,
    Tree,
    Input,
    N_CORES,
    reference_kernel2,
    build_mem_image,
)
from perf_takehome2 import KernelBuilder, BASELINE


def run_cycles(
    forest_height: int,
    rounds: int,
    batch_size: int,
    unroll: int,
    load_interleave: int,
    compute_schedule: str,
    hash_interleave: tuple[int, int, int],
    block_group: int,
    gather_strategy: str,
    clamp_strategy: str,
    prefetch_depth: int,
    seed: int,
    verify: bool,
) -> int:
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder(
        unroll=unroll,
        load_interleave=load_interleave,
        compute_schedule=compute_schedule,
        hash_interleave=hash_interleave,
        block_group=block_group,
        gather_strategy=gather_strategy,
        clamp_strategy=clamp_strategy,
        prefetch_depth=prefetch_depth,
    )
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

    machine = Machine(mem, kb.instrs, kb.debug_info(), n_cores=N_CORES)
    machine.enable_pause = False
    machine.enable_debug = False
    machine.run()

    if verify:
        for ref_mem in reference_kernel2(mem):
            pass
        inp_values_p = ref_mem[6]
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), "Incorrect output values"

    return machine.cycle


def iter_grid(
    unroll_options: list[int],
    load_interleave_options: list[int],
    hash_interleave_values: list[int],
    schedule_options: list[str],
    block_group_specs: list[str],
    gather_options: list[str],
    clamp_options: list[str],
    prefetch_depth_options: list[int],
):
    for unroll, load_interleave, schedule, prefetch_depth in itertools.product(
        unroll_options, load_interleave_options, schedule_options, prefetch_depth_options
    ):
        block_groups: list[int] = []
        for spec in block_group_specs:
            if spec == "unroll":
                block_groups.append(unroll)
            else:
                block_groups.append(int(spec))
        block_groups = sorted({bg for bg in block_groups if bg > 0 and bg <= unroll})
        for block_group in block_groups:
            for gather_strategy in gather_options:
                for clamp_strategy in clamp_options:
                    for h1 in hash_interleave_values:
                        for h2 in hash_interleave_values:
                            for h3 in hash_interleave_values:
                                yield (
                                    unroll,
                                    load_interleave,
                                    schedule,
                                    (h1, h2, h3),
                                    block_group,
                                    gather_strategy,
                                    clamp_strategy,
                                    prefetch_depth,
                                )


def iter_random(
    unroll_options: list[int],
    load_interleave_options: list[int],
    hash_interleave_values: list[int],
    schedule_options: list[str],
    block_group_specs: list[str],
    gather_options: list[str],
    clamp_options: list[str],
    prefetch_depth_options: list[int],
    trials: int,
    seed: int,
):
    rng = random.Random(seed)
    for _ in range(trials):
        unroll = rng.choice(unroll_options)
        load_interleave = rng.choice(load_interleave_options)
        schedule = rng.choice(schedule_options)
        block_groups: list[int] = []
        for spec in block_group_specs:
            if spec == "unroll":
                block_groups.append(unroll)
            else:
                block_groups.append(int(spec))
        block_groups = [bg for bg in block_groups if bg > 0 and bg <= unroll]
        block_group = rng.choice(block_groups)
        gather_strategy = rng.choice(gather_options)
        clamp_strategy = rng.choice(clamp_options)
        prefetch_depth = rng.choice(prefetch_depth_options)
        hash_interleave = (
            rng.choice(hash_interleave_values),
            rng.choice(hash_interleave_values),
            rng.choice(hash_interleave_values),
        )
        yield (
            unroll,
            load_interleave,
            schedule,
            hash_interleave,
            block_group,
            gather_strategy,
            clamp_strategy,
            prefetch_depth,
        )


def main():
    parser = argparse.ArgumentParser(description="Hybrid brute-force tuner for kernel scheduling.")
    parser.add_argument("--mode", choices=["grid", "random"], default="grid")
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--verify", action="store_true", default=False)
    parser.add_argument("--output", default="hybrid_tuning_results.csv")
    parser.add_argument("--unroll", default="4,5,6,7,8")
    parser.add_argument("--load-interleave", default="1,2,3")
    parser.add_argument("--hash-values", default="0,1,2,3")
    parser.add_argument("--block-groups", default="1,2,3,4,unroll")
    parser.add_argument("--schedule", default="stagewise,ii:1,ii:2,ii:3,ii:4,ii:5")
    parser.add_argument("--gather-strategy", default="by_buffer")
    parser.add_argument("--clamp-strategy", default="valu")
    parser.add_argument("--prefetch-depth", default="2,3,4")
    args = parser.parse_args()

    forest_height = 10
    rounds = 16
    batch_size = 256

    def parse_int_list(value: str) -> list[int]:
        if not value:
            return []
        return [int(chunk) for chunk in value.split(",") if chunk.strip()]

    def parse_schedule_list(value: str) -> list[str]:
        if not value:
            return []
        return [chunk.strip().lower() for chunk in value.split(",") if chunk.strip()]

    def parse_str_list(value: str) -> list[str]:
        if not value:
            return []
        return [chunk.strip().lower() for chunk in value.split(",") if chunk.strip()]

    unroll_options = parse_int_list(args.unroll)
    load_interleave_options = parse_int_list(args.load_interleave)
    hash_interleave_values = parse_int_list(args.hash_values)
    schedule_options = parse_schedule_list(args.schedule)
    gather_options = parse_str_list(args.gather_strategy)
    clamp_options = parse_str_list(args.clamp_strategy)
    prefetch_depth_options = parse_int_list(args.prefetch_depth)

    if (
        not unroll_options
        or not load_interleave_options
        or not hash_interleave_values
        or not prefetch_depth_options
    ):
        raise ValueError("unroll, load-interleave, and hash-values must be non-empty")
    if not schedule_options:
        schedule_options = ["stagewise"]
    if not gather_options:
        gather_options = ["by_buffer"]
    if not clamp_options:
        clamp_options = ["valu"]

    raw_block_groups = [chunk.strip().lower() for chunk in args.block_groups.split(",") if chunk.strip()]
    block_group_specs = []
    for chunk in raw_block_groups:
        if chunk == "unroll":
            block_group_specs.append(chunk)
        else:
            int(chunk)
            block_group_specs.append(chunk)
    if not block_group_specs:
        block_group_specs = ["unroll"]

    if args.mode == "grid":
        iterator = iter_grid(
            unroll_options,
            load_interleave_options,
            hash_interleave_values,
            schedule_options,
            block_group_specs,
            gather_options,
            clamp_options,
            prefetch_depth_options,
        )
    else:
        iterator = iter_random(
            unroll_options,
            load_interleave_options,
            hash_interleave_values,
            schedule_options,
            block_group_specs,
            gather_options,
            clamp_options,
            prefetch_depth_options,
            trials=args.trials,
            seed=args.seed,
        )

    top_results: list[
        tuple[int, int, int, str, tuple[int, int, int], int, str, str, int]
    ] = []

    with open(args.output, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "timestamp",
                "cycles",
                "unroll",
                "load_interleave",
                "schedule",
                "hash_interleave",
                "block_group",
                "gather_strategy",
                "clamp_strategy",
                "prefetch_depth",
                "speedup",
            ]
        )
        for (
            unroll,
            load_interleave,
            schedule,
            hash_interleave,
            block_group,
            gather_strategy,
            clamp_strategy,
            prefetch_depth,
        ) in iterator:
            cycle = run_cycles(
                forest_height,
                rounds,
                batch_size,
                unroll=unroll,
                load_interleave=load_interleave,
                compute_schedule=schedule,
                hash_interleave=hash_interleave,
                block_group=block_group,
                gather_strategy=gather_strategy,
                clamp_strategy=clamp_strategy,
                prefetch_depth=prefetch_depth,
                seed=args.seed,
                verify=args.verify,
            )
            speedup = BASELINE / cycle
            stamp = datetime.now().isoformat(timespec="seconds")
            writer.writerow(
                [
                    stamp,
                    cycle,
                    unroll,
                    load_interleave,
                    schedule,
                    f"{hash_interleave}",
                    block_group,
                    gather_strategy,
                    clamp_strategy,
                    prefetch_depth,
                    f"{speedup:.2f}",
                ]
            )
            csvfile.flush()

            top_results.append(
                (
                    cycle,
                    unroll,
                    load_interleave,
                    schedule,
                    hash_interleave,
                    block_group,
                    gather_strategy,
                    clamp_strategy,
                    prefetch_depth,
                )
            )
            top_results.sort(key=lambda row: row[0])
            top_results = top_results[:10]

            print(
                "unroll={} load_interleave={} schedule={} hash_interleave={} block_group={} "
                "gather_strategy={} clamp_strategy={} prefetch_depth={} cycles={} speedup={:.2f}x".format(
                    unroll,
                    load_interleave,
                    schedule,
                    hash_interleave,
                    block_group,
                    gather_strategy,
                    clamp_strategy,
                    prefetch_depth,
                    cycle,
                    speedup,
                )
            )

    print("\nTop 10:")
    for (
        cycle,
        unroll,
        load_interleave,
        schedule,
        hash_interleave,
        block_group,
        gather_strategy,
        clamp_strategy,
        prefetch_depth,
    ) in top_results:
        print(
            "cycles={} unroll={} load_interleave={} schedule={} hash_interleave={} block_group={} "
            "gather_strategy={} clamp_strategy={} prefetch_depth={}".format(
                cycle,
                unroll,
                load_interleave,
                schedule,
                hash_interleave,
                block_group,
                gather_strategy,
                clamp_strategy,
                prefetch_depth,
            )
        )


if __name__ == "__main__":
    main()
