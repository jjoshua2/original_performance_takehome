#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(ROOT_DIR, "tests")
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, TESTS_DIR)

from frozen_problem import Machine, Tree, Input, N_CORES, build_mem_image
from perf_takehome import KernelBuilder


@dataclass(frozen=True)
class Candidate:
    params: dict[str, Any]
    cycles: int


def normalize_params(params: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(params)
    hash_interleave = normalized.get("hash_interleave")
    if isinstance(hash_interleave, list):
        normalized["hash_interleave"] = tuple(hash_interleave)
    return normalized


def evaluate(
    params: dict[str, Any],
    forest_height: int,
    rounds: int,
    batch_size: int,
    cache: dict[tuple[tuple[str, Any], ...], int],
) -> int:
    params = normalize_params(params)
    key = tuple(sorted(params.items()))
    if key in cache:
        return cache[key]
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)
    kb = KernelBuilder(**params)
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    machine = Machine(mem, kb.instrs, kb.debug_info(), n_cores=N_CORES)
    machine.enable_pause = False
    machine.enable_debug = False
    machine.run()
    cache[key] = machine.cycle
    return machine.cycle


def neighbor_sets(search_space: dict[str, list[Any]]) -> dict[str, list[Any]]:
    return {k: v[:] for k, v in search_space.items() if v}


def generate_neighbors(params: dict[str, Any], search_space: dict[str, list[Any]]) -> list[dict[str, Any]]:
    neighbors = []
    for key, values in search_space.items():
        for val in values:
            if params.get(key) == val:
                continue
            next_params = dict(params)
            next_params[key] = val
            neighbors.append(next_params)
    return neighbors


def main() -> None:
    parser = argparse.ArgumentParser(description="Beam search kernel parameters.")
    parser.add_argument("--forest-height", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed-params", type=str, default="{}")
    parser.add_argument("--max-evals", type=int, default=None)
    parser.add_argument(
        "--hash-interleave-space",
        type=str,
        default="",
        help="Semicolon-delimited list like '1,1,1;1,2,1' to search hash interleave.",
    )
    args = parser.parse_args()

    base_params = {
        "unroll": 7,
        "load_interleave": 1,
        "compute_schedule": "stagewise",
        "hash_interleave": None,
        "block_group": 1,
        "gather_strategy": "by_buffer",
        "ii_target": None,
        "clamp_strategy": "valu",
        "skip_clamp_rounds": True,
        "small_level_max_depth": 2,
    }
    overrides = json.loads(args.seed_params)
    base_params.update(overrides)
    base_params = normalize_params(base_params)

    hash_interleave_space = []
    if args.hash_interleave_space:
        for group in args.hash_interleave_space.split(";"):
            parts = [int(p) for p in group.split(",") if p]
            if len(parts) == 3:
                hash_interleave_space.append(tuple(parts))
    search_space = neighbor_sets(
        {
            "unroll": [4, 5, 6, 7, 8],
            "load_interleave": [1, 2, 3],
            "compute_schedule": ["stagewise", "ii", "blockwise"],
            "block_group": [1, 2, 3],
            "gather_strategy": ["by_buffer", "round_robin"],
            "ii_target": [None, 2, 3, 4],
            "clamp_strategy": ["valu", "flow"],
            "small_level_max_depth": [1, 2, 3],
            "skip_clamp_rounds": [True, False],
            "hash_interleave": hash_interleave_space,
        }
    )

    cache: dict[tuple[tuple[str, Any], ...], int] = {}
    eval_count = 0
    print("Evaluating seed params...")
    seed_cycles = evaluate(
        base_params, args.forest_height, args.rounds, args.batch_size, cache
    )
    eval_count += 1
    beam = [Candidate(base_params, seed_cycles)]
    print(f"Seed cycles: {seed_cycles}")

    for step in range(args.steps):
        candidates: list[Candidate] = []
        seen = set()
        for cand in beam:
            for params in generate_neighbors(cand.params, search_space):
                params = normalize_params(params)
                key = tuple(sorted(params.items()))
                if key in seen:
                    continue
                seen.add(key)
                if args.max_evals is not None and eval_count >= args.max_evals:
                    break
                cycles = evaluate(
                    params, args.forest_height, args.rounds, args.batch_size, cache
                )
                eval_count += 1
                candidates.append(Candidate(params, cycles))
            if args.max_evals is not None and eval_count >= args.max_evals:
                break
        if args.max_evals is not None and eval_count >= args.max_evals:
            break
        candidates.sort(key=lambda c: c.cycles)
        beam = candidates[: args.beam_width]
        best = beam[0]
        print(f"Step {step + 1}: best cycles {best.cycles}")
        print(json.dumps(best.params, indent=2, sort_keys=True))

    print("Final beam:")
    for cand in beam:
        print(f"cycles={cand.cycles} params={cand.params}")


if __name__ == "__main__":
    main()
