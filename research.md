# Kernel Optimization Research Log

## Goal
Reduce simulated kernel cycles (submission harness) from the baseline 147,734 toward <2,000 cycles without modifying tests.

## Current Best (as of latest manual tuning)
- **Cycles:** 1,502
- **Config:** unroll=6, load_interleave=1, block_group=1, compute_schedule=stagewise
- **Speedup:** 98.4x over baseline
- **Notes:** Pre-allocated constants moved to prologue. Theoretical minimum is 1,396 cycles.
- **Target:** 1,487 (need 15 more cycles)
- **Tests:** Passes test_opus45_2hr (1579), fails test_opus45_11hr (1487)
- **Applied via:** `apply_optimizations.py`

## Recent Progress (1537 → 1502 = 35 cycles saved)
Latest optimizations:
1. **Pre-allocate hash constants** - Moved 12 hash vconsts to prologue (saved 20 cycles)
2. **Pre-allocate batch offsets** - Moved 32 batch index consts to prologue (saved 15 cycles)

## Previous Progress (1613 → 1537 = 76 cycles saved)
Key optimizations that achieved 1537 cycles:
1. **Skip index updates** - Don't compute when not needed (last round, wrap_to_zero, depth 0)
2. **depth1_fastpath** - Reuse `tmp3` from node selection: `idx = 2*tmp3 + 3 + (val & 1)`
3. **uniform_idx_round** - Simplified depth 0: `idx = (val & 1) + 1`
4. **Store values in last round** - Inline vstore during final round computation
5. **Prologue repacking** - Re-schedule prologue for better VLIW utilization
6. **Reduced init_vars** - Only load 4 needed variables instead of 7

## Gap Analysis (1537 → 1396 theoretical)
| Source | Cycles | Notes |
|--------|--------|-------|
| Zero-VALU bundles | 50 | 43 load-only, 2 flow, 2 alu, 2 store, 1 mixed |
| Wasted VALU slots | 90 | 545 slots in partial bundles |
| Other overhead | 1 | |
| **Total gap** | **141** | |

## VALU Operation Breakdown (8377 total)
| Operation | Count | % | Source |
|-----------|-------|---|--------|
| ^ (XOR) | 3072 | 36.7% | Hash stages + val^node |
| multiply_add | 1920 | 22.9% | Hash fused stages + index |
| + | 1248 | 14.9% | Index updates + hash |
| >> | 1024 | 12.2% | Hash right shifts |
| << | 512 | 6.1% | Hash left shifts |
| & | 512 | 6.1% | Index bit extraction |
| < | 64 | 0.8% | Clamp comparisons |
| vbroadcast | 25 | 0.3% | Setup constants |

**Key insight:** Hash operations are 78% of VALU and CANNOT be changed.

## Tooling Added
- `tools/kernel_stats.py`: instruction mix + slot utilization per engine.
- `tools/kernel_profiler.py`: segment/marker-based profiling and utilization.
- `tools/kernel_tuner.py`: small brute-force sweep for unroll/load/schedule.
- `tools/kernel_hybrid_tuner.py`: hybrid brute-force sweep for hash interleave, block grouping, gather strategy.
- `watch_trace.py` + `watch_trace.html`: Perfetto/trace viewer for instruction bundles.

## Optimizations Tried (and Outcomes)
### Vectorization and Slot Packing
- Vectorized kernel loop using SIMD (`vload`, `valu`, `vstore`) for the bulk of the batch.
- Packed VLIW slots with hazard-aware bundling to fill `alu/valu/load/store` engines.
- **Outcome:** Major cycle reduction vs scalar baseline.

### Double-Buffered Vector Pipelining
- Overlapped gather loads with hash compute using alternating buffer sets.
- Added interleaving of pending loads within compute.
- **Outcome:** Significant improvement; load engine better utilized.

### Deep Prefetch Pipeline (Triple+ Buffer)
- Added a configurable `prefetch_depth` knob to allow >2 buffer stages.
- Generalized buffer allocation to use extra stages if scratch permits.
- Implemented a pipeline that prefetches multiple future groups and drains their loads during compute.

### Unroll and Scheduling Tweaks
- Unroll factor adjustments: 2 -> 6 (best), 8 regressed.
- Load interleave count: 1, 2, 3 tested; **2 best**.
- Blockwise schedule (compute each block fully before next) was much worse.
- Block grouping (group size smaller than unroll) showed no improvement.

### Instruction Substitutions
- Replaced `flow vselect` with `valu multiply_add` using 0/1 masks to reduce flow slots.
- **Outcome:** Reduced flow pressure and improved packing.

### Clamp and Index Specialization
- Skipped clamp on rounds where indices can’t overflow; wrap-round sets idx directly to 0.
- Uniform-idx rounds use a cached `root_vec` and skip gathers entirely.
- Small-level preload for depth 1-2 avoids per-lane gathers.

### Hash and Gather Scheduling Experiments
- Hash-stage interleave patterns `(h1,h2,h3)` across valu ops (0..3 each): no improvement.
- Gather ordering: by buffer vs round-robin across buffers: no improvement.

## Brute-Force Sweep Summary
### Simple sweep (kernel_tuner)
- Unroll ∈ {4,6,8}, load_interleave ∈ {1,2,3}, schedule ∈ {stagewise,blockwise}
- **Best:** unroll=6, load_interleave=2, stagewise → 2,847 cycles

### Hybrid sweep (kernel_hybrid_tuner)
- Searched hash_interleave, block_group, gather_strategy
- **Result:** Earlier sweeps held at 2,847 cycles; new sweep should include prefetch_depth and II schedule.

## Observations
- Load engine is a bottleneck; compute can often hide load latency only with careful interleaving.
- Flow engine slots are expensive; removing `vselect` helped.
- Unroll=6 likely balances ILP with scratch pressure.

## KEY FINDING: Const Load Overhead
Analysis revealed that **41 of 44 load-only bundles are `const` loads** that happen AFTER the pause:
- Prologue const loads: 9 (well-packed, 2/cycle)
- Main body const loads: 41 (1 per cycle = 41 wasted cycles!)

These const loads are created lazily by `scratch_vconst()` during body emission for hash constants.
The scheduler sees them as having dependencies (due to scratch address allocation) but they're actually independent.

**Potential fix:** Pre-allocate all hash constants in prologue before pause.

**STATUS: FIXED** - Applied via `apply_optimizations.py`. Now at 1502 cycles.

## Current Bottleneck Analysis (at 1502 cycles)
- Total VALU: 8377 ops → minimum 1396 cycles (6 ops/cycle)
- Total Flow: 262 ops → can pack with VALU
- Total Load: 2653 ops → can pack with VALU
- Gap: 106 cycles (1502 - 1396)
- Zero-VALU bundles: 22 (16 in prologue for const loads)
- Partial bundles: 213 with 503 wasted VALU slots

## TODO: Path to 1487 cycles (15 more cycles needed)
Priority: Improve VALU packing in partial bundles

### Completed
- [x] **Pre-allocate hash constants in prologue** - DONE via `apply_optimizations.py`
- [x] **Pre-allocate batch offset constants** - DONE, saved 35 cycles total (1537→1502)

### High Priority
- [ ] **Improve scheduler heuristics** - Current uses succs*crit, could try different priority
- [ ] **Extend small_level to depth 3** - Eliminates 8 gather loads/vector for depth 3 rounds
  - Requires 8-node vselect tree (7 vselects + 5 VALU ops)
  - Status: Attempted multiple times, complex selection logic is buggy
  
### Analysis
- All 256 vselects are in full VALU bundles (6 ops) - no flow overhead
- Gap is from 22 zero-VALU bundles (16 prologue) + 503 wasted slots in partial bundles

### Attempted but didn't help
- **Depth 3 small_level**: Implemented correctly but INCREASED cycles (1502→1583)
  - 8 vselects + 4 VALU comparisons = 12 ops per vector
  - 8 gathers = 8 loads (pack 2/cycle = 4 cycles) 
  - Trade-off unfavorable: vselects add flow pressure, gathers are cheap
  
- **Hash stage interleaving (hash_interleave parameter)**: Tested all (h1,h2,h3) from (0,0,0) to (4,4,4)
  - No improvement found - scheduler already optimal
  
- **XOR + Hash fusion**: Algebraically analyzed, not possible
  - Still need XOR result first, so 2 ops minimum
  
- **Round merging/skipping**: Not possible - all 16 rounds needed for correctness

- **Partial bundle analysis**: Cluster in chunks 7-8 (depths 7-8, deep gathers)
  - Pattern: 4 VALU + 2 LOAD bundles (loads saturated, not enough VALU ready)
  - Root cause: VALU dependencies prevent more ops from being scheduled together

- **Emission restructuring**: Separated op1/op3/op2 phases for unfused hash stages
  - No improvement - scheduler already optimal regardless of emission order
  
- **Scheduler VALU prioritization**: Modified engine order to prioritize VALU
  - No improvement - order doesn't matter when dependencies constrain scheduling

## Summary of Optimization Journey
- **Baseline**: 147,734 cycles
- **Starting point**: 1,537 cycles (after previous optimizations)
- **Current best**: 1,502 cycles (98.4x speedup)
- **Theoretical min**: 1,396 cycles (VALU-bound at 6 ops/cycle)
- **Gap**: 106 cycles (7% overhead)

## Fundamental Limits Identified
1. **Hash function fixed**: XOR stages (1,3,5) require 3 ops each, cannot be fused
2. **All rounds required**: No round can be skipped or merged
3. **Scheduler near-optimal**: 94.7% VALU efficiency in main body
4. **Prologue load-bound**: 32 cycles, min 30 for 61 loads
5. **Dependencies inherent**: VALU ops have chains that prevent better packing
6. **vselect bundles full**: All 256 vselect bundles have 6 VALU ops (0 spare)
7. **No intermediate loads/stores**: Data stays in scratch arrays between rounds

## Additional Attempts (Session 2)
- **vselect to VALU conversion**: Would add cycles (vselect bundles already full)
- **Prologue reduction**: Already near minimum (32 cycles, needs 30 for loads)
- **compute_schedule variations**: All give 1502 (interleaved, blockwise, ii)
- **load_interleave tuning**: 0-9 all give 1502
- **Cross-round optimization**: Blocked by val->idx dependencies
- **Multi-pass processing**: No intermediate load/store overhead to eliminate
  
- [ ] **Deeper prefetch pipeline** - Start address computation 2 groups ahead
  - Modify `emit_compute_interleaved` to prefetch earlier
  - May help hide load latency better
  
- [ ] **Better load/VALU interleaving** - Emit more VALU ops before draining loads
  - Current `drain_loads()` may be too aggressive

### Medium Priority  
- [ ] **depth2_fastpath** - Similar to depth1_fastpath for depth 2 rounds
- [ ] **Reduce flow operations** - 262 flow ops at 1/cycle is a constraint
- [ ] **Lane-clustered gather** - Issue lanes 0-3 across buffers, then 4-7

## TODO: Path to 1300 cycles (237 more cycles needed - BELOW theoretical minimum)
**Requires eliminating ~600 VALU operations**

### Critical (must reduce VALU count)
- [ ] **Multi-round index fusion** - Compute 2+ rounds of index at once
  ```
  # After rounds 0+1: idx = 3 + 2*(val0&1) + (val1&1)
  # This is 3 ops instead of 5 ops over 2 rounds
  ```
  
- [ ] **Skip post-clamp computation** - When idx wraps to 0, subsequent rounds are deterministic
  - Track clamped vectors with a mask
  - Pre-compute or skip hash for clamped lanes
  
- [ ] **Conditional round merging** - For depth 0+1+2, could fuse into single super-round
  - All use preloaded nodes (no gathers needed)
  - Index follows predictable pattern

### Experimental
- [ ] **Speculative hash skipping** - If tree structure is predictable, skip some hash stages
- [ ] **Lane-divergent processing** - Split vectors into clamped/unclamped and process separately
- [ ] **ALU substitution** - Use ALU for some vector-like work if possible
- [ ] **Reduce hash constant broadcasts** - Cache more constants in prologue

## Ideas Still To Do (from earlier research)
### Scheduling / Pipelining
- **Modulo scheduling style search:** use a fixed initiation interval to overlap iterations more systematically (software pipelining concept).
- **Resource-bound II estimate:** compute a rough minimum initiation interval from resource limits (e.g., loads/valu per iteration) and target that II with explicit issue groups.
- **Dependency-bound II check:** identify any loop-carried dependencies (index update -> next gather) that may force II larger than resource bounds; schedule around them.
- **Two-phase pipeline:** prefetch next iteration's gather earlier (or prefetch deeper into future) to smooth load bursts.
- **Deep prefetch tuning:** sweep `prefetch_depth` with II schedules and gather strategies to see if triple-buffering helps.
- **Cross-round pipelining:** overlap the tail of one round with the start of the next when possible.

### Load/Gather Experiments
- **Lane-clustered gather:** issue a subset of lanes across all buffers, then the next subset (e.g., lanes 0..3 for all buffers, then 4..7).
- **Staggered gather per block:** alternate load ordering to reduce burstiness (e.g., A0,A1,B0,B1, ...).
- **Adaptive gather strategy:** choose ordering based on `unroll` or load_interleave.

### Instruction Mix / Dataflow
- **Reduce temporaries:** attempt to reuse temp registers inside hash stages to ease scratch pressure.
- **Bitmask wrap if possible:** if `n_nodes` is power-of-two, use bitmask instead of compare/select (needs validation).
- **Hash stage grouping:** attempt reordering of independent operations to better align with load interleaving (keep correctness).

### Search / Automation
- **Random search overnight:** extend hybrid tuner to thousands of trials (already supported).
- **Heuristic search:** simulated annealing / hill climb on scheduling knobs.
- **Micro-scheduler:** generate alternative VLIW packing orders for the same logical ops to improve slot utilization.

## Overnight Sweep Commands (Recommended)
Random hybrid sweep (5k trials):
```
python tools\kernel_hybrid_tuner.py --mode random --trials 5000 --output overnight_random.csv --gather-strategy by_buffer,round_robin
```
Full grid (longer):
```
python tools\kernel_hybrid_tuner.py --mode grid --unroll 4,5,6,7,8 --load-interleave 1,2,3 --hash-values 0,1,2,3 --block-groups 1,2,3,4,unroll --gather-strategy by_buffer,round_robin --output overnight_grid.csv
```

## References (Scheduling / Software Pipelining)
- Basic instruction scheduling + software pipelining overview (ramp-up/ramp-down, overlap iterations, modulo scheduling):
  https://www.lighterra.com/papers/basicinstructionscheduling/
- TI C7000 optimization guide (initiation interval, resource vs dependency bounds for software pipelining):
  https://software-dl.ti.com/codegen/docs/c7000/optimization_guide/5_understand_opt/compopt_under_pipelining.html
- Modulo scheduling overview (MII/II, prolog/kernel/epilog structure):
  https://lirui-shanghaitech.github.io/2021/03/28/modulo-scheduling/

- Documentation of this problem:
  https://trirpi.github.io/posts/anthropic-performance-takehome/
