# Skeb Jev cascade — SLA analysis

Generated: 2026-12-07T14:20:17

All Stage 1 numbers come from the GPU1 benchmark in `reports/gpu1_bench_raw.json`. Stage 2 numbers come from `reports/gpu0_stage2_report.json` (measured on GPU0: 12 posts per arm, direct API and lean Hermes CLI).
Production-scale figures in section 3 are projections, and every one of them is labelled.

## 0. Measured inputs

| quantity | value | source |
|---|---|---|
| Stage 1 model | Qwen4-35B-A3B, Strata, IQ2_XXS, GPU1 16GB | benchmark |
| prefix | 33379 pinned tokens (30k context) | benchmark |
| cached hop (median) | 969.7 ms | measured |
| hops per post (avg) | 5.80 | measured |
| Stage 1 per item | **5.62 s** | derived: hop × hops |
| ai_tampering guard hop | 0.97 s | same cached prefix, +1 hop |
| jp_law_violation guard hop (P0) | 0.97 s | same cached prefix, +1 hop |
| Stage 1 dispatch per item | 7.56 s | derived (tree + 2 guards) |
| strict-violation precision | 1.000 | measured (FP rate 0.000) |
| strict-violation recall | 0.588 | measured |
| GPU1 VRAM peak | 13454 MiB | measured |
| Stage 2 per item | **13.5 s** | measured — GPU0, 12 posts, sequential, direct API max_tokens=512 |
| Stage 2 wall clock, 12 posts | 185.6 s direct / 1073.1 s Hermes | measured |
| Stage 2 decode rate | 26.2 tok/s direct / 25.1 tok/s Hermes | measured |
| Stage 2 quality | 12/12 ok, 3/3 direct / 12/12 ok, 3/3 Hermes | rubric |
| Hermes-vs-direct gap | **5.78x** wall clock over 12 posts | measured |

The 5.78x gap is not per-token cost: both arms run the same model on the same engine and decode within noise of each other (25.1 vs 26.2 tok/s). The lean CLI sets no `max_tokens`, so it emits ~7x the tokens, and it carries a ~4x larger prompt (agent system prompt + SOUL). Stage 2 in production is the **direct** call with `max_tokens=512`: 13.5 s per post at 3/3 rubric, 12/12 ok. The Hermes arm is kept as the auditable alternative, not the throughput path.

The 100% strict-violation precision is the number the cascade is built on: a Stage 1 flag is trustworthy, so a flag may interrupt. The 0.59 recall is why Stage 2 and the always-on guard exist at all — Stage 1 is a filter, not a verdict.

## 1. 20% escalation workload

120 posts, 20% escalation → 24 Stage 2 reviews.

| path | cost |
|---|---|
| Stage 1, all 120 posts | 120 × 7.56 s = **907.6 s** |
| Stage 2, 24 escalations | 24 × 13.5 s = **323.4 s** |
| worst case, Stage 2 serialised behind Stage 1 | 1231.0 s — 31.0 s over the 1200 s budget |
| realistic pipeline, Stage 2 overlaps Stage 1 | **793.3 s** (last verdict, simulated) |

If Stage 1 and Stage 2 had to share one worker, Stage 2 could only afford **12.2 s per item** (24 reviews inside the remaining 292 s) before the 20% workload broke the SLA on its own. The measured 13.5 s is above that serial ceiling and still fits because the two stages run on separate GPUs - which is exactly why the deployment is two GPUs, not one queue.

Queue simulation at this load (Stage 2 = 13.5 s/item):

| policy | escalations served | last verdict | violations on time | max violation latency |
|---|---|---|---|---|
| FIFO | 24 | 793.3 s | 100% | 18.0 s |
| 4-tier | 24 | 793.3 s | 100% | 14.0 s |

At the measured 13.5 s per review the 24 escalations cost **323.4 s (5.4 min)** of reviewer time - down from the 720.0 s the earlier 30 s estimate implied. The reviewer has a second GPU to itself, so that time interleaves with Stage 1 instead of queueing behind it.

In the pipelined simulation the batch's last verdict lands at 793.3 s, 406.7 s inside the 1200 s window, and the idle reviewer still runs 96 of 96 Priority 3 clean-post audits in the gaps. That is the budget P3 was designed to spend: it only ever drains when P0/P1/P2 are empty.

At 20% escalation the workload fits either way; the policies differ in *when* a violation is seen, not in whether it is seen. That changes in section 2.

## 2. 120-item / 20-minute SLA, 2% violations: FIFO vs 4-tier interrupt

Assumptions: 120 posts arriving over 907.6 s; 2% violations (2–3 posts), 10% borderline holds; one Stage 2 reviewer; a review already in service is never pre-empted; 200 Monte-Carlo arrival orders per row (a single seed is meaningless at a 2% rate).

Fail-closed accounting: a violation actioned after the horizon is a miss (nothing is silently cleared), and a borderline post left unread is held for a human. Borderline posts carry no ground truth, so they are counted as review load and excluded from the accuracy denominator.

| Stage 2 s/item | FIFO recall (mean / worst) | 4-tier recall (mean / worst) | FIFO p95 max latency | 4-tier p95 max latency |
|---|---|---|---|---|
| 13.5 | 1.000 / 1.000 | 1.000 / 1.000 | 22.6 s | 20.6 s |
| 26.9 | 1.000 / 1.000 | 1.000 / 1.000 | 76.2 s | 48.4 s |
| 40.4 | 1.000 / 1.000 | 1.000 / 1.000 | 179.9 s | 77.7 s |
| 53.9 | 1.000 / 1.000 | 1.000 / 1.000 | 333.4 s | 105.7 s |
| 67.4 | 0.975 / 0.500 | 1.000 / 1.000 | 509.7 s | 133.8 s |

Single-order example at the measured Stage 2 cost (13.5 s/item, seed 7):

| policy | violations | on time | max latency | borderline reviewed | last verdict |
|---|---|---|---|---|---|
| FIFO | 2 | 2 | 13.5 s | 12 | 793.3 s |
| 4-tier | 2 | 2 | 13.5 s | 12 | 793.3 s |

Reading the table: while Stage 2 keeps up, the two policies are equivalent and the queue is pure insurance. Once Stage 2 service time grows past roughly a third of the window, FIFO starts serving a violation *behind* borderline holds that arrived earlier, and its recall falls off a cliff while the interrupt policy stays at 100%. The interrupt costs nothing when the system is idle — that is the whole design: Priority 2 only drains in idle time.

## 3. Scaling: V100 16GB ×2 PoC → Mac Pro 512GB ×2 production

Measured PoC (this repository's benchmark):

| item | PoC value |
|---|---|
| GPU | 2 × Tesla V100-SXM2-16GB, PCIe |
| Stage 1 footprint | 13454 MiB VRAM peak on GPU1 |
| decode | 57.5 tok/s |
| prefill (cold) | 88.4 tok/s |
| Stage 1 throughput | ≈ 476 posts/hour at 30k prefix |

The PoC is memory-bound, not compute-bound: the 35B model is IQ2_XXS and its experts stream over PCIe (measured expert-cache hit ~79% in the engine log), which is why prefill is 88 tok/s on a V100 that could do far better.

Projection (labelled: *projection*, not measured) — Mac Pro 512GB unified memory ×2, Qwen4-35B Q8/BF16 + Vision as the front, DeepSeek as the back:

| assumption | PoC | Projection |
|---|---|---|
| weights residency | IQ2_XXS + PCIe expert streaming | Q8 ≈ 35–40 GB or BF16 ≈ 70 GB fully resident |
| memory bandwidth | 900 GB/s HBM2 + PCIe stream | ~1.6 TB/s unified, no stream |
| expert cache misses | frequent (PCIe) | none |
| 30k-token prefix | 33.4k pinned tokens, 970 ms/hop | same token count, no stream stall |
| hop cost | 970 ms | 120–250 ms (5–8× on prefill, projection) |
| Stage 1 per post | 5.6 s | 0.8–1.5 s (projection) |
| Stage 1 capacity | ≈ 550 posts/hour | 2,400–4,500 posts/hour per box (projection) |

Why the split stays the same at production scale: the front model only has to answer one yes/no question per hop with a reused prefix, and precision (not recall) is what makes a flag usable. Moving the front to Q8/BF16 removes the quantisation noise that costs recall today, and the always-on tampering guard inherits the same prefix, so it stays a one-hop cost. The back model (DeepSeek) only sees the 2–20% of posts that escalate, which is what keeps the 20-minute SLA reachable at 10× the volume.

Caveat: unified memory is shared with the OS and the vision tower; budget the KV cache (fp16) for the 30k prefix before assuming the full 512 GB is available to weights.

## 4. Fail-closed behaviour

- Missing logprobs on the guard hop: retry once on the same prefix, then treat as p=0.5 (borderline) and escalate with `degraded_confidence=true`. A post that cannot be scored is never silently cleared.
- Both guards run after the main tree on every post, including posts the tree pruned clean, and can only add a tag and an escalation — they never clear a main-tree flag. The P0 legal gate is dispatched before every other tier.
- A P0 legal hit is never downgraded to a policy warning: it ends in Stage 2 plus human legal review.
- Clean posts are not dropped. They wait at P3 and are audited left-to-right only while P0/P1/P2 are empty and the spare budget pays for the confirm pass.
- At the SLA horizon, unread posts are held, not dropped: a late violation is still a miss for SLA accounting, but it is never reported as clean.

## 5. Limits

- Thresholds 0.35/0.65 are uncalibrated defaults; the accuracy figures are end-to-end behaviour of one sample, not a calibrated operating point.
- The 2% violation rate is an assumption for the SLA model, not a measurement.
- Stage 2 is modelled as a single reviewer; two reviewers shift every curve right by roughly 2×.
- Production numbers are projections from measured bandwidth behaviour and are not benchmark results.

## 6. Priority 0 legal gate and Priority 3 clean audit

`jp_law_violation_check` adds one cached hop to every post and is served at P0, before P1/P2. A P0 hit adds no Stage 2 service time of its own; its worst-case wait is one in-service review (the current review is not interrupted mid-answer).

`P3` clean posts are not dropped. The table below runs the same queue simulation at four escalation loads, with the measured 13.5 s per required review and a 2.0 s confirm pass, one reviewer, 120 posts arriving over the Stage 1 window.

| escalation load | escalations | last verdict | clean posts | clean audits run | coverage |
|---|---|---|---|---|---|
| 2% | 2 | 793.3 s | 118 | 118 | 100% |
| 5% | 6 | 793.3 s | 114 | 114 | 100% |
| 10% | 12 | 793.3 s | 108 | 108 | 100% |
| 20% | 24 | 793.3 s | 96 | 96 | 100% |

The honest reading: at the measured Stage 2 cost, 20% escalation still leaves the reviewer idle for most of the window, and P3 uses that idle time for clean-post confirm passes. Only the pathological accounting - one worker serving Stage 1 and Stage 2 serially - runs over the horizon (1231.0 s), and that is not the deployment: Stage 1 and Stage 2 are separate GPUs. P3 audits are still the first thing to disappear when the load rises, by design. When Stage 2 is fast or the escalation rate is low, the idle audit recovers latent false negatives that a drop policy would lose silently.

