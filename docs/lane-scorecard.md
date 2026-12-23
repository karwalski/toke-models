# Epic 128 — The lane scorecard

**Story:** 128.15 · **Status:** DEFINED, no rows · **Date:** 2026-12-23
**Protocol:** `docs/training-reset-128.md` (128.1, pre-registered 2026-09-19), 
`protocol_sha 22dabcf7975a09179f236d1588fc0a004d3ce8d625c9a39536bb763450b583f2`
(`python3 scripts/protocol_sha.py --check` compares the two)
**Cost harness:** `toke-eval/scripts/cost_of_pass.py`, methodology
`toke-eval/docs/cost-of-pass.md` (131.55)
**Decides from it:** the 128.9 ADR (on hold, 140.1)

This is the one scorecard every Epic 128 lane is scored on, at every stage gate. It fixes,
before any lane has a result: the columns, what each one means, its unit, the script that
measures it, its confidence interval, which gate needs which columns, and how the floor
verdict is computed. It holds **no result**. §9 is where rows go, and it is empty.

The scorecard adds no rule of its own. Where it restates the protocol, the protocol wins.
Where the protocol leaves something open (a seed, a unit, which round cap a cost figure
uses), this document closes it and says so, and the closing is pre-registered with the rest.

---

## 1. The lock rule

The protocol's lock rule (§0) applies here unchanged. From the moment the first row is
recorded in §9:

- §3–§7 cannot change. A clarification goes in the amendment log (§10) with a date and a
  reason. **No threshold, margin, seed or CI procedure can be amended at all.**
- Rows are **append-only**. A row is never edited or deleted. A row found wrong is
  followed by a new row that names the one it supersedes and says why; both stay.

## 2. Lanes, and which are on hold under Epic 140

Since 2026-12-23 the workspace holds all model training, tokenizer work and training-data
authoring for Claude agents until owner decision 140.2 (`AGENTS.md` §11, story 140.1). The
scorecard and its harnesses are eval work and stay in scope. A lane that needs a trained
model gets rows only when the owner supplies that model.

| Lane | Story | What it varies | Status (2026-12-23) | Who produces its rows |
|---|---|---|---|---|
| **A** — no training | 128.10 | nothing: frontier model + syntax card v2 + the 131.52 grammar mask | planned; **not on hold** | Runnable without training. Waits on BENCH-128 (128.1a, blocked), the 131.52 artefacts (in progress) and a named frontier model with a dated price table (D7, open) |
| **B** — RLVR / execution feedback | 128.11 | training objective | **ON HOLD (140.1)** | the owner |
| **C** — tokenizer alternatives | 128.12 | tokenizer | **ON HOLD (140.1)** | the owner |
| **D** — byte-level / tokenizer-free | 128.13 | generation architecture | **ON HOLD (140.1)** | the owner |
| **E** — continued pretraining and adapters | 128.14 | base, method | **ON HOLD (140.1)** | the owner |
| Pipeline (frontier reasons, toke model writes) | 128.7 | pipeline shape | planned; the harness and the frontier side are in scope, the toke-writer model is the owner's | scored once a writer model exists |

Two rows named in the 128.15 row are no longer lanes: 128.5 (fine-tune) was merged into
128.11 and 128.14, and 128.6 (from scratch) into 128.12 and 128.13, by 128.23 (owner
decision §4.7, recorded 2026-11-09). They get no rows of their own.

The cost harness's four arms (131.55) map onto this table as follows: `toke+frontier+cd`
**is** Lane A; `toke+own-model` is whichever trained lane is being scored (held); the two
Python arms are not lanes and appear only in F4 (§7.3).

## 3. Identity columns

Every row carries all of these. A row missing one is not a result (§8).

| Column | Meaning | Source |
|---|---|---|
| `lane` | A–E or `pipeline` | §2 |
| `gate` | G0–G6 | §6 |
| `date` | date the run finished, `YYYY-MM-DD` | runner |
| `protocol_sha` | sha256 of `docs/training-reset-128.md` with derived-fact values removed (protocol §5.2), so a count sync does not move it | `python3 scripts/protocol_sha.py --check` |
| `scorecard_sha` | sha256 of this file as of the run | the file |
| `bench_sha` | `bench_sha256` of the frozen BENCH-128 | `toke-eval/benchmark/bench128/manifest.json` |
| `tkc_bin_sha`, `tkc_version` | the pinned compiler | `tkc_pin.py` |
| `card_sha`, `catalogue_sha` | syntax card v2 and pattern catalogue | 128.2 pack |
| `prompt_tier` | must be `b` (full card v2 with Patterns) for a headline row | protocol §9.1 |
| `tokenizer_manifest_sha` | per tokenizer lane in M4 | TEMSpec §3.2 |
| `model`, `weights_sha` | model id and version; weights sha for a local model, vendor version string for an API model | runner |
| `decoding` | T, n, greedy or not, `max_new_tokens`, mask on/off | protocol §6.0 |
| `scoring_sha` | git sha of the scoring code (toke-eval) | runner |
| `price_table_sha`, `price_as_of` | the 131.55 price table | cost report |
| `energy_table_sha` | the 131.55 energy table, or `none` | cost report |
| `bootstrap` | `10000, percentile, paired by task_id, seed 128` | §5 |
| `per_task_csv` | path of the published per-task CSV | TEMSpec §5.3 |
| `cost_csv` | path of the 131.55 per-task cost CSV | cost report |

## 4. Metric columns

N is the number of BENCH-128 tasks scored, which is the whole frozen set: a row on a
subset is invalid (protocol §7.2.4). Proportions are reported to three decimals with the
count beside them (`0.000 (k/N)`).

### 4.1 Correctness

| Column | Definition | Unit | Measured by | CI |
|---|---|---|---|---|
| `M1` compile Pass@1 | mean over tasks of `compile`, per protocol §6.1 (pinned `tkc --check` exits 0 and the binary exists, 30 s timeout) | proportion | the toke-eval scoring harness | §5, lane's own; plus paired difference vs Lane A |
| `M2` functional Pass@1 | mean over tasks of `functional`, per protocol §6.2 (compiles, and every case passes on execution in the fixed sandbox; all-or-nothing) | proportion | same | §5, lane's own; plus **paired difference vs Lane A**, which the floor uses |
| `M2_S1`, `M2_S2` | M2 on each stratum of BENCH-128 | proportion | same | §5, per stratum |
| `M2_T02` | M2 at T = 0.2, n = 1 (secondary, protocol K2) | proportion | same | §5 |
| `M3` Pass@k | k = 1, 5, 10 from n = 10 at T = 0.8, unbiased estimator, `toke-eval/scripts/pass_at_k.py` only | proportion | same | none: diagnostic only, never in place of M2 |
| `fail_kinds` | counts of compile error, timeout, crash, non-zero exit, wrong answer | count | same | none |

### 4.2 Tokens and bytes

| Column | Definition | Unit | Measured by | CI |
|---|---|---|---|---|
| `M4_<lane>` | Σ tokens over **all** attempts, failed ones and every repair round included, ÷ tasks solved (protocol §6.4), one column per tokenizer lane | tokens per solved task | the 131.50 counter (`toke/scripts/patterns/count_tokens.py --lanes`) with pinned artefacts | §5, ratio estimator |
| `bytes_per_solved` | the same on raw bytes | bytes per solved task | same | §5 |

The tokenizer lanes are those of protocol §6.4. Their state under Epic 140:

| Lane | Column state |
|---|---|
| `byte256` (raw bytes) | measured; no tokenizer involved |
| `cl100k`, `o200k`, `qwen25coder` | measured with the published tokenizers |
| `proxy8k`, `v03` | counted with the existing pinned artefacts only; no new tokenizer is trained or curated for this |
| byte-level patch count (BLT-style) | **ON HOLD (131.50, 140.1)**: it needs a trained patcher. Recorded as `held` |
| superword (SuperBPE-class) | **ON HOLD (131.50, 140.1)**: it needs a trained tokenizer. Recorded as `held` |

Every M4 number names its lane. No row compares a toke-trained tokenizer's count with a
non-toke one (TEMSpec §6.2); each column is compared only with the same column of Lane A.

### 4.3 Cost and energy

| Column | Definition | Unit | Measured by | CI |
|---|---|---|---|---|
| `M5` cost per solved task | Cost-of-Pass: money for every round of every chain ÷ chains solved, input priced cache-aware, at round cap 0 (one shot) | price-table currency per solved task | `toke-eval/scripts/cost_of_pass.py`, `cost_per_solved` at `round_cap 0` | the harness's paired percentile CI; plus the ratio CI vs Lane A, which the floor uses |
| `M5_loop` | the same at round cap 3 | same | same, `round_cap 3` | same |
| `M5_amortised` | M5 with training cost spread over the declared task volume, beside M5, never instead of it; trained lanes only | same | same, `cost_per_solved_amortised` | same |
| `declared_task_volume` | the volume M5_amortised assumes | tasks | the lane's amortisation table | none |
| `energy_per_solved` | estimated Wh per solved task, with the method of every factor | Wh per solved task, **estimated** | same, `energy_wh_per_solved_estimated` | the bootstrap covers task sampling only, not the uncertainty of the factors; the row says so |

M5 uses round cap 0 so that it matches M2, which is one-shot: the protocol forbids folding
repair gains into the G4 number (§8.1, G5), and the cost of the loop is the loop's column.
The harness reports both caps on every run.

### 4.4 Repair loop, constrained decoding, terseness

| Column | Definition | Unit | Measured by | CI |
|---|---|---|---|---|
| `M6` solved@0..3 | proportion solved at or before round r, r = 0..3, under the loop of protocol §6.6 (diagnostics, own output and failing inputs visible; expected outputs never) | proportion ×4 | the repair-loop harness (`toke-eval/scripts/repair_loop_harness.py`) | §5, each round |
| `M6_gain` | solved@r − solved@(r−1), r = 1..3 | proportion | derived | §5, paired within the lane |
| `M7` first-shot validity | proportion of raw samples that parse with zero diagnostics, **with and without** the 131.52 grammar mask | proportion ×2 | the 131.52 benchmark | §5 |
| `M7_mask_build` | mask construction time | ms | the 131.52 benchmark | median and p99, no CI |
| `M7_token_overhead` | added decoding time per token with the mask | µs per token | the 131.52 benchmark | median and p99, no CI |
| `M8_min_bytes` | `tkc --min` size of **correct** solutions only | bytes, median and p99 | pinned `tkc --min` | §5 on the median |
| `M8_lint` | pattern-lint violations per correct solution, gross and net of exemptions (131.10) | violations per solution | pattern lint | §5 |
| `M8_canonical` | proportion of correct solutions in the catalogue's canonical form | proportion | catalogue checker | §5 |
| `M8_pair` | `(M2, median M8_min_bytes)` reported together | pair | derived | the two CIs above |

M7 is reported both ways by every lane, Lane A included, so the mask never silently
favours one lane (protocol §6.7, §9.3). The same holds for the `.tkc.md` reasoning channel
(131.53) and for T = 0 vs T = 0.2.

## 5. Confidence intervals

One procedure for every CI on the scorecard, from protocol §5.4 and TEMSpec §5.2:

- **Bootstrap over tasks, 10,000 resamples, percentile method, paired by `task_id`, seed
  128.** The protocol fixes the first four; this scorecard fixes the seed (128, the
  protocol's own carve seed) so that a CI can be reproduced exactly. It is recorded in
  every row.
- **Paired** means one resample of task indices is used for the lane and for Lane A at
  once, so a difference or a ratio is computed within each resample.
- A proportion's CI resamples the per-task 0/1 outcomes. A per-solved-task quantity (M4,
  M5, energy) resamples tasks and recomputes `Σ numerator ÷ Σ solved`; a resample with no
  solved task is infinite, so an upper bound can be `inf`.
- 95% intervals throughout: the 2.5th and 97.5th percentiles.
- Every headline figure is reported with its CI and its N, pooled and per stratum. A lane
  that wins pooled and loses on a stratum has that written in its row.

## 6. Stage checkpoints

From protocol §8.1. Every lane is scored at every gate. Rows at G1–G3 record progress;
only G4 decides advancement.

| Gate | When | Required columns | Rule |
|---|---|---|---|
| **G0** Readiness | before any lane starts | Lane A: the full row (§3, §4) | No lane starts before Lane A's G0 row is recorded (128.17). BENCH-128 frozen and `check_bench_disjoint.py` all-PASS |
| **G1** Inputs | after the lane's data, prompt and tokenizer prep, before training compute | full row from the lane's untrained starting model | shows a lane already behind on its inputs |
| **G2** Early | about 25% of planned steps | full row | **early stop:** if the 95% CI upper bound of `M2(L)` is below the point `M2(A)`, verdict `STOPPED` |
| **G3** Mid | about 50% | full row | a fall in M2 since G2 is explained in the row |
| **G4** Final | end of training | full row | the floor verdict (§7) |
| **G5** Loop | G4 model + ≤3-round repair loop | M6, M6_gain, M5_loop, M2 at each round | reported apart from G4; repair gains never enter the G4 row |
| **G6** Constrained | G4 model + grammar mask | M7 with and without, mask cost | reported apart from G4 |

Lane A is scored at G0 and again at G4, and at any gate where its model, prompt pack or
grammar artefacts changed (protocol §7.2). When Lane A is re-scored, every lane that has a
G4 row is compared again with the new Lane A row before any advancement decision.

BENCH-128 is touched at most once per lane per gate, and every touch is written to
`bench128_access.jsonl` (protocol §8.3). Iteration uses BENCH-128-DEV, which never
appears here.

## 7. The verdicts

### 7.1 Floor verdict (every row of a trained lane)

Computed mechanically, against the Lane A row of the same gate and the same `bench_sha`,
with the paired CIs of §5:

```
a = (M2(L) − M2(A) ≥ 0.05) and (lower bound of the paired CI of M2(L) − M2(A) > 0)
b = (M5(L) ≤ M5(A))        and (upper bound of the ratio CI of M5(L) / M5(A) < 1)

if gate == G2 and upper bound of CI(M2(L)) < M2(A):   STOPPED
elif a and b:                                          CLEARS
elif a:                                                CORRECT-BUT-COSTLY
elif b:                                                CHEAP-BUT-NOT-BETTER
else:                                                  BELOW
```

This is protocol §7.1 written as code; the 5pp margin is the protocol's and cannot be
amended. At G1–G3 the verdict is recorded as provisional (`CLEARS (provisional, G3)`); at
G4 it decides. Only `CLEARS` advances. Every verdict is published.

### 7.2 Programme outcome (after every lane's G4 row)

Read off the G4 rows by protocol §7.3: **NO-TRAIN** if no trained lane clears; **PARTIAL**
if exactly one cheap lane (128.11 or 128.14) clears; **AMBIGUOUS** if a lane clears (a)
only because of one stratum, which then gets exactly one pre-seeded replication;
**LANE A WINS OUTRIGHT** if Lane A beats every trained lane on both axes. The outcome is
written as its own dated line under §9, and 128.9 is written from it.

### 7.3 F4 (four arms, 131.55)

From the same cost report as Lane A's row: the ratio of `toke+frontier+cd` (Lane A) to
`python+frontier+tcd` cost per solved task, at round cap 3, with its paired CI. toke beats
Python with type-constrained decoding iff the upper bound is below 1; otherwise F4 fires
(`positioning-2026-09.md` §8, owner decision D7). It is recorded on Lane A's G4 row as
`F4: <ratio> [<lo>, <hi>] <verdict>`. The two Python arms are not lanes and get no rows.

## 8. When a row is not a result

A row is invalid, and recorded as invalid rather than dropped, if any of these hold:

- an identity column of §3 is missing, or its `bench_sha` differs from the frozen value;
- it was scored on a subset of BENCH-128, at a different temperature, with a different pass
  definition or with a best-of-N sample in a Pass@1 column (protocol §7.2);
- the repair loop saw an expected output (the cost harness voids such a run);
- the prompt tier is not `b`;
- its Lane A comparison is against a Lane A row from another gate or another `bench_sha`;
- an M4 column has no tokenizer lane, or an energy figure has no method;
- the per-task CSV is not published.

## 9. Rows

No rows. No lane has been scored. Each row is added as one block in this form, newest
last:

```
### <lane> · <gate> · <date>
identity: protocol_sha=… scorecard_sha=… bench_sha=… tkc_bin_sha=… tkc_version=…
          card_sha=… catalogue_sha=… prompt_tier=b model=… weights_sha=…
          decoding=… scoring_sha=… price_table_sha=… price_as_of=… energy_table_sha=…
          bootstrap="10000, percentile, paired by task_id, seed 128"
          per_task_csv=… cost_csv=…
M1  0.000 (k/N) [lo, hi]   Δ vs A [lo, hi]
M2  0.000 (k/N) [lo, hi]   Δ vs A [lo, hi]   S1 … S2 …   T0.2 …
M3  k=1 … k=5 … k=10 …     fail_kinds …
M4  byte256 … cl100k … o200k … qwen25coder … proxy8k … v03 … patch held superword held
M5  … [lo, hi]   ratio vs A … [lo, hi]   loop … amortised … (volume …)
energy … Wh/solved, estimated (method …)
M6  solved@0..3 … gain …
M7  with … without … mask_build … ms token_overhead … µs
M8  min_bytes p50 … p99 …  lint gross … net …  canonical …
verdict: CLEARS | CORRECT-BUT-COSTLY | CHEAP-BUT-NOT-BETTER | BELOW | STOPPED [provisional]
notes: stratum disagreements, M2 falls, supersessions
```

## 10. Amendment log

Append-only. Thresholds, margins, the seed and the CI procedure cannot be amended.

| Date | Amendment | Reason |
|---|---|---|
| 2026-12-23 | Defined (128.15). | Initial. |
| 2026-12-24 | The three closings (seed, §5; M5 round cap, §4.3; price table location, §3) are now also in the protocol's own amendment log, §13 (128.37). | So both documents say the same thing before G0. Nothing here changes. |
| 2026-12-24 | `protocol_sha` (§3) is computed by `scripts/protocol_sha.py`, which ignores derived-fact values, and the header states that sha instead of a plain file hash (128.38). | A count sync in the protocol moved the plain hash with no change to any rule. |
