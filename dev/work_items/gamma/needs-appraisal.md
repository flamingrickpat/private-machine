# Needs appraisal and time apart

15 December 2026 · Starting revision `d998df5e8cfed5870d8d2862efdbb60cb997116e`

**Decision.** Keep the specialist enabled for the next instrumented simulation. Treat its judgments as estimates. The strongest evidence is for distinguishing learning from contact and for a reversible state update. Closeness, creative expression, extra citations and the time per call need attention. There is no evidence yet of a better conversation, better initiative or a week of natural behavior. Use the same accepted inputs for the next emotion comparison before letting emotional effects influence future events.

## From Jesse's message to the next read

At tick 810 Jesse was away from the computer. She asked Spamuel to be her eyes, suggested trees as shelter and left him the choice of what to build. The old call had all that evidence. It proposed +0.30 connection, +0.35 relevance, +0.25 creative expression and +0.20 autonomy. It credited future achievements while the choice was still open. See input #11203, the archived prompt beginning `febb63b4eca4` and state feature #11221. The smallest sufficient judgment was one clear easing of connection pressure. In an isolated real triage and appraisal, Qwen made that judgment. The applied sample was +0.10. The readout moved from 0.50000 to 0.52498. Ordinary appraisal kept its own feeling and relationship evidence.

After delaying the write by an hour and reloading one minute later, connection was 0.52426. The clock followed the request, the retry was idempotent and a competing stale writer was rejected. A reworded completion on the same workflow run and a repeated progress event with the same ID were ineligible. A fresh run reporting the same words was eligible. A different branch inherited the common prefix and could make its own subsequent decisions. The comparison files in `diagnostics/*-ordered.json` pair original wire requests with new calls, attempts and accepted old samples at five ticks.

## How to inspect and change the agent

- [The timeline](../../../workflows/main_cognition/needs_evidence.py) combines world time, last visible speech per speaker, preceding and intervening turns, recent private thoughts, explicit new stimuli, action outcomes, ongoing questions, goals and expectations. [The host](../../../workflows/main_cognition/needs_history.py) captures IDs, revisions and grant fingerprints. Prior reviews appear at their own times. Only four reviews are shown. Older accepted credits still apply. A mixed-frame review passes its scopes on to later reasoning. Unrelated frames cannot supply background.
- [The recipe](../../../workflows/main_cognition/needs_appraisal.yaml) asks what would differ without the new experience. A new wish for company can matter. A paraphrase or passage of time alone carries no new evidence. Meaning still requires judgment. Python can identify known aliases, disallow unauthorized citations and require incoming speech for a connection gain. It cannot recognize every semantic paraphrase, prove the reason entails its direction or sense processor capacity and power through dialogue.
- [The compiler](../../../workflows/main_cognition/needs_agent.py) preserves the packet, wire calls and attempts. [The contract](../../../workflows/main_cognition/needs_contract.py) requires a net direction, strength, new sources and reason per proposed axis. Valid quiet closes the reviewed outcomes. An empty candidate set, exhausted call and oversized required timeline have distinct receipts. No partial answer is applied. [Main appraisal](../../../workflows/main_cognition/phases/appraise.py) merges once before later phases. The [commit](../../../workflows/main_cognition/cycle_commits.py) stores the applied sample, receipt and credited causes. There is no second writer.
- [The study](../../../simulation/studies/needs.py) exposes the mechanism to GEPA and Qwen swarm. Run `uv run --locked --group compiler-study python start_optimizer.py --home HOME --agents needs_appraisal --dry-run` against a home with new compiler captures. [The immediate consumer](../../../simulation/studies/evaluation/needs.py) replays the applied sample and displayed result. In an isolated paired replay both recipes changed connection by +0.10. The shorter one also changed autonomy. Two groups could not justify selection. No search winner was adopted. The debugger's selection, repair history and editable preview were exercised in Chromium. See `inspector/verification.md`.
- Latency is additive in the current main phase. The regular and specialist appraisals use the same frozen inputs and run in sequence. Neither the scheduler nor the emotion equations changed.

## What was measured

All evidence paths below are relative to the local, ignored `.runtime/needs-appraisal/`. The source was the synthetic `mc-1214b-jesse-spamuel-minecraft` primary archive under `.runtime/simulation/runs`. Read the 50 accepted main requests from their manifests. They span about 27 world hours in one relationship. Development used 35 ticks from 810 through 945. The final 15, ticks 948 through 1001, were read after freezing the chosen recipe and scoring rule. One blind reviewer specified required and optional changes, allowed evidence and strength bands before seeing the new answers. A second reading in `adjudication/independent.md` helps interpret disputed cases. The original labels stand. Three seeds repeat the same cases. They give no independent conversation-level replication.

`freeze.json` contains source and label hashes. `cases/manifest.json` identifies the calls. `final/recipe.yaml` is the frozen instruction. `final/*.sqlite` contains compiler and HTTP receipts. Fixed inputs use the archived prestate. Original requests predate the new grant and review fields. The sequential run feeds back its own prior levels and up to four reviews. Both keep all subsequent stimuli fixed. The recorded comparator is the original combined call, with a different context, no reasoning and no per-axis citations. Comparing it with the new system changes more than wording.

### Judgment accuracy

An extra is a proposed axis absent from the label. An opposite direction is counted separately and misses a required direction when mandatory. Optional correct changes receive credit only in the all-proposals column. A valid answer can still make a semantic error.

| Slice and recipe | Required directions found | All matching directions / proposed | Extra | Opposite | Correct quiet / neutral |
|---|---:|---:|---:|---:|---:|
| Development, recorded | 20/51 | 36/97 | 51 | 10 | 0/3 |
| Development, second prompt without reasoning | 30/51 | 54/106 | 46 | 6 | 0/3 |
| Development, second prompt with reasoning | 40/51 | 62/96 | 33 | 1 | 1/3 |
| Development, third prompt | 33/51 | 53/71 | 16 | 2 | 1/3 |
| Development, chosen fourth prompt | 43/51 | 63/86 | 22 | 1 | 2/3 |
| Later, recorded | 9/23 | 17/41 | 19 | 5 | 0/1 |
| Later, seed 7 | 14/23 | 24/34 | 8 | 2 | 0/1 |
| Later, seed 8 | 16/23 | 30/43 | 12 | 1 | 0/1 |
| Later, seed 9 | 18/23 | 30/39 | 9 | 0 | 0/1 |
| Sequential development | 34/51 | 52/77 | 23 | 2 | 3/3 |
| Sequential later cases | 14/23 | 25/31 | 5 | 1 | 0/1 |

For the 45 later fixed trials, all 48 required matches had at least one approved ID. Only **27 of 69 opportunities** also had exclusively approved citations and an accepted strength. Counting optional matches, 84 of 116 proposals had a supported direction, 82 had at least one approved citation, 46 had only approved citations and 35 passed all three checks. Strict source and strength accounting is an additional diagnostic. In particular a multi-turn exchange may support more sources than one annotator chose. See `diagnostics/final-holdout.json`.

| Need | Recorded required | New required, three draws | Matching / proposed, including optional | Same direction or same absence in all draws |
|---|---:|---:|---:|---:|
| Connection | 4/4 | 10/12 | 31/34 | 9/15 |
| Closeness drive | 1/2 | 3/6 | 9/25 | 9/15 |
| Relevance | 2/7 | 17/21 | 17/18 | 10/15 |
| Learning | 0/5 | 12/15 | 17/24 | 9/15 |
| Creative expression | 0/2 | 0/6 | 1/2 | 13/15 |
| Autonomy | 2/3 | 6/9 | 9/13 | 12/15 |

Only **one of 15** later cases received the same full set of axes and directions three times. High agreement on creative expression came largely from omitting it. Data access had no confirmed changes in these cases. No natural sensor evidence was available for energy or processing. A correct absence is weak evidence of detection.

- At 897 the ordinary review could see the interaction. The new proposal separated Jesse's positive feedback from an informative discovery. Which observation taught something remains a judgment.
- At 950 seed 7 explained that Jesse accepted Spamuel's answers and stayed present, then reported that connection pressure rose. A legal citation can accompany the wrong sign. At 952 the annotator saw an ordinary sign-off. All three draws changed something. A second reading allowed more room for affection. At 958 recognizing stagnation and learning from a new method support competing interpretations. No labels were adjusted.
- On 34 compact control cases, one case had no eligible evidence and bypassed inference three times. The 99 eligible draws produced 94 correct direction sets and 93 correct sets including strength. The regular controls accounted for 82/87 and hypothetical power and processor observations for 12/12. All 33 strict neutral trials stayed quiet. One call required repair. A refusal produced an extra autonomy change once, an invitation missed connection three times and a stalled learning case was missed once.
- A new private wish for company counted in all three trials. One paraphrase or twenty produced zero further changes in six trials. Five minutes versus a day of silence alone also produced none. Ordinary return relieved connection alone and a warm reunion addressed both needs in all three draws apiece. The simple controls are easier than the archived mixed cases.

### Integration and provenance after freezing the comparison

Live requests now carry structured grants for active questions, read-only context and recent reviews, and stricter source attribution. Uninformative acknowledgments, repeated progress event IDs and reworded terminal receipts have specific handling. Task reply purposes cannot establish learning. Private thoughts can reveal a wish for contact. Connection relief requires actual incoming speech. The estimate can miss nonverbal contact. These safeguards cannot be fully exercised by the old packets. The frozen instruction and labels were retained. All 80 fixed answers passed current validation against their original packets.

The four fresh grant probes at 817, 825, 842 and 897 used three draws each. Twelve usable calls, zero repairs, 24/33 required directions and 22/33 with an accepted source. Across all proposals 19/30 passed direction, strength and all citations. For the comparable seed the grounded figure fell from 10/11 to 6/11. This supports stronger source checks. It does not show improved judgment on the live projection. The subsequent frame isolation and delayed commit checks used saved judgments. See `integration/granted/aggregate.json`, `integration/recheck.log` and `integration/aliases-001022.log`.

### Reversibility and the clock

[The limiter](../../../workflows/main_cognition/needs_math.py) reads the same causal sample clock as [PM's EMA](../../../pm/records/mental_state.py). It maps small, clear and major to 0.10, 0.20 and 0.50 before gain. Easing pressure adds supply and subtracts closeness drive. No compensating movement is fabricated. Further motion tapers past half of the deviation limit. Contradictory evidence can still move the level back. No coefficient was retuned.

- All ten reference checkpoints passed through both the isolated and production calculations within 0.005. The normalization refactor reproduced 216 comparison cases. With 300 distinct successes five minutes apart and then 20 reversals, learning went from 0.801 to 0.763 under the existing rule and from 0.846 to 0.418 with the limiter. Closeness went from 0.603 to 0.526 and from 0.840 to 0.185 respectively. A burst of 2,000 unrelated samples after 100 increases ended at 0.993 versus 0.827.
- Three controlled weeks at 5, 30 and 120 minute cadence covered 2,436 updates plus a same-time test. The envelope permits long plateaus. Distinct gains every five minutes kept connection near the ceiling for 9,955 of 10,080 minutes. A day, three days and a week of rest reduced 0.846 to 0.701, 0.553 and 0.503. A satisfied companion drifting toward neutral does not establish loneliness. See `math/reference.json`, `math/week.json` and the per-cadence CSVs.
- Before any substitution the original replay matched 50 accepted samples and all nine displayed needs exactly. Each of 1,225 earlier appraisal references in subsequent histories was matched by identity and time. The comparison replaces only those needs contributions in place. Unrelated samples and archival commit times are preserved. In live PM the appraisal now stores the request world time, even under a delayed write. Archive results retain the old collection schedule.
- For seed 7 with fixed inputs, 49 of 120 proposals were reduced. Only 27 applied samples differed, 23 connection and four learning. The 22 reduced closeness proposals were already absorbed by the existing field bound. Peak absolute connection deviation fell from 1.836 to 1.345. The two samples above the target limit fell to zero. Connection ended at 0.821 versus 0.789, learning at 0.758 versus 0.751. Recorded learning remained at 0.500.

### Feedback over 50 cycles

All 50 sequential inputs carried the independently reconstructed prestate. Of 23 later required changes, 14 had the right direction, 13 had at least one approved ID and eight also had exclusively approved sources and an accepted strength. It found all seven required relevance changes, three of five learning changes and neither of the two closeness nor creative changes. These are one draw per tick. The decline from 43 to 34 development matches may reflect feedback, sampling variability or both. This single pass cannot separate those effects.

| Final level | Recorded | Fixed judgments with limiter | Sequential judgments with limiter |
|---|---:|---:|---:|
| Connection | 0.812 | 0.789 | 0.781 |
| Closeness drive | 0.666 | 0.001 | 0.017 |
| Relevance | 0.668 | 0.723 | 0.730 |
| Learning | 0.500 | 0.751 | 0.759 |
| Creative expression | 0.524 | 0.527 | 0.574 |
| Autonomy | 0.568 | 0.643 | 0.613 |

The recorded appraiser raised closeness drive in 41 of 50 cases and lowered it twice. The sequential drive peaked at **0.036**. Removing the limiter while holding the new answers fixed left the drive unchanged. The risk has shifted to missing genuine desire. Avoid calibrating loneliness against either extreme. On the sequential answers the limiter changed 23 stored contributions. Final connection fell from 0.826 to 0.781, learning from 0.771 to 0.759. The single sequential data-access change was unsupported. The archive offers no validation of access loss, power or processing.

An independent scalar calculation checked 4,500 levels across five tracks with maximum error 3.34 × 10⁻¹⁶ or less. See `trajectory/comparison/independent_check.json`. The [emotion input helper](../../../.runtime/needs-appraisal/emotion_inputs.py) reproduced all 21 emotion changes on all 50 requests with each of the two limited tracks. This verifies 1,050 exact emotion values per track before the emotion agent starts changing the formulas.

### A structurally impossible citation and its separate retest

An audit of the blind labels against the frozen grant found one impossible required reference. At 983 the annotator attributed the desire for company to the delivered exchange identified by #14869. The purpose record alone could support choice, creativity or learning. Its actual utterance #14873 was context only. A model could read the wish without being allowed to cite it. All three fixed attempts missed that increase, then all three recognized relief at Jesse's response #14922 at 987. The frozen denominators and judgments remain unchanged.

On live grants the actual delivered words can now reveal a newly recognized wish for company. A purpose or pending delivery does not grant that authority. Own words alone cannot fulfill the wish or authorize a relationship change. In the first targeted check, overly suggestive labeling credited three of three repetitions and two of three jokes. The revised wording left repetitions, jokes, solitary enjoyment and route descriptions alone across 12 draws. A new wish and the isolated original utterance each triggered three times. These short probes informed the change and are development examples.

The follow-up on the two full requests was much harder. The host rebuilt the grant from the original visible membership. It excluded 31 other records below each frontier and retained the archived state history including two and three additional zero samples respectively. The first rendering allowed the wish once in three trials. Stating the only permitted axis beside each eligible utterance made the wish selectable and produced three increases from #14873 in three trials. All three required a repair. At 987 all three found contact and none recognized closeness relief. Altogether the six calls needed four repairs for invalid citations. The original packets lack accepted needs reviews. Follow-up data are in `spoken-explicit/`, `integration/spoken_frame-*.log` and `spoken3/`. These are known failure cases inspected after confirmation. No original score was increased.

### Runtime and cost

The full sequential pass took 33.8 minutes for 50 calls. Median 24.8 s, p95 121.6 s, maximum 215.4 s. All 50 eventually produced usable judgments. Four calls needed five extra attempts in total. At tick 1000 a length limit and an invalid citation preceded the accepted third answer. This is a material source of delay for a main cycle. The reported cost of this pass was about $0.104. One response lacked a price.

The [paired follow-up](../../../.runtime/needs-appraisal/paired_return.py) carried the actual new wish judgment and its resulting state from tick 983 into 987 for each seed. The rest of the events and earlier historical samples stayed fixed. All three now recognized relief and cited #14922. In two cases it was the only citation. Two calls needed one repair each. The prior review and numerical state changed together. Three repeats of one known exchange cannot establish a general effect or identify which input mattered. See `paired-return/results.json`. This is the most useful pair to repeat with a fresh conversation, especially a case where the partner responds warmly without actually offering company.

Across development variants, confirmation, controls, sequential runs, debugger, isolated workflow, and the post-freeze diagnostics, reported charges were about **$0.61**. Two responses lacked prices. See `cost.json` and `audit.json`. This excludes the original simulation. All new paid trials used synthetic material.

### Diagnostics and reproduction

OpenRouter served `qwen/qwen4-35b-a3b` through the synthetic simulation profile. The fixed candidate used low reasoning effort, a 12,288 token completion limit and request seeds 7, 8 and 9 on the final slice. The chosen recipe's 80 fixed calls all completed, with seven rejections before repair. Four cited an ineligible event. One provider failure, one length limit and one malformed response accounted for the other three. Median call duration was 19.26 s, 95th percentile 72.77 s and maximum 112.66 s. With parallel fixed replay, first request through last response spanned 477 s and reported $0.151. The reasoning comparison used the second prompt on development. Median latency rose from 2.91 to 22.27 s. Reasoning reduced extra attempts from 12 to five. Performance of the fourth prompt without reasoning was not measured.

The 33 focused engineering tests passed, including frame isolation, branch inheritance, stale writes, repair, the consumer and the optimizer. The adjacent 64-test set had the same seven codelet registry errors as its unmodified 47-test baseline. A separate set containing affect tests had the same five assertion failures before and after the change. The before/after comparison found no new Pyright, Ruff or readability issues on the files checked. The comparison still has existing findings. Strict documentation build and local browser checks passed. See `local_checks.log`, `math/unit*.log`, `inspector/verification.md` and `docs-final.log`.

Run from the repository root in PowerShell. These commands read the existing receipts and original synthetic archive. They do not call a model.

```powershell
$lab = '.runtime/needs-appraisal'
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONUTF8 = '1'
.venv/Scripts/python -B -u "$lab/confirm.py"
.venv/Scripts/python -B "$lab/math/normalizer_compare.py"
.venv/Scripts/python -B "$lab/math/reference.py"
.venv/Scripts/python -B "$lab/math/week.py"
uv run --offline --no-project --with playwright python -B "$lab/trajectory/browser_check.py"
```

Open `trajectory/comparison/index.html`. Select a need and tick to inspect signed proposals, capped proposals, stored changes, before and after levels, deviation and evidence. `rows.csv` supplies the exact inputs for the next comparison. The `sequential_current` track takes the judgments conditioned on the limited trajectory and reuses them with the current rule. Its judgments were never regenerated from that alternative state.

The original input extractor was `cases.py`. Keep the frozen cases and labels intact. To generate **new paid trials** on this same synthetic data with the current implementation, use fresh directories. The OpenRouter configuration and private receipts stay local.

```powershell
.venv/Scripts/python -B -u "$lab/replay.py" fresh-fixed final
.venv/Scripts/python -B -u "$lab/replay.py" fresh-controls controls
.venv/Scripts/python -B -u "$lab/sequential.py" fresh-sequential 1001
```

The [next handoff](../../../.runtime/needs-appraisal/REQUIREMENTS-EMOTIONS.md) preserves the original requirements and adds the loneliness and time-apart cases. Keep emotional calculations separate so an emotion cannot act as a second credit for its own cause.
