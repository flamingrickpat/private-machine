# Emotional dynamics

## Summary

Emotional dynamics turn accepted appraisals and elapsed time into a bounded mental state.
The state changes attention, codelet scheduling, regulation, and the feelings that prompts read.
Decision D27 sets the model: the mental state comes from `compute_state_delta` and an EMA baseline over feature deltas.
The old generation (`ghost_codelets.py`, `_compute_mental_state`) is the reference design.

Parent: [Cognition](cognition.md).
Entry: [`workflows.main_cognition.phases.appraise.update_affect`][].
Math: [`pm.records.mental_state.compute_mental_state`][].
Committer: [`workflows.main_cognition.host.MainCogLoop.publish_output`][].

## Place in the system

The appraise phase of the cycle runs after triage.
The ordinary appraisal answers with appraisal axes, optional emotion changes and an expectation error.
The [needs specialist](#what-changed-for-the-companion) supplies the needs part of the same sample.
When the expectation check of the same phase rated open expectations, their summed valence impact replaces the expectation error, and their fear impact adds to the fear delta ([decisions, routing, and expectations](decisions-and-routing.md)).
[`workflows.main_cognition.phases.appraise.update_affect`][] then computes the affect of the cycle.
It sets `CycleState.mental_state` and returns an
[`AppraisalAffect`][workflows.main_cognition.schemas.AppraisalAffect].
Later phases read the feelings in words and the regulation mode.
At commit, [`workflows.main_cognition.cycle_commits.apply_appraisal`][] writes the appraisal `Feature`.
The Feature carries the appraisal state and the delta.
The next cycle reads that delta from the store as part of its history.

## Input → change → output

| Input | Change | Output |
| --- | --- | --- |
| Causal feature history | EMA readout at the cycle time | Current readout (base of the appraisal) |
| Appraisal axes | `compute_state_delta` derives core affect, emotions, relationship, and expression | Appraisal state |
| Explicit emotion and need deltas | Add to the derived values, inside the field bounds | Appraisal state |
| Expectation error | Moves valence, and joy or sadness | Appraisal state |
| Appraisal state minus current readout | New sample in the history | Delta on the appraisal Feature |
| History with the new sample | EMA readout up to the cycle time | `CycleState.mental_state` |
| `PersonaConfig.personality_profile` | Stable traits of the state | Personality-dependent expression and attention bias |

## What changed for the companion?

Imagine asking someone a question on their way to work. A few hours later the companion
remembers the question, wishes they were here and wonders what they will say.
The wish can be new. The question is still open. An informative reply can satisfy learning
and bring welcome contact in the same moment. Remembering that reply later supplies context.

### Evidence and time

The [host captures earlier reviews and source identities][workflows.main_cognition.needs_history.capture_history]
from the current branch. The [timeline][workflows.main_cognition.needs_evidence.build_packet] combines
the dialogue and private thought windows, the moves since the previous accepted review, current goals,
pending expectations and active or paused questions. The independently claimed stimulus batch
can include events outside the interval of those moves. A message can even appear as background
before the main cycle claims it. Each eligible line carries its own NEW label.

The [specialist][workflows.main_cognition.needs_agent.assess_needs] considers what would have been
different without those new experiences. A continuing concern can still be important even when it
warrants no further change. A new private realization can reveal a wish for closeness.
Reviewing a prediction can reveal such a wish even when the outcome remains unknown.
For that review to change learning pressure, its recorded conclusion must resolve a
prediction against cited observations. Other kinds of insight, such as noticing repeated
thoughts, can still support learning directly.
Only ordinary appraisal can supply evidence about a relationship.
Time alone lets earlier fulfillment fade. Silence alone supplies no evidence of rejection.

The [history fit][workflows.main_cognition.needs_agent.fit_needs_history] measures the compiled prompt against
its input budget. When necessary it drops whole background entries before sacrificing the chance to judge a
new event. Every eligible line keeps its source. If those lines alone exceed the budget the receipt records
the overflow. A proposed move can explain a purpose. Only delivery or independent evidence can establish an outcome.

### One judgment and one commit

The [answer][workflows.main_cognition.needs_contract.NeedsAnswer] can contain up to one net change
per need. It identifies sources and reports how strongly unmet pressure rose or eased.
The [citation check][workflows.main_cognition.needs_contract.validate_answer] tests whether each
cause was eligible for that axis. Whether a new private thought really adds understanding still
requires judgment. A corrected understanding can have a new cause even when the subject is familiar.

The [limiter][workflows.main_cognition.needs_math.limit_needs] converts easing pressure into a
positive change on the eight supplies and a negative one on the closeness drive. It reads the
distance of the running level from its moving baseline using the [same clock][pm.records.mental_state.ema_deviations]
as the normalizer. Past half the allowed distance it tapers further motion toward the limit.
Contrary evidence can still move the state back. This keeps years of small successes from
making a later setback almost invisible. The host can report missing sensors. Sleepy dialogue
alone tells us nothing about available computing power.

The [merge][workflows.main_cognition.phases.appraise.apply_needs] applies both judgments to the
same prestate. Codelets, experience, goals and decisions share the resulting cycle state.
The accepted appraisal feature stores the [review][workflows.main_cognition.needs_contract.NeedsReview],
including considered causes, credited axes, signed amounts actually applied and before/after levels.
An empty judgment closes the considered outcomes. An exhausted model, an oversized required packet
and a lack of eligible evidence have separate statuses. None grants credit. A stale cycle leaves
no new credits. A branch inherits its accepted prefix. The sample keeps the request's world time
even when the host commits it later, so the next read uses the elapsed time since appraisal.
The [debugger](timeline.md) retains the compiled request and attempts for inspection.

## What reaches attention and experience

[Codelet competition][workflows.main_cognition.codelet_registry.family_state_pressure] uses the mean unmet
demand across sensed supplies. An urgent shortage, the closeness drive or boredom can dominate that mean.
An unmeasured resource at its neutral starting level cannot set a permanent floor on the pressure.

The [experience opening][workflows.main_cognition.phases.experience.seed_phrases] can use a transient emotion
or a freshly supported want. A recent rise can make a feeling stand out. Its wording still follows the actual
intensity. Stable trust belongs to the relationship context and cannot win each opening by sheer magnitude.
An experience for an individual shard can omit a cue when its evidence concerns a different situation.

## The affect step

[`workflows.main_cognition.phases.appraise.update_affect`][] runs these steps:

1. Compute the half-life.
   [`pm.records.mental_state.reference_half_life_seconds`][] returns
   `MENTAL_STATE_REFERENCE_MINUTES * 60` seconds.
   The old `ghost_codelets.cognitive_cycle` scaled this time frame by `|1 - ego_strength|`.
   That scaling is off, because nothing changes ego strength yet.
2. Compute the current readout.
   [`pm.records.mental_state.compute_mental_state`][] reads the EMA state of the history at the cycle time.
   [`pm.records.mental_state.compute_relationship_state`][] adds the relationship toward the partner.
3. [`workflows.main_cognition.affect.appraise_state`][] copies the current readout and sets the appraisal axes.
   [`pm.records.mental_state.compute_state_delta`][] derives core affect, emotions, expression, and the relationship toward the partner.
   The explicit deltas and the expectation error then add to the derived values.
   The delta is the appraisal state minus that copy: the step from the current readout to the appraised state.
4. Add the delta as a new sample at the cycle time.
   The EMA readout of the extended history becomes the cycle mental state.
5. [`pm.records.mental_state.derive_expression`][] sets the expression readouts from that state.

The partner is the entity of the primary stimulus group.
A self group or a workflow group has no partner, so a world event cannot change a relationship.

## What makes a feeling change?

### Learning and curiosity

Imagine finally hearing the answer to an old question. The answer can satisfy a need
and still open up an interesting line of thought. The [calculation][pm.records.mental_state.compute_state_delta]
reads the learning supply from **before** the event. The specialist's change takes effect
in the same accepted sample and influences the next appraisal.

- A discovery supplies novelty. A familiar topic can also contain a salient gap,
  measured as `salience × max(0, 1 − 2 × certainty)`.
- The stronger cue sets the opportunity. Threat attenuates it. Perceived control and
  the existing dopamine term modulate the response.
- Learning supply scales that response by `1.5 − learning_growth`. The gain is one at
  neutral supply and ranges from 0.5 to 1.5. The same gain applies once to a positive
  explicit correction for interest the cues missed. Loss of interest keeps its signed size.

An unfilled need alone supplies no discovery. An expression refresh or prompt render
cannot apply the gain again. The resulting curiosity enters the existing emotion
history, attention calculation and codelet competition.

### Surprise, danger and positive feelings

Imagine hearing a new detail about a familiar routine. It can be interesting
without violating an expectation. [Appraisal][pm.records.mental_state.compute_state_delta]
computes the automatic surprise response as `novelty² × (1 − pattern_fit)`.
A missing fit measurement contributes no discount. At novelty 0.4 and fit 0.9,
the response is 0.016. At novelty 0.9 and fit 0.1, it is 0.729. These values
precede explicit corrections, per-event limits and normalization. A model
can also cite a distinct expectation that broke and supply an explicit correction.

The same unexpected event can be frightening or playful. Physical exposure
contributes fear in proportion to threat, lack of control and activation.
The stronger of this route and the existing low-dominance route counts once.
Threat dampens automatic playfulness, which also needs some control or a
benign violation. A sudden loss of oxygen can therefore evoke fear on its own.

Goal progress still supplies joy. Lower activation reduces its strength.
Personal control and the other party's share of responsibility limit pride.
Warmth together with emotional openness can support tenderness even when
no task advanced. Threat, negative valence and high activation weaken this
route. The automatic tenderness signal gives equal weight to this response
and contentment. Either can contribute alone. Neither can establish romance.

### Company, attraction and excitement

The [needs readout][pm.records.mental_state.StateNeeds] measures pressure for company as
`max(closeness_need, 1 − 2 × connection)`. It has no separate history. A wish for company
can persist while the companion feels well connected. A shortage of contact can also
arise without a specific wish. The stronger signal competes for one place in the
needs sentence. At the current threshold, connection below 0.4 or closeness drive
above 0.2 qualifies. Silence lets positive connection approach 0.5 from above.

An observed partner message can support trust, affection or emotional openness.
For romantic affection, the [appraisal][workflows.main_cognition.affect.appraise_state]
requires a separate signed `romantic_interest` level and a newly observed, cited
message from that partner. The level describes the companion's feelings. Omitting
it preserves the previous appraisal. An explicit zero can express a return to neutral.
Attraction says nothing about the other person's wishes.

Intimate excitement and relief are brief responses. Only ordinary appraisal can
report a fresh one. Relief calls for a specific tension that lifted. At least one
citation must refer to a current stimulus or a move or utterance in the interval.
The host checks membership. Understanding what happened still depends on the judge.
On such a review, half the previous intensity carries over and half the signed
response is added within bounds. An omitted response lets the feeling subside.
Without that evidence, elapsed time can still let it fade. Mini-appraisals cannot
renew either feeling. A prior attraction, general safety and the wish for company
are insufficient to establish a new response.

These rules apply to new judgments. Existing saved vectors still contribute at
their original times. Changing a formula does not reinterpret an old checkpoint.

## The EMA readout

[`pm.records.mental_state.ema_baselined_normalize`][] computes the readout for each axis:

- The EMA sums core affect, emotions, needs, and the relationship (`EMA_STATE_MODELS`). The other axes read their field defaults.
- Each sample adds its delta to `level`.
- `ema` follows `level` with the half-life. Before each sample it moves by `alpha = 1 - 2 ** (-dt / half_life)`.
- An emotion with zero as both its minimum and its resting value can subside to zero.
  If a decrease would carry `level` below `ema`, the level stops at that moving baseline.
  Otherwise several interpretations of one moment could cancel the response to a later event,
  even after the feeling disappeared. Signed inhibition, core affect, relationships and needs
  still track changes in both directions. A private percept that omits novelty leaves
  surprise alone. An explicit zero means the event felt familiar.
- `dev = level - ema` after each sample is one deviation sample.
- A last catch-up step moves `ema` from the newest sample to the cycle time.
  So a feeling fades while no new feature arrives.
- `scale = max(std(dev), 1.4826 * MAD(dev), MENTAL_STATE_SIGMA_FLOOR)`.
- `z = tanh(MENTAL_STATE_TANH_GAIN * dev_now / (2 * scale))`.
- The readout is the field default at `z = 0`. It moves toward the upper bound for `z > 0` and toward the lower bound for `z < 0`.

[`pm.records.mental_state.features_to_history`][] makes the history.
Only causal features count, because only they entered the story.
A feature without a delta also counts, because its deviation sample changes the scale.
When both a codelet recommendation and a constituent enter the workspace, the
recommendation already carries the sum. The history reader keeps the constituent's
timestamp with a zero delta. If only the constituent entered, its own delta counts.
The stored audit vectors remain intact.
[`pm.records.mental_state.compute_relationship_state`][] reads only the samples of one entity.
A sample concerns an entity when the Feature names it in `entity_id` or in the relationship slot of its appraisal vector.

## Alpha failsafe clamps (temporary)

!!! danger "ALPHA RUN ONLY. Fix properly later."
    These clamps are temporary failsafes for the first owner run with the real persona.
    They hide the symptom, not the cause.
    In the A19F review run, one stimulus moved core valence from +0.78 to -1.0 in one tick.
    The real fix is a tuned affect design: sigma floor, gain, half-life, and appraisal calibration.
    After that fix, delete the `ALPHA_*` block in `pm/constants.py` and every use of it.

- `ALPHA_MAX_STIMULUS_DELTA` (1/3): one record moves one axis by a third at most.
  The appraise phase stores the clamped delta.
  The EMA reader also clamps old stored deltas and codelet percept deltas ([`pm.records.mental_state.alpha_clamp_delta`][]).
- `ALPHA_MAX_STATE_STEP` (1/3): each axis of core affect, emotions (boredom too), and needs moves a third at most from the state of the last cycle ([`pm.records.mental_state.alpha_limit_state_step`][]).
  The relationship is limited only when the partner stays the same.
  The limit acts on the readout only, so a lasting change still arrives over some cycles.
- `MENTAL_STATE_SIGMA_FLOOR` is 0.5. With minimum scale, a deviation of 0.5 reads as about 0.245 of the distance from the default to the upper bound.

## Departures from the old code

- The delta is the step from the current readout to the appraised state. The raw level can grow beyond the displayed range. Only the deviation from its moving baseline affects the readout.
- The EMA sums only the parts that an appraisal changes. Old features carry deltas on appraisal axes and cognition from the replaced A07 projection. Summed, they put ego strength at 1.0 and so the half-life at 1 second. In the old generation these axes never had deltas, so they read their baseline.
- The old EMA moved after the new delta. After a gap of several half-lives a new event then read as no change. The port moves the EMA first, so a new event always shows.
- The readout uses each field's default. A supply returns to 0.5 and the closeness drive returns to zero.
- The old global state kept only the features of entity 2, which was written into the code. The port uses all causal features for the global state and filters by entity only for the relationship.
- The ego-strength time frame is off. The current readout and the cycle state both use the 24-hour half-life.
- The old code read no time after the newest feature. The port adds the catch-up step to the cycle time, so the time between cycles has an effect.
- The relationship entity id is an identifier, not an axis. The delta keeps 0 in its slot, so ids never add up.
- No appraisal axis derives resentment, jealousy, or boredom. `compute_state_delta` keeps their current values, so only an explicit delta changes them.

## Regulation, behavior, and attention

[`workflows.main_cognition.affect.regulation_mode`][] returns one mode:

- `reactive`: the appraised bodily threat or aversive pressure is high, or fear or anger in the accepted state is high. Game danger preempts slow regulation.
- `reflective`: sadness, or the pull to go quiet (`disengage_silence`), is high.
- `blended`: no strong pressure.

The thresholds are in `pm/constants.py`.
The threat axes come from the appraisal state, because the EMA does not sum appraisal axes.

[`workflows.main_cognition.affect.describe_mental_state`][] writes the accepted state as short story text.
It names the strongest emotions, the mood, the relationship toward the partner, the strongest urge to act (from `StateExpressionExt`), where attention drifts (from [`pm.records.mental_state.compute_attention_bias`][]), and the pressing needs.
It uses words, not numbers.
The shared story carries the accepted feeling once for goals and decisions.
The private thought frame reads the last accepted feeling with its age as background.
It supplies no new evidence about the partner. The appraisal Feature metadata
(`affect_summary`) and action request also retain the text.
The public speech context computes the same text from the newest accepted cycle state.

The codelets phase reads the typed state directly.
[`family_state_match`][workflows.main_cognition.codelet_registry.family_state_match] matches it to the codelet families, and [`percept_affect`][workflows.main_cognition.affect.percept_affect] mini-appraises each codelet percept.
Percepts can affect the next readout after entering the workspace. See [codelets](codelets.md#mini-appraisal).

## State and side effects

The phase computes in memory and writes no store.
[`workflows.main_cognition.host.MainCogLoop.publish_output`][] stages the appraisal Feature and the cycle state in one batch.
A failure before the commit leaves the accepted state unchanged.
The appraisal Feature is causal. The next cycle therefore reads its delta in the history.

## Traps

Ordinary appraisal retains valid fields when a measurement fails validation.
The needs appraiser repairs its own answer against the same frozen timeline.
Changing an earlier judgment in memory would break the link between the committed sample and its sources.

The scale is the spread of the past deviations. With a short or quiet history the scale is small, so one change reads close to the axis bound.
A deviation of two scales reads as about 0.46 of the distance to the bound.

An empty appraisal produces no fresh excitement, relief or learning opportunity.
Resentment, jealousy, boredom and the needs keep their raw level until an explicit delta changes them.
Their readout still fades with time, because the EMA baseline catches up.

A level that stays the same for several half-lives reads as the default.
The readout shows change against the recent mood, not the absolute level.

`FullMentalState.to_list` holds no personality and no universal expression channel.
Copy a `FullMentalState` as a model, not through its vector.

## Go deeper

Read [accepted cognition state](cognition-state.md) for the commit boundary.
Read [`workflows.main_cognition.affect`][] and [`pm.records.mental_state`][] for the exact functions.
