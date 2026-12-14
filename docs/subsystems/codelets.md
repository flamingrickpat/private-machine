# Codelets

## Summary

Codelets are small unconscious processes of the companion's mind.
Each codelet has one narrow concern, for example boredom, wounded pride, or a joke.
A codelet reads the story and its own view of the current situational model (CSM).
It writes a recommendation for the character and converts it into typed percepts.
The percepts enter the CSM. They do not change the mental state until attention puts them into a workspace shard.

The registry includes concerns such as grief, sexual desire, craftsmanship, envy, and relief.
Each codelet keeps its own activation between cycles.
An LLM selector, pathways, a cooldown, and base-level activation change that activation.
Codelets run in waves, and a later wave sees the CSM after the earlier waves.

After the codelets, the structure builders bind the CSM items, and attention moves them into workspace shards.
See [structures, attention, and the workspace](workspace.md).

Parent: [cognitive pipeline](cognition.md).
Related: [structures, attention, and the workspace](workspace.md), [codelet pathways](codelet-pathways.md), [emotional dynamics](emotional-dynamics.md).

## Where codelets run in the cycle

Agent codelets use scoped memory and mind MCP services.
The `pm-coder` session owns their client connections and transcript.
When transport fails, it reopens the agent context and retains completed tool results.
Unanswered tool calls keep their IDs and an explicit interrupted-outcome receipt.
The model can retry a read; an uncertain write requires reconciliation against actual state.
This recovery does not rerun the whole cognitive cycle or a completed codelet.

A transport-only cleanup error remains in the session's `agent-connection.jsonl`.
It does not replace an already completed model answer.
Cancellation and programming errors still propagate.
The runtime retains the same memory grant through reconnection.

The `codelets` phase runs after `retrieve` and before `structures` and `attention`.

```mermaid
flowchart LR
    T[triage] --> A[appraise] --> R[retrieve] --> K[codelets] --> S[structures] --> N[attention] --> G[goals]
    R -- stimuli, dialogue, memories --> CSM[(CSM)]
    K -- percepts, recommendations, endorsements --> CSM
    CSM --> S
    S -- structures --> N
    N -- items --> W[(workspace shards)]
```

The retrieve phase fills the CSM first ([`enter_retrieval`][workflows.main_cognition.csm_view.enter_retrieval]).
It adds the current stimuli, the last dialogue turns, the memory candidates, the narratives of the self and of the group entities, and the active goals with the endorser `retrieval`.
The codelets phase reads the mental state that the appraise phase accepted.
So an emotion that the current event caused can already activate a codelet.

## Definitions

The definitions are data in `workflows/main_cognition/codelets.yaml`.
[`load_definitions`][workflows.main_cognition.codelet_registry.load_definitions] validates the file into [`CodeletDefinition`][workflows.main_cognition.codelet_registry.CodeletDefinition] models.
An unknown field or a duplicate name stops the cycle.

| Field | Meaning |
| --- | --- |
| `name` | Stable identity. The registry state and the percept records use it. |
| `description` | What the codelet is about. The selector and the signature embedding read it. |
| `families` | The old `CodeletFamily` values. They select the percept types and the state match. |
| `data_aquisation` | The old retrieval list. An agent codelet reads it as its retrieval plan. |
| `prompt` | The instruction of the codelet. |
| `execution` | `chain` or `agent`. An omitted value means `agent` when `MemoryAccessors` is the first family. |
| `stimulus_kinds` | Stimulus kinds that match. An empty list matches every stimulus. |

Texts use the placeholders `{companion_name}` and `{entity_name}`.
No persona name appears in the file.
To add a concern, describe the event that brings it up and whose feeling is at stake.
Put that distinction in the description. The selector sees the descriptions of its candidates.
Put the operation itself in the prompt. A chain receives its instructions, the story, and its selected CSM records.
Only an agent uses the separate retrieval plan.

### The original codelets

| Codelet | Role | Mode |
| --- | --- | --- |
| `AffectiveDeltaSpike` | Sudden shifts in feeling | chain |
| `BlockedGoalFrustration` | Anger at a blocked goal | chain |
| `DisrespectAttribution` | Slights and status threats | chain |
| `SelfWorthSensitivity` | Pride and bruised ego | chain |
| `AbandonmentFearAppraisal` | Rejection fear from relationship history | agent |
| `DivertedAttentionDetector` | Jealousy and loss of attention | chain |
| `BoredomThresholdCross` | Repetition and impatience | chain |
| `AbsurditySampler` | Funny incongruity | chain |
| `HumorousRemarkPlanner` | A concrete joke, tease, or jab | chain |
| `AnalogousEpisodeRecall` | Past episodes of the same dynamic | agent |
| `ToMVignetteSimulator` | What the other character wants or hides | agent |
| `IdentitySpecialNarrative` | The self narrative facet that fits now | agent |

### What the other concerns add

| Situation | What can come to mind |
| --- | --- |
| A friend gets a hard-won opportunity | `VicariousJoy` attends to what the friend won. `SocialComparisonBias` notices whether the companion wanted it too. Both feelings can fit. |
| Someone mentions a dead sibling | `GriefReminder` looks for the loss behind that detail. `CareBenefitVsIntrusionTradeoff` attends to the kind of company the speaker asked for. |
| The companion hurt someone or exposed an insecurity | `ApologyRestitutionPlanner` looks for a repair to the harm. `ShameExposure` follows the wish to hide what someone saw. |
| Someone invites the companion closer | `RomanticAttraction`, `UnreturnedAffection`, and `ClosenessAndSolitude` can produce different private responses to the same invitation. |
| Two adults express sexual interest | `EroticDesire` follows the companion's own appetite. `NegotiatedPowerPlay` addresses chosen roles. `BoundaryConsentCheck` attends to what each person welcomes now. |
| A trusted person shares a quiet evening | `SafetyWarmthAppraisal` notices what becomes easier in their company. `TendernessForDetail` can pick out something dear without prompting a declaration. |
| Two players build together | `SharedWorkRhythm` notices a handoff. `CraftPride` needs a contribution the companion made. `SkillBeliefUpdater` looks for feedback on an actual attempt. |

The character card, history, and present exchange supply the personal details.
A codelet can suggest an impulse that stays private. Its recommendation cannot establish a relationship, grant consent, or confirm a game action.
Stable names let a returning persona retain the activation and cooldown of familiar concerns.
The registry creates a new entry when cognition first scores a new name.

### Prompt policy

Each mechanism gets one point of view. When the story supplies its cue, the prompt asks for the character's private reaction at full strength.
Pleasure at a rival's setback can be petty. Grief can arrive with relief. Attention decides which impressions carry into the workspace.

A codelet can run on a poor match. For example, a partner might ask the companion to take the lead at a soundcheck.
A shared closing instruction lets the codelet return a plain observation when the cue is absent.
The conversion prompt asks for one percept with zero salience and valence in that case.
The cycle still records the run. Its name alone supplies no evidence that the character felt anything.

## Registry state and activation

The cycle state holds the runtime state of every codelet in [`CodeletRegistryState`][pm.records.codelet_records.CodeletRegistryState].
It survives from cycle to cycle. Each [`CodeletRuntimeState`][pm.records.codelet_records.CodeletRuntimeState] holds:

- `activation`: the stored activation. It decays by `CODELET_ACTIVATION_DECAY` in every cycle and returns to 0 after a run.
- `base_activation`: the base-level activation. It rises when a percept of the codelet enters a workspace shard, and it falls slowly in every cycle (LIDA attentional learning).
- `cooldown_ticks`, `last_fired_tick`, `total_runs`, `last_percept_ids`.
- `precursor_ids`: percepts of an upstream pathway codelet. The codelet's CSM view favors them.

[`activation_score`][workflows.main_cognition.codelet_registry.activation_score] ports the old formula:

```text
score = W_ACTIVATION * stored + W_STIMULUS * stimulus + W_STATE * state + W_VECTOR * cosine
        + W_BASE * base - W_RECENCY * recency + W_RANDOM * noise
```

- `stimulus` is 1 when a current stimulus kind fits the codelet.
- `state` is the mean of the family readouts of the mental state ([`family_state_match`][workflows.main_cognition.codelet_registry.family_state_match]).
- `cosine` is the similarity of the signature embedding and the situation embedding. The situation is the last four dialogue turns and the stimuli.
- `recency` is `1 / (1 + ticks since the last run)`.
- During the cooldown the score is multiplied by `CODELET_COOLDOWN_FACTOR`.

The weights are in `pm/constants.py`.
The port fixes three old defects: the old score used the cosine distance, the old recency term penalized codelets that had not run for a long time, and the old state match always returned 0.

## Selection and waves

[`collect`][workflows.main_cognition.phases.codelets.collect] runs these steps:

1. Score every codelet.
2. One selector call rates up to 62 candidates. This includes every concern in the shipped catalog. Each rating adds `CODELET_SELECTOR_WEIGHT * rating` to stored activation. Between two ratings of the same codelet, the applied value can move by at most one third. [`add_rating`][workflows.main_cognition.codelet_registry.add_rating]
   The selector first writes the patterns of the recent story (`CodeletRatings.patterns`), then rates how clearly the trigger of each codelet is present, not how well it fits the mood.
   The prompt also lists the earlier lines of the same speaker that echo the newest line, with their count ([`echoes`][workflows.main_cognition.phases.codelets.echoes]). A line echoes when its embedding cosine with the stimulus is at least `CODELET_ECHO_SIMILARITY`.
   In the A19F step 5 replay, the selector rated `BoredomThresholdCross` 0.1 although Jesse deferred the choice for the fourth time. A repetition across many turns was invisible to a model that read the newest line first.
   The turn record keeps the patterns and the echo ids (`CycleTrace.selector_patterns`, `CycleTrace.echo_ids`).
3. Triage sets the codelet budget of the cycle, from 1 to 12 (`TriageResult.codelet_budget`, default 4).
4. [`wave_sizes`][workflows.main_cognition.codelet_registry.wave_sizes] splits the budget into `CODELET_WAVES` waves. A budget of 4 gives two waves of two.
5. Each wave scores the codelets that did not run yet and runs the best ones in parallel.
6. Integrate the wave's percepts and endorsements, then publish its [pathway boosts](codelet-pathways.md) together. The next wave sees the changed CSM and activation.
7. Leave fresh percepts available to the bounded [structure and attention stages](workspace.md#structures). Capacity pruning for the next cycle follows shard selection.

Model calls run in worker threads (`CODELET_WORKERS`).
Embeddings and every change of the CSM or the registry happen in the phase thread, in run order.

## Prompt frame

Every call of the phase starts with the same three turns of the shared story prefix ([`StoryPrefix`][workflows.main_cognition.story_prefix.StoryPrefix]):

1. The system prompt: an expert story writer who simulates the mind of the character.
2. The story: the character card, then the self shard, then the shard of each current stimulus group, each with its tail, in world-time order. Then the feeling in words and the new stimuli.
3. The acknowledgement of the story.

[`CodeletFrame`][workflows.main_cognition.phases.codelets.CodeletFrame] uses that prefix for every call of the cycle.
Calls share the selected story records. The renderer shows a repeated image once across the story and the codelet's view.
When the view adds an image at the prompt limit, an older image in the story becomes a text description.
The codelets read the shards as the previous cycle left them, with the new tails.
Memories reach a codelet through its CSM view, not through the prefix.
The codelet's CSM view and its instruction come last.
The prefix texts are in `workflows/main_cognition/phases/prompts/story.yaml`. The codelet texts are in `codelets.yaml` beside it.

## Execution modes

### Chain

A `chain` codelet makes two calls, as the old `AgentSimpleCodelet` did:

1. Call 1 returns the recommendation as prose (2 to 4 sentences, third person).
2. Call 2 continues the same conversation. It converts the recommendation into typed percepts. It also names the target shard and the view records that the result is about.
   The target is `self` only for a result about the companion alone. With several characters in the moment, call 2 chooses the one part that the result is most about and writes the percepts about that part only. The attention phase puts a percept only into its target shard, so a percept about two characters would leak one character into the other's decision.

### Agent

A memory search can return no matching record even when the event occurred. A private interpretation can explain the character's fear, yet adds no independent support for the event it describes. For example, a delay can bring back a fear of abandonment. Inferring withdrawal by the partner requires a fresh observation that distinguishes withdrawal from an ordinary pause.

An `agent` codelet opens a pm-coder session through [`CodeletAgent.execute`][workflows.main_cognition.codelet_agent.CodeletAgent.execute].
The session works as follows:

- A `MemoryReadSession` over the frozen grant of the run serves the memory tools through an MCP server bound to `0.0.0.0`.
- A second server on `0.0.0.0` offers `mind_view`, the codelet's CSM view.
- The prompt holds the shared story, the view, the instruction, and the `data_aquisation` list as retrieval plan.
- Every cited id must be a line of the view or a record that the memory tools read.

The session returns the recommendation and its evidence ids.
Call 2 then converts the recommendation into percepts, as in a chain.
The cited memory records enter the CSM with an endorsement from the codelet.

The session runs inside the codelets phase. A separate pm-coder phase was not needed: the Python phase can open a pm-coder session.
Sessions of one run take turns, because they share the in-memory Bash machine of the run.
An invalid answer starts a fresh session, up to `CODELET_AGENT_ATTEMPTS` sessions.
Then the phase raises `ModelFormatError`, and the host retries the whole cycle.

## Output and percepts

Each run returns a [`CodeletOutput`][workflows.main_cognition.schemas.CodeletOutput] with `CODELET_OUTPUT_VARIANTS` variants (now 1).
A [`CodeletVariant`][workflows.main_cognition.schemas.CodeletVariant] holds `recommendation`, `percepts`, `target_shard`, and `about_ids`.

[`sample_percept_types`][workflows.main_cognition.codelet_percepts.sample_percept_types] offers `CODELET_PERCEPT_TYPES` percept types that fit the codelet families.
Each type has one pydantic model in `workflows/main_cognition/codelet_percepts.py`.
[`MODEL_BY_TYPE`][workflows.main_cognition.codelet_percepts.MODEL_BY_TYPE] maps each type explicitly.
The old `model_for_percept` discarded its overrides and matched types by fuzzy names.

Every percept carries `salience`, `valence`, `appraisal_general`, and `appraisal_social`.
An unknown appraisal axis or a value outside its bounds is invalid model output and gets a repair turn.

## Mini-appraisal

For each percept, [`percept_affect`][workflows.main_cognition.affect.percept_affect] copies the current mental state, sets the percept's appraisal axes, and calls `compute_state_delta` with the group entity.
The percept stores the resulting state and the delta on the EMA axes.
The current mental state does not change.
A percept becomes causal only when attention puts it into a workspace shard. Then the commit stores it with `causal=True`, and its delta enters the EMA mental state of the next cycle ([`features_to_history`][pm.records.mental_state.features_to_history]).

The recommendation gets a record of its own.
It stores the mean appraisal state and the summed delta of its percepts, as the old `CodeletOutput` feature did.

## The CSM

Each percept and each recommendation enters the CSM through `SituationalModel.add_or_boost` with the codelet as endorser.
Its activation is [`affect_term`][pm.records.situational_model.affect_term] of its valence and salience under the attention bias of the mental state.
A similar existing item absorbs the new record and gets a boost instead.
Each record that a variant is about gets an endorsement from the codelet.
So content that several codelets pick gains activation and lists several endorsers.

New records have no store id before the commit.
They enter the CSM under pending ids below -1 ([`CycleWork.allocate_pending_id`][workflows.main_cognition.cycle_work.CycleWork.allocate_pending_id]).
The commit stages one `CodeletPercept` record for each of them and replaces the pending ids ([`stage_percepts`][workflows.main_cognition.host.stage_percepts], [`remap_pending`][workflows.main_cognition.host.remap_pending]).

Each codelet sees its own view of the CSM through `SituationalModel.snapshot_for`.
The query is the codelet's signature embedding. The view favors the codelet's precursor percepts.
The view holds at most `CODELET_VIEW_TOKENS` tokens and is rendered in world-time order, with record ids.
Embeddings never appear in a prompt.

## Commit

[`MainCogLoop.publish_output`][workflows.main_cognition.host.MainCogLoop.publish_output] commits in one write batch:

- one `CodeletPercept` record for each percept and each recommendation, with its appraisal vector, its delta vector, its percept type, its story fields, its target shard, and `causal`;
- the `Structure` records of the cycle (see [structures, attention, and the workspace](workspace.md));
- the GWT turn record. Its `trace` ([`CycleTrace`][pm.records.global_workspace.CycleTrace]) holds the codelet runs, the budget, the selector ratings, the pathway boosts, the definitions version and digest, the cost estimate, `percept_ids`, `structure_ids`, and `causal_percept_ids`. The attention scores are in the metadata of each `Structure` record;
- the cycle state with the CSM, the workspace, and the registry state.

The phases use the provisional tick `previous tick + 1`.
The commit replaces it with the real tick in the CSM, the registry, and the workspace items.

## Inspect a real cycle

1. In the prompt logs , search for “act as a selector” to find the candidate names and ratings. For a chain, the next two kinds of calls produce the prose recommendation and convert it into typed percepts.
2. Agent sessions keep their transcripts under `llm-logs/agents/<run>-<codelet>_<attempt>/`.
3. In the checkpoint, read the last cycle state: `csm.items` with endorsers and `codelets.codelets` with the runtime state.
4. Read the `CodeletPercept` records of the tick and the `trace` of the turn record.

For a repeatable comparison, run one scene against two catalogs with the same synthetic Spamuel seed or checkpoint.
This command uses the configured chat and embedding endpoints.

```powershell
.venv/Scripts/python.exe -m tests.live.codelet_scene --config config.yaml --scene grief
```

Use `--catalog` for a candidate file and `--source` for an existing synthetic checkpoint.
Each invocation writes its own checkpoint and `scene.json` under `.runtime/codelet-expansion/scenes/`.
The receipt records the public reply and the main turn as each appears. The turn includes selector ratings, fired names, and percept text.
A missing reply or turn stays empty if the run reaches its 30-minute deadline.
Compare the two times. A public reply committed before the main turn cannot show an effect from that turn's newly committed percepts.

## Failure modes

| Symptom | Cause | Diagnosis |
| --- | --- | --- |
| The cycle stops at the codelets phase | Invalid definitions file | Validate it with `load_definitions`. |
| The cycle retries after a delay | Ten invalid answers of one call, or `CODELET_AGENT_ATTEMPTS` invalid agent sessions | Read the `model-output-rejection` files and the agent traces. |
| `KeyError: 'embed_texts'` | The run has no embedding service | Pass `embeddings` to `build_main_cognition_tools`. |
| An agent codelet raises "need workflow models" | The module has no classification sessions | Pass `workflow_models` to `MainCogLoop`. |
| A codelet never runs | Low score, cooldown, or a small budget | Read `codelets.scores`, `codelets.ratings`, and `runs` in the report. |

## Limits

- The family readouts of the state match are an engineering choice of A19F step 5. Tune them with replays.
- Exact names in the catalog determine which pathway successors are reachable. See [codelet pathways](codelet-pathways.md).
- Agent sessions of one run take turns, so a wave with two agent codelets is slower than a wave of chains.
- Token counts are estimates.
