---
name: pm-optimize-agent
description: Redesign a Private Machine workflow agent’s model task and evidence, establish a working baseline on its real endpoint, then integrate prompt compilation, replay, debugger inspection and outcome-based optimization. Use when asked to improve a poorly performing PM agent or make another agent optimizable.
---

# Optimize a PM agent

Start with the experience the owner wants for this user and companion. Work backward from a concrete moment when the system could have made a better decision. Build a baseline you would willingly run with optimization turned off. Then give the optimizer meaningful choices within that design.

## 1. Find the first wrong decision

Follow one troublesome turn **and one good control** through the normal workflow. Read the actual ordered messages sent to the model, its answer, rejection and repair turns, host decision, and what the next consumer actually received. For speech, read the words delivered to the user. For actions, inspect the before/after observations. For private cognition, follow the percept, selection or state change far enough to see whether it influenced anything. Distinguish an unavailable observation from evidence that an event did not occur.

Write a short diagnosis with file/symbol and capture references. Who already knew the missing fact? Did selection drop it, did rendering obscure it, did the model misread it, did validation discard useful work, or did a later publisher contradict it? A failure that first appears downstream can have its cause upstream. Use [the audit cases](references/audit-cases.md) to choose a discriminating control. Recheck old findings on the current checkout.

Check whether the requested behavior was possible. Inspect the shard, public
dialogue and thought windows, the most recent body observation at prompt build,
the entity and relationship frame, and the actual image parts on the wire.
Compare the original and corrected memory sources. A missing option in a
selector or a missing grant needs an upstream fix. Keep a small, plausible
mistake distinct from fabricated evidence or an action reported as complete
without support. Preserve intentional character choices.

## 2. Discuss the job before tuning it

Show the owner one real request and the **smallest answer** that would have let its consumer do the right thing. Ask what part actually requires judgment. Inspect every field of the target BaseModel against its reader. For each, identify who can know the value at this point, whether Python already has it, and what behavior would change if it were absent. Try answering the rendered request as a human with access only to the material on screen.

Check feasibility **after fitting**. Count the distinct selectable items still visible and compare them with the minimum the instructions, validator and consumer require. Try the zero- and one-candidate inputs. If a valid nonempty result is impossible, let the host handle that case explicitly before inference. Keep “no eligible choice existed” distinguishable from “the model inspected eligible choices and chose none.”

Propose a concrete before/after contract and a worked example. Choose deliberately among a deterministic operation, plain prose wrapped by the host, a small typed choice among eligible options, several separately validated judgments, or scoped read-only retrieval before the final answer. Add tools or a reasoning stage when they solve an observed information or deliberation problem. Include latency and the authority they would require. Present changes to workflow meaning, memory ownership, or action/publication behavior before implementing them, following the owner's design decisions.

Python should attach known source identities, digests, timestamps, routes and defaults. Show compact local references when the judgment genuinely selects evidence. Validate against what **this call displayed** and resolve back to durable records in the host. Distinguish explicit quiet/wait/no-group decisions from omitted, exhausted or failed work. Keep host-owned eligibility, identity, authorization, deadlines and side effects outside the editable recipe. Preserve the character's expressive choices, including disagreement, uncertainty and silence when warranted.

## 3. Establish the baseline through the real entry point

**Dialogue Story has a permanent owner-defined wire contract.** All real entity utterances belong to the assistant transcript. The user role directs the story with PM's private cognition. This includes the partner's latest question in assistant and the final GWT direction in user. A Story retry keeps the original scene and appends only short private director notes. Follow the [Story-specific integration rule](references/integration.md) when applying the general repair guidance below.

Refactor the owning workflow, its typed consumer and validation together. Keep the concrete request, selected evidence, rendered input, output and commit inspectable in the IDE. Build the whole prompt for a real turn before asking a model to improve a sentence.

- Put the task and stable character frame first. Select time-varying evidence within the authorized snapshot, then order it by in-world event time. Keep the new stimulus clearly identified and last when it is the thing to answer. Preserve speaker, private versus public status, attribution, uncertainty and elapsed time wherever they change meaning. A dated line such as “16:23 Jesse: …” usually needs only one speaker label. Preserve actual tool/message protocol where required.
- Read it straight through. Can someone tell where the conversation begins, what just changed, what choices are legal and why this person would care? Inspect both a sparse scene and a busy one. If the task requires a past outcome, verify the evidence survived fitting. Preserve mandatory inputs and disclose omissions.
- Enable the configured reasoning behavior on the actual model route. Exercise one real malformed response when available. Repair the same task with the rejected assistant answer and concise field-level feedback as the next user turn. Preserve the frozen evidence, record each attempt, and repair only the answer. Follow the configured thinking/effort and repair policy, including any late-repair cutoff. Verify the wire request. Diagnose a repeatedly impossible constraint at its source.
- Run the old and redesigned baselines on matched captures through the real host and configured endpoint. Check a useful result, a plausible empty result, and the costly failure for this agent where applicable. Verify persisted effects and consumer behavior. If the baseline succeeds by suppressing work, or validators repeatedly reject a reasonable human answer, revisit the contract before searching recipes.

## 4. Make it an inspectable optimization target

Use [the integration map](references/integration.md) to map the current role registry, frozen inputs, evaluation and adoption. Start with `start_optimizer.py --home HOME --agents all --inventory`. Read `--help` before choosing the mode and cost controls. Identify what the new workflow must own. Implement the authorized source projection, editable recipe, normal runtime binding, frozen replay, agent-specific scoring, and a debugger path from a real capture to a comparison. Exercise each through the caller the owner will actually use. A YAML file alone does not establish that the agent uses it.

Start with a change whose effect you can predict on a particular prompt: a corrected instruction, a different retrieval mix, or a more legible ordering. Compare the fully rendered calls for the **same input**. Record why a variant that changed source code or a projection identifier changed the text. Then explore combinations within the agent’s declared domains.

## 5. Decide from outcomes and iterate

Freeze the evaluation before searching. Use [the evaluation procedure](references/evaluation.md) for personal decision groups, cross-history research, agent-specific scoring, independent reviewer calibration and adoption. Keep realism and immersion central by evaluating the concrete behavior this agent can influence. A high score can be a reason to inspect a case; a single lucky generation is weak evidence for a new default.

Conclude with the implemented entry point, one readable before/after case, the baseline and candidate scores with denominators, real cost including repairs, failures and disagreements, and the resulting decision. Distinguish a source baseline from a recipe adopted for one ghost/model. When evidence is mixed, name the specific matched case or repeat that would resolve it. Respect the scope of the invocation: an audit can finish at diagnosis; an implementation request continues through live verification when prerequisites are available.
