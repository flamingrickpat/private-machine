# K019. Runtime checks before the long simulation

12 December 2026. Starting revision `25e9f6d2`. The two Friday histories are synthetic development evidence. No changes were made to optimization or deployment settings. No new simulation started.

## What changed

- [Appraisal](../../../workflows/main_cognition/phases/appraisal_repair.py) retains the first structured judgment and validates its measurements. The [prompt](../../../workflows/main_cognition/phases/prompts/appraise.yaml) identifies each scale and separates signed changes from levels. The model can correct only recognized, out-of-range levels. Unknown names have no safe destination and are logged and omitted. Invalid JSON or an unusable structure can still require a fresh sample. All attempts share the phase's original budget.
- [Private thought history](../../../workflows/inner_thought/host.py) reads the progress accepted on each operation's receipt. Its original assertion is retained for diagnosis. Later operations cannot turn an earlier stall into progress.
- [Ordinary interaction](../../../workflows/interaction/steps.py) preserves the inhibited proposal when reconsideration ends in silence. [Route validation](../../../workflows/main_cognition/schemas.py) keeps tool starts out of dialogue workflows, including starts through self-management. Workers retain their public and private result paths. The validator cannot determine whether every otherwise legal reply was intended.
- [Abandonment appraisal](../../../workflows/main_cognition/codelets.yaml) allows intense private fear and requires fresh evidence for attributing withdrawal to the partner. The [memory instruction](../../../workflows/main_cognition/resources/codelet_agent.md) distinguishes an unsuccessful search from proof that something never happened.

## Evidence

The December 11 text and Minecraft databases held 78 initial appraisals and 111 repair calls. In 102 of those repair requests the validator reported a nonnegative minimum. Of the 51 committed appraisal records, 40 followed repairs and eight of those reversed the sign of goal congruence. Record 12356 in text and 11970 in Minecraft illustrate the risk. That observation alone cannot identify the correct emotional interpretation.

The offline check read all 189 original responses. Of 78 first judgments, 14 were valid, two had only unknown names and 62 needed numeric corrections. In 55 of those 62, the final archived response contained all missing levels. Applying just those levels kept the other scores, evidence, feeling and reasons intact. Seven archived answers had omitted at least one requested correction. These are mechanical checks on earlier samples.

A first Qwen probe exhausted its repair budget trying to translate an unknown key. The diagnostic batch stopped at its request limit. The final implementation drops unsupported names and only requests known dimensions. Rechecking three synthetic cases gave three valid appraisals on the first attempt. Two separate corrections of earlier bad measurements succeeded in one request each and retained the original judgment. Three isolated codelet prompt checks used the actual prompt renderer with supplied evidence. A walk and a meeting stayed factual. An explicit departure prompted a strong emotional reaction. None of these probes estimates a general success rate.

Across all probes the configured OpenRouter Qwen model made 28 priced requests, totaling USD 0.01394. Local receipts are under `.runtime/k019/`. A further attempt stopped before sending at the diagnostic request limit. No live memory tools or pm-coder session ran in the codelet checks.

In the private loop, 16 of 17 claims of new evidence had reused supplied records. The corrected view agreed with all 47 archived step receipts and four activity windows. Minecraft receipt 11209 and text receipt 11315 distinguish a repeated source from a genuinely new one. The quiet revision check retained one inhibition and zero actions after a memory save and reopen. A private wait alongside a requested reply produced only the requested dispatch in the routing check.

## Verification limits

The focused run passed 53 checks across appraisal, graph readers, routing, codelet definitions and rendering, move review, consumer boundaries and speech. The wider 64-test selection still had five failures and seven errors in legacy affect and codelet fixtures. The same twelve reproduced with the original workflow and test files from `25e9f6d2`. The baseline graph-reader test also had an obsolete import, now fixed. Another interaction fixture could not connect to its local embedding service on port 8081. The repository type check retained the eight baseline errors.

No full user-facing delivery, sustained multi-character run, live Minecraft session or complete cognitive replay was attempted. The next simulation should check appraisal repair frequency, stall counts, decisions to remain quiet and the language the partner actually receives.
