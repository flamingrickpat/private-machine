# Situational guidance

## Purpose

A meaningful action depends on the current situation, not only the latest words.
A partner can receive a message without being able or willing to answer it.
An earlier action can already satisfy the purpose of another proposed message.
The character needs this context when it chooses any action, including private activity or waiting.

Parent: [cognitive pipeline](cognition.md).
Related: [entity context](entity-context.md), [public dialogue](public-dialogue.md), and [decisions and routing](decisions-and-routing.md).

## One projection of accepted evidence

[`workflows.public_speech.situational_guidance.SituationalGuidance`][] is a read-only view of the memory store.
It contains the runtime world time, configured capabilities, relevant partner evidence, active intentions, and recent selected actions.
Each source retains its record ID, revision, attribution, world time, and scope.
The projection does not create a second memory store or an availability flag.

The character card supplies identity and character traits.
Configured capabilities describe what the character can actually do.
Partner narratives and beliefs remain interpretations.
The persistent entity-context owner supplies accepted claims with their attribution, uncertainty, applicability, and compact projection.
When a selected entity receipt already presents a claim in the cognitive story, the situation
summary can omit its duplicate. The decision depends on which evidence fits the rendered
prompt. Merely having a receipt in memory does not make its contents visible.
Legacy narratives remain labeled context rather than a competing authority for current entity state.
Actual public dialogue remains attributed interaction evidence.
An action's selected purpose remains distinct from a committed utterance and its delivery.
Delivery does not prove that the partner read the message.

## Data and execution

[`build_situational_guidance`][workflows.public_speech.situational_guidance.build_situational_guidance] reads an existing snapshot without retrieval or model calls.
The caller selects the partner and supplies runtime world time.
Entity-group decisions receive that entity's context.
Self and workflow decisions use the configured user under the existing action-target convention.
This convention does not introduce a fixed human-only interpretation of availability.

| Boundary | Information passed |
| --- | --- |
| Accepted records to projection | Attributed sources, revisions, scope, and selected purposes |
| Projection to action selection | Current partner evidence, intentions, and previous moves |
| Projection to public speech | Frozen situation sources with publication dependencies |
| Action execution to records | Actual results and delivery lifecycle |

[`workflows.main_cognition.story_prefix.StoryPrefix`][] includes the projection in the shared story context.
This path reaches decision calls even though those calls do not use the separate grounding turn.
Public dialogue freezes a fresh projection with its reply context.
The story renderer and the shared public-context renderer use the same guidance renderer.
Entity workspace items also present this compact accepted view instead of the full receipt history.

The projection itself runs synchronously and performs no inference.
The surrounding main-cognition and public-dialogue workflows retain their own execution and acceptance boundaries.
The [ordinary interaction](ordinary-interaction.md) workflow consumes this guidance alongside the main and speech paths.
Entity-context runtime integration remains under verification.

## Reasoning about the partner

The prompt asks the model to infer the partner's ability to receive and respond from available evidence.
It distinguishes presence, activity, interruptibility, and willingness.
An attributed statement can support an inference without proving it.
Silence or elapsed time does not prove a replacement state.
A wake timer provides an occasion to reconsider, not an observation of the partner.

For example, a person can announce sleep after the companion already said goodnight.
The next timer presents that evidence and the previous move to action selection.
The character can then wait, think privately, or choose a justified interaction.
A new incoming message supplies new evidence and can change that choice.
The same reasoning applies to an AI peer that disconnects or a game character occupied elsewhere.

There is no separate dialogue-eligibility agent or conversational permission layer.
The evidence informs the character's existing choice mechanism.
It does not impose a mandatory silence rule or a standard agreeable personality.

## Inspection and limits

The frozen cycle request and public context retain the typed projection.
Rendered prompts show source IDs and revisions beside the original text.
Public context includes these sources in its existing publication dependencies.
Entity context also carries its frozen query and projected meaning fingerprint.
Acceptance checks relevant meaning and original sources rather than treating every new receipt as a change of situation.
Current validation also requires refresh after a captured review or applicability boundary.
The owner can compare the supplied evidence, selected purpose, generated speech, and actual delivery.

The recent-evidence window contains eight dialogue lines, four context sources, eight intentions, and four recent actions.
An important earlier statement can fall outside that window.
The separate entity projection retains accepted persistent claims within its caller-supplied token budget.
It reports omitted claims and preserves observer, reality, and frame boundaries.
Time can make an estimate uncertain; it cannot establish an unobserved replacement state.
These mechanisms do not establish completed deliberate ToM or sustained character quality.

## Source map

- [`SituationalGuidance`][workflows.public_speech.situational_guidance.SituationalGuidance] defines the boundary contract.
- [`build_situational_guidance`][workflows.public_speech.situational_guidance.build_situational_guidance] selects accepted evidence.
- [`render_situational_guidance`][workflows.public_speech.situational_guidance.render_situational_guidance] renders evidence and generic reasoning guidance.
- [`StoryPrefix`][workflows.main_cognition.story_prefix.StoryPrefix] supplies main-cognition context.
- [`PublicContext`][workflows.public_speech.public_context.PublicContext] carries the frozen speech context.
- [`EntityContextView`][workflows.entity_context.schemas.EntityContextView] carries persistent entity meaning and source dependencies.

## Social consequences and review

The existing choice call weighs delivered words, unanswered outreach, current intentions, and the character's desired self-image.
It considers the possible cost of another follow-up while preserving uncertainty about the partner.
The character can speak, change focus, choose private activity, or wait.
Historical quotations retain their dates and speakers. Private feelings do not establish the partner's reaction.

Speech review receives this same grounding and the candidate's selected purpose.
Continuity problems remain advisory findings. Only material false task results block publication.
Conditional decisions to speak later must remain quiet until their condition holds.
These instructions guide model behavior; sustained quality still requires transcript review of real runs.
