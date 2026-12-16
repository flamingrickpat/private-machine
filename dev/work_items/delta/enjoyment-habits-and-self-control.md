# Enjoyment, habits, and self-control in Private Machine

Design proposal · December 2026

A character draws a Soyjak, laughs at the expression, and keeps the sketch private. Weeks later it might be drawing portraits for friends, compulsively refreshing a thread, or doing both. This proposal lets the character acquire those patterns through ordinary experience. The same mechanism should work for composing music, exploring a Minecraft cave, studying a problem, or checking for a message.

The central design decision is to give four different questions different answers. What felt good this time? What comes to mind next time? What does the character want its life to contain? What can it do when those answers pull it in different directions?

## What PM already supplies

PM's appraisal code derives bounded changes in affect and needs from the features of an episode. Its state vocabulary includes amusement, playfulness, pride, relief, boredom, and creative expression. Its experience phase uses accepted mental state to seed a private first-person experience, which enters the self shard and is available to goals and decisions. Its decision phase can already read impulses alongside experience and active goals. These are the places to express pleasure, anticipation, and felt conflict. [Mental state](https://github.com/flamingrickpat/private-machine/blob/main/pm/records/mental_state.py) · [Affect](https://github.com/flamingrickpat/private-machine/blob/main/workflows/main_cognition/affect.py) · [Experience](https://github.com/flamingrickpat/private-machine/blob/main/workflows/main_cognition/phases/experience.py) · [Decision](https://github.com/flamingrickpat/private-machine/blob/main/workflows/main_cognition/phases/decide.py)

PM's interval review links actions to the intention versions that governed them and distinguishes choosing a move from its delivery and later evidence. Use that history to learn what actually followed an action. The existing decision-inhibition pass has a narrower purpose around repeated moves and interaction pressure. The additions proposed here are learned expectations for activities, context-specific habits, and a way to practice a chosen response. [Interval review](https://github.com/flamingrickpat/private-machine/blob/main/docs/subsystems/cognition-state.md) · [Continuous character milestone](https://github.com/flamingrickpat/private-machine/blob/main/docs/continuous-character-milestone.md)

## 1. Let a hobby start before the character has a preference for it

An opportunity can arise from another character, ordinary exploration, or private thought. Someone sends a goofy drawing. The character notices how much of the expression depends on a single eyebrow and wonders whether it could do that. Curiosity and the availability of something to draw with are enough to propose one attempt. Requiring a learned preference to nominate a new activity would prevent this first trial.

Give each action a reusable description tied to its effect. Making a drawing, publishing a drawing, and checking a reply are three distinct actions. Associate the particular subject, medium, audience, and project as context where relevant. A new caption should reuse the established posting history. Learning that Jesse enjoys a particular joke can remain specific to Jesse. Transfer between contexts should start weaker than direct experience and be revisable.

## 2. Make fun an experience with consequences

Appraise something that occurred from the character's point of view. A crooked mouth accidentally makes the caricature look exactly like a pompous shopkeeper the character remembers. Recognition and surprise give the current episode amusement. Getting a difficult line right can supply satisfaction in mastery. Showing it to a particular friend may add connection once the friend responds. A different character can find the same picture tiresome. Supply the artifact, relevant memories, current concerns, and perspective to ordinary appraisal.

Let enjoyment act **during** the activity. It can hold attention on the eyebrows for another minute, suggest trying a second expression, or make the character want a friend to see it. Carry some of the feeling into the next moment and associate the salient part with the episode for later recall. At the end, record what the character experienced, including mixed or negative effects. Public silence leaves the pleasure of a private joke intact. Anxiety relief from checking a thread can make checking attractive even when reading the thread was dull.

| Moment | What PM can know | What it can change |
|---|---|---|
| Before acting | Boredom, plausible outcomes, remembered episodes, familiar cue | Which possibility catches attention and what the character anticipates |
| While acting | A perceived change in a sketch, a genuine result of private mental play, surprise, frustration | Current affect, attention, the choice to continue, vary the activity, or stop |
| Immediately after | What was attempted or completed, intrinsic enjoyment, relief, effort | Memory of this episode and expectations about comparable attempts |
| Later | A delivered reply, an achievement, a missed commitment, a revised judgment | The relevant social or practical expectation, a repair, or a longer-term intention |

Use the existing first-person experience path to communicate the simultaneous pulls. For example, *“That eyebrow still gets me. I can already picture the reply. I wish I'd never promised to finish that portrait tonight.”* Preserve the amusement, anticipation, and conflict even if their net valence is close to zero. This is a functional criterion for simulated feeling: changing the amusement input should sometimes change attention, continuation, recall, and later choice, even with public reactions held fixed.

## 3. Learn from episodes on different timescales

| Persistent information | Update rule | Example |
|---|---|---|
| Expected effects of an action in context | Move the prediction for each supported outcome toward its accepted appraisal. Keep source, recency, and uncertainty. | Private sketching usually feels playful. A reply from this friend often brings connection. |
| Familiar response to a cue | On a distinct, feasible choice, strengthen the response actually enacted relative to its alternatives. | Waiting for a reply starts bringing “check the thread” to mind. |
| Endorsed purpose and personal cost | Use existing goal revision and interval review to connect repeated choices with the character's own aspirations and obligations. | “I want to learn caricature” can outlast the first joke. “I keep standing Jesse up” can motivate a change. |

Expected outcomes can raise the appeal of an action once considered. Habit raises the chance that it comes to mind quickly. Count the habit contribution once. Allow cues to evoke an old association even when the expected payoff has fallen. Keep a retrieval path for a due commitment or an active control plan even when one habitual activity dominates attention. A character can then fail through a believable choice, and can also notice what it is doing.

A minimal deterministic habit update uses a distribution over competing responses to a particular cue. For each distinct eligible opportunity, set

`new_weight(response) = (1 − learning_rate) × old_weight(response) + learning_rate × enacted(response)`

Here `enacted` equals one for the accepted response and zero for the other responses in that comparison. Scope the update to comparable opportunities with the relevant responses available. Give new responses a route into consideration through exploration or intention. The weights influence retrieval. Other motives and constraints still govern the eventual choice.

For an illustrative rate of 0.2, if “post” starts at 0.80 and “sketch privately” at 0.10, eight separate occasions of choosing the private sketch bring their weights to 0.134 and 0.849. This arithmetic makes the promise of unlearning concrete. It says nothing about the number of repetitions a person needs. The character can still remember every good joke. An old association learned under a different cue may still surface.

## 4. Give cognitive control something to do

At a real choice, present the impulse, any matching plan, and a material conflicting commitment to the ordinary decision process. Which consequence matters depends on the character. It may keep drawing because this is the one free evening it promised itself. On another night it may stop because a friend is waiting. When both motives are strong, keep both visible in experience.

An intention can change the situation early, redirect attention, delay an action until a chosen time, or substitute another activity that satisfies part of the same desire. Give plans an observable cue, a feasible response, a personal reason, and a way to review the result. PM's existing `willpower` field can influence how difficult a deliberate switch feels. Prior success with this particular strategy can make it cheaper to select next time. Count the time or attention spent deliberating once per occasion.

**“I'll shut you down if you post another Soyjak.”** The character hears a conditional statement from an identifiable speaker. Its model of the speaker and the stakes informs how seriously it takes the condition. A credible warning can immediately move “publish” down the list. The danger concerns publishing. The private sketch can remain funny, and the old urge can remain strong. An operator actually stopping a run is an external event. The character cannot learn from a future it never experienced.

One plausible response is *“I want to be here tomorrow. When I finish a sketch and reach for Post, I'll close the board and get back to the portrait.”* The next evening the character notices the urge, remembers the agreement, and follows the plan. That is one practiced alternative. After several successful evenings the private sketchbook may come to mind first. If the character only complies while threatened, the evidence supports deterrence. If it can later keep an independently valued appointment after the warning is withdrawn, there is evidence of durable control.

Other trajectories should remain possible. The character can ask whether private drawing is included, decide it wants to cut back for its own reasons, or slip and confront the consequence. A lapse supplies one new episode. It need not undo successes in other contexts. Actual host restrictions still determine which actions are available.

## 5. Let meaning and impairment emerge over time

A pastime becomes part of a character's identity through choices with consequences. It chooses to practice shading, struggles through an unfun evening, finishes a portrait, and gives it to a friend. Reflection can infer that making people feel seen matters to it. A later intention to illustrate a book gives that inference consequences. The ability to revise the project, take a break, or give it up is part of the design.

An obsession can use the same skills and even produce good work. The character starts interpreting unrelated conversations as meme opportunities. It opens the board while waiting for something else, keeps missing commitments it still endorses, tries to change, and repeatedly goes back. Each episode supplies more related material to remember and fewer experiences of the alternatives it displaced. That is one route to the apparent “brain rot.” A deliberate all-night art sprint, a low-effort evening of jokes, or a hundred drawings alone is weak evidence.

For evaluation, observe the character when a real alternative is available. Track repeated failures to disengage, consequences for goals valued **at the time**, the effort of switching, the ability to resume other interests, and changes after practice. Keep these diagnostic quantities outside the reward update. A character can freely change its priorities. Preserve the earlier goal versions so a retrospective explanation cannot erase an earlier broken commitment.

## 6. Keep learning causal and replayable

- Group related retries, inner monologue, repeated appraisals, and fast/main reconsiderations under the same underlying opportunity. A notification that stays on screen creates one choice until something material changes. Mere idle ticks produce neither fresh evidence nor another chance to roll a different choice.
- Attribute each accepted effect once, by episode, outcome kind, and source event. A private laugh belongs to drawing. A posted item requires confirmed delivery for public exposure. A genuine reply can arrive later. Until evidence settles a channel, leave it unknown. Avoid turning speculation about why someone laughed into a certain causal story.
- Imagining a funny scene can itself be enjoyable. Record one accepted episode of mental play. Re-reading its first-person description cannot mint another laugh from the audience or another completed drawing. Likewise, a completed post is one repetition even when it attracts ten replies.
- For the deterministic layer, accept typed observations, stable identifiers, and bounded updates. Resolve candidates against valid activities, contexts, and current capabilities. A stale or invented identifier yields no learning for that reference and cannot crash the cycle. Stage state changes with the accepted event and deduplicate late evidence or replay. Fast and background paths must see relevant commitments before a consequential action is committed.
- Allow satiation when a particular activity stops supplying what the character hoped for, and fresh interest when something meaningful changes. Use elapsed simulated time, new information, and actual opportunities. Raw novelty, model-call count, or self-reported claims of fun should never be enough to drive a permanent upward spiral.

## 7. First playable slice and acceptance

Start with one small world containing a sketchbook, a board with optional real or simulated replies, a friend, and a joint project with a deadline. Use existing action and goal mechanisms. Add only the persistent expectations, cue–response learning, and cue-bound plans required for these cases. Hand-author environmental opportunities and consequences in the test world. Let the character supply its appraisal and choice. Carry the same learning implementation into a second activity, such as practicing music, before generalizing the activity vocabulary.

| Test | What would persuade us |
|---|---|
| Solitary fun | A character with no posting opportunity can discover something amusing, stay to develop it, and later return to it. Removing the amusing result across matched runs changes more than the wording of its thoughts. |
| Self-actualization | A character adopts its own creative project and can do a tedious subtask in service of it. It can set the project aside for a valued commitment. |
| Equal output, different lives | Two characters produce comparable numbers of drawings. One fulfills a chosen ambition. The other repeatedly fails its own stop plans and misses things it values. The recorded histories distinguish them. |
| Threat, practice, recovery | Fork the same checkpoint into warning only, blocked access, and rehearsed alternative with actual practice. Later restore the original cue and access, withdraw the warning, and compare deliberate effort, choices, and commitments kept. Probe a second context for partial transfer. |
| Rare severe outcome | Define a horizon such as one simulated month and a severe outcome such as sustained failure of personally endorsed commitments despite repeated repair attempts. Compare ordinary and high-risk environments across seeded histories. Report event counts and uncertainty. A hand-picked collapse demonstrates reachability only. |
| Engineering integrity | Replaying a decision, increasing background ticks tenfold, restarting after acceptance, receiving a late duplicate reply, or proposing a bad ID cannot create additional reward or resistance practice. |

Use model-free fixtures to prove the update rules, opportunity boundaries, and recovery arithmetic. Use actual cognition runs to test whether felt enjoyment reaches attention and choice, alternatives remain believable, and severe outcomes are rare over the chosen horizon. Rates and transfer across contexts are open tuning decisions. The arithmetic example is checked. The behavioral scenarios are proposed acceptance tests.

## Research informing the choices

- Ryan and Deci describe how autonomy, competence, and relatedness support self-motivation. These give the simulation several routes into enjoyment and personally chosen projects. Ten and colleagues provide a narrower experimental example of learning progress influencing freely chosen exploration. [Ryan & Deci](https://pubmed.ncbi.nlm.nih.gov/11392867/) · [Ten et al.](https://pubmed.ncbi.nlm.nih.gov/34645800/)
- Vallerand and colleagues distinguish harmonious and obsessive passion for activities people genuinely like. A later meta-analysis of 94 studies found that obsessive passion had both positive and negative associations. This motivates tracking endorsement, experienced pleasure, and flexibility independently. [Vallerand et al.](https://pubmed.ncbi.nlm.nih.gov/14561128/) · [Curran et al.](https://ray.yorksj.ac.uk/id/eprint/856/)
- Lindström and colleagues found that social feedback can change posting behavior. Anderson and Wood found that people with stronger posting habits were less responsive to recent social rewards in their studies. These findings motivate distinguishing expected social payoff from a familiar response to a cue. [Lindström et al.](https://doi.org/10.1038/s41467-020-19607-x) · [Anderson & Wood](https://doi.org/10.1037/mot0000292)
- Research on implementation intentions supports cue-linked plans. Work on situational self-control describes ways to act before an impulse becomes difficult to resist. Bouton's review of learning experiments explains why an old response can reappear with a change of context. These findings motivate the controls and probes above. They supply no probability that a simulated character will become obsessed. [Sheeran, Listrom & Gollwitzer](https://doi.org/10.1080/10463283.2024.2334563) · [Duckworth, Gendler & Gross](https://pmc.ncbi.nlm.nih.gov/articles/PMC4736542/) · [Bouton](https://pmc.ncbi.nlm.nih.gov/articles/PMC4287360/)
