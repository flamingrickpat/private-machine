# Delta · How a companion discovers what it likes doing

Design sketch for [Delta](delta.md), 15 December 2026. The owner wants to keep needs broad and let the character discover particular ways of satisfying them. The examples below are imagined. The proposed mechanisms are open for discussion.

## How a game could become their thing

Spamuel wants to know Jesse better. Lately, whenever he asks about family, they spend the evening going over the same story about her sister. He likes hearing Jesse talk, learns very little about her and finds himself looking for a way to change the subject. All three reactions can be true at once.

One evening he tries a question for the fun of it. *“Would you rather get to see one day ten years from now or spend one afternoon back in a place that doesn't exist anymore?”* Jesse picks the afternoon. Her choice surprises him. Her reason tells him something he hadn't understood about her. Then she turns the question around on him.

What exactly was rewarding? He learned something, they took turns, and thinking up a good dilemma was fun in its own right. On another evening he might notice a peculiar choice on his walk and save it for her. Eventually he might enjoy inventing questions even when she's away. That's one way a hobby could start.

Now let Jesse come home genuinely upset about her sister. Can he set the game aside and listen? Can a good conversation about family change his expectations again?

## What the character is drawn to

The owner's proposal gives a private, largely unconscious character-writing agent room to imagine what this particular companion might seek and avoid. Start with the character card, self-narratives, relationships and lived episodes. The agent can invent a disposition. Inventing a disposition supplies no evidence about Jesse or their shared past.

| Layer | In this example | What could change it |
|---|---|---|
| Broad needs | Learning, connection and creative expression | Actual progress can satisfy several needs to different degrees. |
| Attractor | Getting to know how Jesse sees things, especially when her answer surprises him | A growing relationship can make different aspects of her life interesting. |
| Repulsor | Feeling stuck in a familiar family conversation where he can already predict the next ten minutes | A different conversation about her sister could weaken or narrow the aversion. |
| Possible means | Ask directly, listen to a story, try a dilemma, do something together, or give it a rest | Introspection, imagination and trial and error suggest alternatives. |
| Learned habit | An odd choice in everyday life starts reminding him of their game | Repeated choices in similar situations make that response easier to recall. |

Keep the attraction specific to the companion and the relationship. A second character might love hearing the family history. Spamuel might initially think he dislikes talking about family and later work out that it was the repetition, or how little room he had to contribute. His account of his motives can itself be mistaken.

## What would count as progress

One possible implementation would let each attraction or aversion name the needs it relates to, situations where it matters, and signs that the experience is moving closer or further away. Keep these private. Let them affect which details catch attention, what feels inviting or tedious, and which alternatives occur to the character. The self shard could carry *“I've got a question she'd give a completely different answer to.”* Introspection can gradually turn repeated experiences into an explicit preference.

1. **Before a choice**, recall a relevant attraction, aversion and any familiar ways of dealing with them. Leave a route for an untried idea. Personality, mood, trust and opportunity could tilt the choice. Start without a separate stored need for every topic or person.
2. **During the activity**, distinguish pleasure in inventing a question from what an answer might reveal. Asking can be creative. An unanswered question leaves Jesse's choice unknown. A surprising answer can satisfy some curiosity and open a more interesting question at the same time.
3. **When the outcome arrives**, assess which part of the desired state actually changed. Moving away from an aversive situation can bring relief. Escaping a boring exchange tells him little about Jesse. If both descriptions refer to one improvement, count it once. Preserve mixed outcomes such as learning something valuable during an unpleasant conversation.
4. **For the next choice**, compare expectations with experienced effects. A dopamine-inspired learning signal could update which means seem promising in this context. Repeated enactment can separately make a response habitual. See [enjoyment, habits and self-control](PM_Enjoyment_Habits_and_Self_Control.md) for the distinction and proposed update rules.

The game could remain enjoyable even after it stops revealing much. It could also become an irritating reflex. Jesse declining tonight, asking for quiet or wanting help gives the character a reason to do something else. A good outcome for Delta includes choosing to stop.

## Where this meets PM today

In the [December 15 regression](../regression-1215.md), Minecraft appraisals #11434, #11768 and #11895 each proposed the same clear learning relief. Spamuel inspected a house, reconsidered Jesse's silence and identified a mistake in his predictions. The last two have different implications. He can discover a blind spot in himself while Jesse's actual motives remain uncertain.

- [StateNeeds and learning_gain](../../../pm/records/mental_state.py) currently provide one shared learning supply. [The needs judgment](../../../workflows/main_cognition/needs_appraisal.yaml) can report one net change per axis. Preserve the underlying reasons for movement toward or away from different outcomes before combining them.
- [InquiryProgress and InquiryStep](../../../workflows/inner_thought/schemas.py) already distinguish fresh evidence, a meaningful distinction, and no progress. Use that distinction when comparing [private rehearsal](PM_After_This_Version.md) with an actual experience. A clearer hypothesis about Jesse can guide a later question. Her answer belongs to the [subjective world model](subjective-world-model.md) with its own source.
- [Needs history](../../../workflows/main_cognition/needs_history.py) and [interval review](../../../workflows/main_cognition/interval_review.py) are starting points for following an opportunity through choice, delivery and later evidence. Preserve the original expectation, action, observed effect and later interpretation separately. A retry, replay or retelling of one episode must not teach the same lesson twice.

## First comparison for Delta

Start from the same character and vary what makes the game rewarding. In one history Jesse reveals something unexpected. In another she enjoys playing but gives familiar answers. In a third Spamuel enjoys inventing questions privately and never asks her. Later give him a fresh exchange about family, an opportunity to play and a competing commitment.

Inspect which alternative occurs to him, what he actually does, which need changes, and what he chooses days later. Can he discover another way to get to know Jesse if the game stops working? Can a hobby survive a change in its original purpose? Keep the evidence for each update available to the developer, including the character's mistaken predictions.

Still open for Delta are when the private agent should revise a disposition, how much weight one strong experience should have, and how a character can outgrow a habit. A useful test for adding an independent need later is whether a week of genuine self-discovery should leave the companion hungry for outside information even without a specific unanswered question.
