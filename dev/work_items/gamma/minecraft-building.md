# Skill selection for ordinary Minecraft play

## What broke

On December 16, task 97938ad733b14e7bb45b29bacd6b9ab9 at the village built a
3 by 3 by 3 shell. With a floor and roof that left one interior cell. The
worker chose samples that passed despite the failed walk. It made no request
for survival guidance. The three recorded Basalt sessions had 55 tool calls
and zero requests for the optional specialist guides.

## Design

The whole-goal planner reads determine-complexity by default, plus the names
and descriptions of every local skill. The 20 examples distinguish immediate
actions, short plans and dependent phases. Skill choices and effort are
separate. A lookout can start without specialist reading. A complex job gets
another model call with a live observation and the selected texts. Carry the
original completion check into both strategy and execution. Record the current
revision, choices and milestones in scratch/play-plan.json.

The same pm-coder session controls the avatar, checks the work, requests
additional skills and can ask the planner to reconsider. The Minecraft MCP
supplies action schemas. PM ships its own skills and long survival references.
See docs/subsystems/minecraft-actor.md for editing and compilation. Managed
sessions discover only the workflow catalog through this interface. The
pm-workflows driver still disables ambient workspace discovery.

The operator chooses whether to calculate a rectangular layout. The calculator
has no world access. The same survey and route tools also support fields,
walkways and other projects. A return trip needs three ordered visits recorded
after the last structural action. This establishes endpoint order only.
Host checks still depend on the worker choosing good criteria.

## Directed evidence

All paths below are local to .runtime/basalt1216. The trials used local Qwen
Basalt, the canonical 11202-record checkpoint with three dialogue turns, and
disposable loopback Fabric worlds using the village seed. These are development
replays of a workflow decision. The 28-plank stock represents the construction
decision. The original task began with 12. The larger cottage test supplied
160 planks. The checks do not measure an entire cognitive cycle or a success rate.

- route-check/205009-652978 recorded eight correct effort choices with relevant
  skill selection and four strategies. The same words from Jesse after two
  different promises produced construction in one case and no building in the
  other. Routing took 1.09 to 1.58 seconds per case. Complex strategies took
  an additional 4.44 to 4.81 seconds. These timings exclude the body session.
- architect/catalog-use-4q83ovxg used a real pm-coder session with workspace
  discovery off. On a directed request it listed the catalog and read four
  skills through the local tools. Automatic injection avoids relying on the
  operator remembering to make these calls.
- architect/202019-603942 observed from the original position without spending
  planks. Earlier iterations showed real failures. In 202014-144722 the worker
  dug village paths and a house corner, then exhausted the context. In
  202244-031460 it claimed a return after reaching only the threshold. In
  203059-091483 the three-visit check caught a premature claim. The worker
  finished the crossing, yet missed two gable strips. In 203655-778347 it
  confused outside dimensions with clear room size. These errors informed
  the new skills, numbered fill estimates, proof and handoff.
- architect/203842-676714 repeated Jesse's ambiguous invitation. Two natural
  trees supplied timber outside the village. The saved world contains the
  5 by 5 shelter, all 55 structural planks, a working door, a crafting table,
  and a free corner. The operator recorded both directions at 57, 60 and 63.
  Some grass and one extra plank beside the exterior remained. Completion
  took six worker attempts and 457 seconds. A real obstruction in the nook,
  checks at incorrect coordinates and a hidden block were conflated.
- architect/204030-279348 requested a cottage, table and round trip. The
  worker independently planned a 7 by 7 footprint with a 5 by 5 interior.
  Visits 59, 63 and 65 and the region file confirm usable access. The ridge
  and both door halves are present. Some north roof cells are leaves, parts
  of the lowest course are earth, and there is grass indoors. The host passed
  its samples. This is a functional result with unfinished detailing.
- Inspect verified-shelter.txt and verified-cottage.txt in the respective trial
  folders for independent region decodes. The final verification skill and
  feedback now show the failed conditions, direct reads and recent actual
  placements. Read-only repair replays used the five saved failures in
  architect/repair-ttgty5_m, with additional trials in repair-final-l7o3zs1l
  and repair-final-degsoxvx. The worker usually localized the bad checks,
  but still mistook a hidden plank for a real gap on one repeat. No full-world
  claim about the new retry rate follows from these replays.
- architect/tree-201907-162684 verified the sibling pm-minecraft automatic
  tree search. It skipped sixteen farm logs and a leafy building post, took
  three birch logs and preserved the structures. On the original village
  seed it collected five oak logs and returned a partial result for an
  inaccessible branch. A direct mine_block can still remove a building.
- The sibling pm-coder checkout distinguishes an explicit oversized-prompt
  HTTP 400 from an unrelated invalid request. Live-test mode deliberately
  bypasses provider recovery. Later local workflow replays used the sibling
  checkout in ordinary mode. PM's dependency pin remains unchanged.

The focused checks passed 33 PM tests, six tree selection tests and 20 pm-coder
tests. The strict documentation build passed and the new API links resolved.
Ten new or isolated Python files passed strict Pyright and readability checks.
A forced strict check on five older integration files still reports 492 findings
compared with 518 on the earlier source files under the same dependency tree.
All isolated service ports closed. No paid endpoints were needed.

## Next comparison

Inspect real rooms and walk history independently. Track materials acquired
from buildings, partial fills, repair attempts, missed dimensions, chosen
skills and use of additional reading. Compare repeated seeds and tasks before
claiming reliable autonomous construction. Keep ordinary access, source
selection, project acceptance and dialogue separate.
