# Give a ghost a goal

Experiment A asks what Spamuel could do next in a small hypothetical world.
Run these commands from the PM checkout. The default example writes a temporary
synthetic Spamuel ghost using PM's memory store, reads it back and discards it.
The only external computation is a local PolyCog search. No action reaches
Minecraft, a chat partner or a running companion.

## Explore plans in the browser

To see which evidence makes an action possible, open the standalone explorer.
Build the client once and repeat the build after changing the web source.

~~~powershell
npm.cmd --prefix dev/tools/polycog/web ci
npm.cmd --prefix dev/tools/polycog/web run build
uv run --locked python start_polycog.py
~~~

Open [Door invitation](http://127.0.0.1:8796/door/) or
[Cottage build](http://127.0.0.1:8796/cottage/). The server binds to all
interfaces and serves only the two synthetic examples. It loads the scenario
files on startup.

1. Select one or more goals. The planner tries to satisfy them together.
2. Clear **Jesse asked for news**. The cheapest invitation now uses a picture.
   Check **Jesse wants quiet** to see how deferring the question can satisfy
   **Invitation handled**. Require **Door choice offered** too and the two
   constraints prevent a solution.
3. Click a plan to highlight it, or use **Solo** to hide other plans. Hover
   over a node for a summary and click for details. Follow an evidence link
   to see the projected record and its relations. The URL preserves search
   inputs. Each edit starts a fresh search without writing to memory.

**Plan graph** shows dependencies reconstructed from each opening and its
cheapest continuation. A line marked *then* indicates step order. In a failed
search the graph shows the final actions and their initial requirements.
**Search states** shows the successors PolyCog generated in the primary search,
including candidates it never expanded. Equivalent sets of facts share a node.
The effort values come from the scenario. They do not predict Jesse's reaction.

With the server running, run `npx.cmd playwright install chromium` and
`node inspect.mjs` from the web directory to exercise both scenes. Set
`CHROMIUM_PATH` to use an existing browser executable.

## Compare ways to invite Jesse to help

Spamuel finished a doorway in Minecraft. Jesse asked about progress from her
phone. He could let her choose the wood.

~~~powershell
uv run --locked python -m dev.tools.polycog --demo --compare --trace
~~~

`--compare` forces each available opening once, then searches for the cheapest
continuation. The final search starts from scratch. `--trace` prints its expanded
states with the facts each step would add and remove. Costs are editable integers
representing effort. The ranking says nothing about whether Jesse will like a move.

| Change to the command | What to look for |
| --- | --- |
| `--goal invited` | Require an invitation. The default `handled` goal also accepts deferring during quiet time. |
| `--omit question` | Without a progress question, the screenshot becomes the cheapest opening. |
| `--without "reply with a choice"` | Suppress one action while retaining the same observations. |
| `--assume busy` | Save the question privately. Adding `--goal invited` makes the goal unreachable. |
| `--goal acknowledged` | No action can make Jesse choose birch. |
| `--goal acknowledged --assume invited --assume picked_birch` | Simulate resuming after Jesse picked birch. |

## Compare with construction

~~~powershell
uv run --locked python -m dev.tools.polycog --demo --scenario dev/tools/polycog/cottage.json --compare
uv run --locked python -m dev.tools.polycog --demo --scenario dev/tools/polycog/cottage.json --goal wall --compare
~~~

A wall needs one batch of planks. Adding the roof requires another. The shorter
goal favors the cache, while the longer goal favors gathering birch before leaving.
The inventory model has room for one batch of planks. These are toy rules.

## Use a local ghost

~~~powershell
uv run --locked python -m dev.tools.polycog --ghost "C:\path\to\home" --list
~~~

A path to `ghost.db` also works. Listing prints potentially private record text
locally. Choose the correct in-world scope with `--reality ID` (default -1).
The reader uses accepted current heads from a causal checkpoint. `--world-time`
takes a naive UTC timestamp for edge validity checks, defaulting to current UTC.
It does not rewind the checkpoint. A memory is not proof of present world state.

Copy [door.json](door.json) to an ignored location for your experiment.
The keys of `facts` name individual conditions. For automatic matches set each
source and target to the exact graph node name or `#123` record ID. Use the exact
relation label. Only observed, in-scope graph edges with eligible endpoints
can initialize facts automatically. Use IDs consistently for ambiguous names.

If the ghost has no matching graph edges, use `--interpret FACT=ID` to explicitly
map an entity, place, object or world event from the listing. For example, if
world event 123 establishes that the doorway was finished, try this hypothetical
test with the other conditions supplied by hand.

~~~powershell
uv run --locked python -m dev.tools.polycog --ghost "C:\path\to\home" --interpret doorway=123 --assume chat --assume choices --assume question --goal invited --compare
~~~

Your interpretation is taken as given for this run. Check the actor, time and
meaning yourself. Listing and interpreting do not call an LLM. No raw memory
text is included in the search request. `demo_initial` applies only to the temporary demo.

## Change the model

Every action requires all facts in `requires` and none in `unless`. A missing
fact means unavailable to this toy planner. Use explicit facts for refusals or
negative observations. Each action changes a snapshot via `add` and `remove`.
Declare incompatible states in `exclusive`. The `intent` describes a move for
inspection and has no effect on search. Repeat `--goal` for several simultaneous
conditions. The planner uses positive costs and uniform-cost search. `--limit`
bounds each search separately, including each opening in comparison mode.

A completed plan exits 0. No route exits 2 with a diagnostic (argument errors
also use 2). A step budget exhausted before a decision exits 3.

## Inspect the implementation

Use `uv sync --locked` from the repository root. PM and PolyCog share one
Python 3.13+ interpreter. uv installs `polycog-cognition` from PyPI.
PM keeps the Pydantic AI version pinned by pm-coder and
pm-workflows. This overrides PolyCog's higher declared minimum. The experiment
uses its planning and knowledge APIs only.

In PyCharm, select the project's `.venv` and debug **PolyCog** or right-click
[start_polycog.py](../../../start_polycog.py) and choose **Debug**.
Open the explorer or change a goal to hit [the HTTP handler](server.py).
The request thread calls [Problem.report](search.py) directly.
[The CLI](__main__.py) calls `Problem.solve` in the same interpreter.

For breakpoints start with `observations`, `match_facts` and `Problem.successors`.
PolyCog's immutable snapshots retain parallel predicates on the same pair of
entities. Search never modifies the original evidence.

~~~powershell
uv run --locked python -m unittest -v dev.tools.polycog.test_experiment
~~~
