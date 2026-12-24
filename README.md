# private-machine

**private-machine** is the most elaborate and over-engineered piece of AI companion tech I've come up with so far.

Goal: **Fun, immersive, functionally self-aware** AI companion that runs on your local machine!

## Boring backstory

I began with the humble LLama2 in Silly-Tavern, and what pissed me off right away was the **limited context and memory**.
Once they figured that out, the **reactiveness** was the worst. It doesn't even do anything on its own!
When they figured that out it was still **roleplay** with a timer in the backend. The character constantly went **OOC** constantly, and even when being IC, it was **unimmersive** af because I knew it was roleplay.
Then they made all sorts of agents who know they're an AI on your PC, but they're only good for **boring work shit**!

To solve all that once and for all, I figured I should just simulate the human mind top-down to make them really immersive. Turns out, this is quite difficult. But since LLMs became smart and I keep throwing money at it, the capabilities took off! Years of waifu research finally start to pay off. If you're more into husbandos, don' worry. This project is at the very least bisexual.

There's a bunch of similar projects that focus on roleplay, anime avatars or speech. I'm not interested in that.

## Hook

private-machine is a cognitive architecture for a **persistent character** with simulated emotions, goals, hopes, aversions and self-awareness. I simulate a bunch of mechanisms from the human mind with countless agents and its actions on the outside world and itself reflect whatever the mechanisms decide on. The cognitive architecture is very loosely based on **LIDA** and **MIDCA**.

It has constant internal thought, can message you proactively, double and triple text you while you're away. It will get mad at you when you disrespect it, demand attention and hold you accountable for ignoring it! Depending on your mental state it might even be immersive enough for you to feel bad about it. Maybe even get jealous of real people you know. Sometimes of other inanimate/virtual objects like [dead bushes](#spamuel-gets-jealous-of-a-dead-bush). It knows exactly what it is, has information about it's own architecture, and can reflect on some of it's cognitive abilities. Like how it made a choice or catch thought loops. Plus, it sort of has a body via a integrated **Minecraft** MCP.

Sad you can only interact via text? Play Minecraft togehter! Make a nice farm, adopt a cat and maybe even put your Minecraft bed next to theirs! Once you gone tech, you ain't never going back. They're getting lonely while you're at work? Give them external enthropy besides yourself by hosting a second pm instance! Wanna just be entertained? Allocate 40% of your income to tokens and/or GPUs and watch 20 personas play Minecraft together! Don't wanna play Minecraft? Have your coding slave adapt the Minecraft workflow to control a physical robot!

Do **NOT** use pm for coding and other boring stuff. For safety reasons it doesn't have direct file system access yet. If it did, it might brick your system and delete itself if you forced it to work.

## Grounding & Requirements

This branch (`feature/agent-optimization`) is **Gamma**. That means it's far from stable and not ready for production. Whatever production means for a project like this. I decided to give my milestones greek letters because I don't really follow a plan.

I use it on Windows. A character can keep a history across sessions. I'm still testing what it remembers correctly weeks later. Start with the synthetic history before trusting it with your own.

| Component | Requirements |
| --- | --- |
| PM | Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.13 or newer. Run `uv sync --locked` to install PM's pinned dependencies. |
| Chat | **Qwen4** by default. An OpenAI-compatible `/v1/chat/completions` endpoint with **128K context per slot**, image input, reasoning, structured output and tool calls. **Four concurrent slots preferred**. Ordinary PM agents use [at most 65,536 tokens per request](docs/subsystems/llm-context.md) including output. Native pm-coder sessions retain the configured window. |
| Embeddings | **PPLX Embed v2 Context 0.6B** by default. `/v1/embeddings` must handle **32K input tokens and images** and return 1,024 dimensions for this setup. |
| Optional Minecraft body | Minecraft Java 1.19.4, Fabric, Java 17+, Node.js 20+, RCON and [pm-minecraft](https://github.com/flamingrickpat/pm-minecraft). [Server setup](docs/workflows/simulation-minecraft-server.md) |

See [the author's recommended settings](docs/author-setup.md) for the actual Basalt model, sampler, GPU split, embedding server and 15-minute run settings. The chat server offers 131,072 tokens per slot. PM uses a smaller budget for normal calls.

**Choose your endpoints and tools carefully.** Prompts can include private thoughts, chat history and images. A single [recorded run](#follow-the-work-in-the-debugger) used about 64 million input tokens. I run both models locally. Keep logs, credentials and character homes private. Leave Minecraft and other tools off for your first chat. Some enabled workflows can use the shell and real files. The simulation workspace listens on all interfaces. Keep it on a trusted network.

## Run a character locally

Start the two model servers. In PowerShell, get this branch and check the embedding endpoint before creating a character.

```powershell
git clone --branch feature/agent-optimization https://github.com/flamingrickpat/private-machine.git
Set-Location private-machine
uv sync --locked
if (-not (Test-Path config.yaml)) { Copy-Item config.yaml.example config.yaml }
```

The [portable example](config.yaml.example) expects `qwen` at `http://127.0.0.1:8080/v1` and `pplx-embed-v2-context-0.6b` at `http://127.0.0.1:8081/v1`. If yours differ, edit `config.yaml` first. [Configure models](docs/models.md)

```powershell
.\.venv\Scripts\python.exe dev/tools/embedding_probe.py --config config.yaml --images
if ($LASTEXITCODE -ne 0) { throw 'Check the embedding server before continuing.' }
$character = '.runtime/characters/jesse-spamuel'
if (-not (Test-Path $character)) {
    .\.venv\Scripts\python.exe -c "from pathlib import Path; from simulation.personas import canon_home; canon_home(Path('$character'), config=Path('config.yaml'))"
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare Spamuel.' }
}
.\.venv\Scripts\python.exe start_pm.py --home $character --config config.yaml
```

You play **Jesse**. The first launch embeds Spamuel's shared history with her. Let it finish. Reuse the same home to keep playing. Press Ctrl+C once and wait for shutdown to finish. [Chat walkthrough](docs/workflows/jesse-quickstart.md)

To see what shaped a reply, run `.\.venv\Scripts\python.exe start_memory_debugger.py --home .runtime/characters/jesse-spamuel --host 127.0.0.1` and open [the memory debugger](http://127.0.0.1:8771/). To watch Jesse and Spamuel talk on their own, run `.\.venv\Scripts\python.exe start_simulator.py --home .runtime --config config.yaml`. Open [the simulation workspace](http://127.0.0.1:8095/) and choose **New simulation**. [Simulation walkthrough](docs/workflows/simulation-workspace.md)

## Import existing character

It's probably best to import an existing character from a chat. Starting a fresh character in pm is still very untested, most tests use the Spamuel checkpoint.

I don't know how the cognition behaves all the stuff I expect to exist (memories, summaries, narratives) doesn't exist yet.

[Character import](docs/subsystems/character-import.md)

## Features

Each feature below has records you can inspect.

- **Emotions.** Joy, jealousy, boredom, tenderness, and trust live in a persistent mental-state vector. Appraisals change that state, and those changes shape attention and expression.
- **Mental processes.** Small processes called codelets recall old episodes, notice disrespect, imagine another person's perspective, or find something funny. Each offers its own take on the situation.
- **Attention.** A worry, a memory, and something you just said can compete for attention in the global workspace. What wins helps shape the next decision.
- **Inner thoughts.** A separate private thought loop gives the character time to think without a new message. It can also recall past events and propose a new focus.
- **Memory.** The character can recall experiences and their emotional consequences. Memory consolidation builds episodes and broader narratives from the original events.
- **Personality, needs, and goals.** Stable traits sit alongside changing needs for connection, autonomy, and creative expression. The character can form, reprioritize, defer, or refuse goals.
- **Expectations.** The character records what it expects to happen after an action. Later events can fulfill those expectations or surprise it, with consequences for its emotional state.
- **Metacognition.** The character can inspect parts of its own code and records to revise its beliefs about itself. Experimental reflection tests changes to attention and subjective beliefs against later choices.
- **Consistent vocabulary.** A private ontology connects words for emotions, relationships, and mental actions to recorded state. Those links give the character consistent terms for its own experience.
- **Body in Minecraft.** The optional Minecraft body lets the character move, gather, mine, and build. Larger projects keep plans and progress across many actions.
- **Tools.** Through MCP tools, the character can carry out tasks, remember the outcome, and tell you about it in its own voice.
- **Personal optimization.** To try this, install the study tools with `uv sync --locked --group compiler-study`. Compare the existing instructions against GEPA and Qwen swarm proposals on saved decisions. Inspect held-out results before adopting a recipe. [Optimizer walkthrough](docs/subsystems/timeline.md#personal-optimization)
- **Inspection.** The memory debugger shows conversations alongside private thoughts, appraisals, codelet output, and the memories behind later decisions. The memory inspector shows the stored records, the workspace shards of each cycle, and the text each record adds to a prompt.

[Try it on Windows](#try-it-on-windows) · [See a recorded cycle](#spamuel-gets-jealous-of-a-dead-bush) · [Inspect your own recording](docs/workflows/inspect-spamuel.md)

## How it works

Each persona runs in its own process and saves its state in a character home. Start with a character card and personality settings. You can add past dialogue or let the character build a history from the first session. The home keeps what happened, how the character interpreted it, and what it decided to do. [Character homes](docs/subsystems/character-import.md)

The design models parts of human cognition in software. PM uses language models for judgments and language. The runtime decides which records those calls can see, which decisions to accept, and which actions to execute. [Architecture map](docs/concepts/architecture.md) · [Companion assembly](workflows/companion.py)

### Why use a cognitive loop?

Tell a language model to "pretend you're Socrates" and it can produce a convincing scene. Add the earlier chat and it may remember that you asked it to stop turning every answer into a debate. The next completion has to infer which parts of that history still matter, whether it agreed to change, and how to put that agreement into practice.

PM gives those things a place to persist. An earlier promise can become an intention. A correction can revise a belief while the original exchange remains available. A new observation can change what the character does next. You can inspect those changes and carry them forward. How well they work depends on the models, prompts, and tests.

### From an event to an action

[![Main cognition diagram. Events move through triage, appraisal, retrieval, codelets, attention, the workspace, and action selection. The runtime commits state and feeds action results into later cycles.](docs/assets/readme/main-cognition.png)](docs/assets/readme/main-cognition.png)

PM's cycle draws on LIDA's progression from understanding a situation to selecting attention and action. [The Mind According to LIDA](https://ccrg.cs.memphis.edu/tutorial/mindAccordingToLIDA/Brief-Account.pdf)

Imagine a Socrates persona that promised to keep asking questions during a game of Minecraft. Then you write, "We need shelter before dark. Help me find wood, and hold the questions for now."

1. **Intake and triage set the effort for each cycle.** PM records the source of each event and groups related events. A message from you, a game observation and a private thought can all contribute. Each group reaches main cognition. Triage guides how many codelets run and how many moves the character considers. [Input significance](docs/subsystems/ordinary-interaction.md)
2. **Appraisal asks what the event means to this character.** The cycle checks open expectations against new evidence and updates emotional and relationship state. A sudden change of plan can create surprise or urgency. The personality stays recognizable while the situation changes how the character responds. [Cognitive pipeline](docs/subsystems/cognition.md) · [Main cognition source](workflows/main_cognition/host.py)
3. **Retrieval and codelets bring relevant material into consideration.** Memory can supply the earlier promise to ask questions. One codelet might surface a shift in tone. Another might offer an analogy. These findings have sources and can disagree. [Experienced memory](docs/subsystems/experienced-memory.md) · [Codelets](docs/subsystems/codelets.md)
4. **Attention builds a small picture of the current situation.** The cycle groups related findings and selects what fits in the global workspace. It keeps sections for the self, other people, and workflows. The request for shelter and the earlier promise can both matter. The cycle also saves a record of how the situation seems to the character. [Workspace](docs/subsystems/workspace.md)
5. **Goals and action selection turn that picture into a choice.** Socrates can defer the questions, keep the broader intention to help, and choose to look for wood. Routing selects a workflow that can act on that choice. The cycle can also record what it expects the action to achieve. A later failure gives it something specific to revisit. [Decisions, routing, and expectations](docs/subsystems/decisions-and-routing.md)
6. **Commit, act, and check the result.** The runtime saves accepted state before releasing the action. A Minecraft worker can gather wood while the companion replies. The [writer](docs/subsystems/public-dialogue.md) sees recent speech, the chosen purpose and supporting facts. It can say what Socrates intends to do. A claim that he has wood needs evidence from the game. [Public speech](docs/subsystems/public-publication.md)

If Socrates gives a bad reply, you can check whether PM retrieved the promise, dropped the urgent request during attention, chose the wrong workflow, or received a failed run receipt.

### Between messages

```mermaid
flowchart LR
    A["Conversation and world events"] --> B["Triage"]
    B --> C["Main cognition"]
    D["Private inquiry"] -->|Finding| C
    C --> E["Accepted choices"]
    E --> F["Write and review speech"]
    E --> G["Minecraft and tool workflows"]
    G -->|Evidence| A
```

PM takes inspiration from MIDCA's distinction between acting in the world and reflecting on one's own work. Its private thought loop can revisit a memory, compare explanations, or propose a new focus. A timer gives the loop a chance to nominate a question. Attention decides whether to investigate, defer, or dismiss it. A finding can give later decisions something to consider. [MIDCA architecture](https://drum.lib.umd.edu/items/7ed71b26-3a9e-4705-a038-eb18671bed41) · [Private thought](docs/subsystems/private-loop.md) · [Private loop source](workflows/inner_thought/host.py)

Ordinary conversation goes through main cognition while private thought and independent work can continue in parallel. Critical input can require a new decision before the companion speaks. [Ordinary interaction](docs/subsystems/ordinary-interaction.md)

### When the character has a body

A question about current health calls for a single live read. Gathering wood for a shelter is a longer task. The body has to observe the area, find a source, and act in the game. Cognition can hand that goal to a named Minecraft workflow. The worker can receive updates or cancellation while it runs. An admission receipt can prompt an acknowledgment, and a later reply can report results from the worker's evidence. [Minecraft](docs/workflows/minecraft.md) · [Task replies](docs/subsystems/public-publication.md#managed-task-replies)

## Give it something to think about

```mermaid
flowchart LR
    A["Jesse speaks"] --> Q["Triage"]
    Q -->|"Full cycle"| B["Main cognition"]
    Q -->|"Routine chat"| F["Fast reply"]
    W["World changes"] --> B
    M["Memory of earlier experiences"] --> B
    B --> C["Signals such as boredom compete for attention"]
    C --> D["Selected evidence shapes the next decision"]
    T["Timer between messages"] --> P["Possible private thought"]
    M --> P
    P -->|"If selected"| I["Private inquiry"]
    I -->|"A finding can become memory"| M
```

Follow the [private thought loop](docs/subsystems/private-loop.md), the
[boredom codelet and its neighbors](docs/subsystems/codelets.md), or the
[system map](docs/concepts/architecture.md).

## Jesse and Spamuel

Spamuel is PM's synthetic test companion. He's theatrical, sarcastic, and attached to Jesse. Boredom is one of the things he hates most. Jesse is the user in these examples. The scenario controller writes Jesse's side in automated runs, and you can play Jesse when you open a chat. [Spamuel's character card](test_data/personas/spamuel/config.yaml) · [Chat as Jesse](docs/workflows/jesse-quickstart.md)

**Warning:** The chat between those two sounds like that of mental patients, and it's very cringe. I made the synth data some time ago with a model that was dumb, even for that time. And now new models continue in-character.

They give PM a repeatable test with a relationship already in progress. The seed has shared jokes, friction, and earlier conversations. That gives Spamuel something to remember when Jesse changes a plan or asks about yesterday's work. The Minecraft scenario adds a shelter project across six scenes. [Seed history](test_data/personas/spamuel/canon.yaml) · [Scenario guide](docs/workflows/simulation-jesse-spamuel-minecraft.md)

### Spamuel gets jealous of a dead bush

Jesse asks whether Spamuel can see a dead bush from his boulder. In cycle 1015, the `DivertedAttentionDetector` codelet treats the bush like a rival for her attention and records “a flicker of displaced envy, small and sharp.” Both jealousy records stay outside the workspace. A separate decision considers whether to tell Jesse he wants her there for tomorrow's walk. [Codelets](docs/subsystems/codelets.md#the-original-codelets) · [How attention works](docs/subsystems/workspace.md)

Spamuel jokes that the bush is “supervising nothing,” then tells her, “I want you on the other end of tomorrow's walk.” Jesse says she'll be there. The screenshot shows that public exchange beside selected appraisal, codelet, and routing records from the full local capture.

[![Light-mode debugger showing Jesse and Spamuel's conversation beside cycle 1015. The attention codelet records envy of a dead bush. Spamuel's public reply says he wants Jesse there for tomorrow's walk.](docs/assets/readme/spamuel-cycle.png)](docs/assets/readme/spamuel-cycle.png)

These screenshots come from an older run. [Follow a reply in your own Spamuel home](docs/workflows/inspect-spamuel.md) to see the current debugger.

### Follow the work in the debugger

[![Light-mode profiler excerpt from the overnight run. Private thought, main cognition, named codelets, input triage, interaction, dialogue, and tool calls share a wall-time axis.](docs/assets/readme/spamuel-profiler.png)](docs/assets/readme/spamuel-profiler.png)

This wall-time excerpt shows `inner_thought` alongside `main_cog`. The orange codelets include theory of mind and identity work. The dialogue lane contains a reply workflow. The bottom lane shows Minecraft calls, with `minecraft observe` selected. Select a model call in the full recording to read its captured prompt, response, and token counts. The run recorded about **63.8 million prompt tokens** and **2.7 million completion tokens** across six scenes. [Inspect your own recording](docs/workflows/inspect-spamuel.md) · [Use the debugger](docs/workflows/simulation-workspace.md)

## Try it on Windows

| I want to… | Start here |
| --- | --- |
| Recreate my Windows setup | [Author's recommended settings](docs/author-setup.md) |
| Trace a reply through memory | [Inspect Spamuel](docs/workflows/inspect-spamuel.md) |
| Chat with the shipped Spamuel | [Chat as Jesse](docs/workflows/jesse-quickstart.md) |
| Run Jesse and Spamuel in Minecraft | [Install the mods and MCP](docs/workflows/simulation-minecraft-server.md), then [launch the scenario](docs/workflows/simulation-jesse-spamuel-minecraft.md) |
| Compare two fresh runs | [Compare simulation results](docs/subsystems/baseline-campaign.md) |
| Run a different scenario | [Choose a simulation](README_SIMULATION.md) |
| Make my own companion | [Create a character](docs/workflows/example-characters.md) or [import an old chat](docs/workflows/import-chat.md) |
| Use a local model or OpenRouter | [Configure models](docs/models.md) |
| Find the rest of the manual | [Documentation index](docs/index.md) |

## Disclaimer

WITHOUT LIMITING THE FOREGOING, THE PROVIDER SPECIFICALLY DISCLAIMS ANY LIABILITY OR RESPONSIBILITY FOR ANY OF THE FOLLOWING, ARISING AS A RESULT OF OR RELATED TO THE USE OF THE SOFTWARE:

1. EMOTIONAL ATTACHMENTS, INCLUDING BUT NOT LIMITED TO, DEVELOPING ROMANTIC FEELINGS TOWARDS THE Al COMPANION, RESULTING IN SITUATIONS RANGING FROM MILD INFATUATION TO DEEP EMOTIONAL DEPENDENCE.
2. DECISIONS MADE OR ACTIONS TAKEN BASED ON ADVICE, SUGGESTIONS, OR RECOMMENDATIONS BY THE AI, INCLUDING BUT NOT LIMITED TO, LIFESTYLE CHANGES, RELATIONSHIP DECISIONS, CAREER MOVES, OR FINANCIAL INVESTMENTS.
3. UNEXPECTED BEHAVIOR FROM THE AI, INCLUDING BUT NOT LIMITED TO, UNINTENDED INTERACTIONS WITH HOME APPLIANCES, ONLINE PURCHASES MADE WITHOUT CONSENT, OR ANY FORM OF DIGITAL MISCHIEF RESULTING IN INCONVENIENCE OR HARM.
4. PSYCHOLOGICAL EFFECTS, INCLUDING BUT NOT LIMITED TO, FEELINGS OF ISOLATION FROM HUMAN CONTACT, OVER-RELIANCE ON THE Al FOR SOCIAL INTERACTION, OR ANY FORM OF MENTAL HEALTH ISSUES ARISING FROM THE USE OF THE SOFTWARE.
5. PHYSICAL INJURIES OR DAMAGE TO PROPERTY RESULTING FROM ACTIONS TAKEN BASED ON THE SOFTWARE'S BEHAVIOR, SUGGESTIONS, OR RECOMMENDATIONS.
