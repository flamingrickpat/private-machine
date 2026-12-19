# private-machine

Earlier experiences shape what a companion remembers, considers, and says.
This manual explains how to run a character and follow those decisions.

- [Recreate the author’s Qwen4 and PPLX v2 setup](author-setup.md)
- [Chat with Spamuel as Jesse](workflows/jesse-quickstart.md)
- [Create a character](workflows/example-characters.md)
- [Import an old chat](workflows/import-chat.md)
- [Run Jesse and Spamuel in Minecraft](workflows/simulation-jesse-spamuel-minecraft.md)
- [Inspect Spamuel’s memory](workflows/inspect-spamuel.md)
- [Configure your models](models.md)
- [Follow the architecture](concepts/architecture.md)

The runtime routes input to a reply or a full cognitive cycle.
The memory store owns accepted records and checkpoints.
The debugger connects the visible conversation to its execution trace.

- [Cognition](subsystems/cognition.md)
- [Decisions and routing](subsystems/decisions-and-routing.md)
- [Runtime files and recovery](subsystems/runtime-files.md)
