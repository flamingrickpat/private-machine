# Alpha

The October review tools and the [month-long simulation record](simulation-month.md) predate the [Beta plan](../beta/beta.md). They remain useful for inspecting cases and reproducing development checks. Current plans and outcomes belong in the [Kanban board](../../kanban/board.json).

## Review a conversation

[A18B](a18b/AGENTS.md) defines a set of [scenarios](a18b/scenarios.yaml). Its [runner](a18b/runner.py) uses the [conversation harness](conversation_review.py) and [evidence writer](shared/evidence.py). The [saved-packet replay](a18b/review_replay.py) tests a reviewer on captured evidence.

From the repository root, list the case inventory without starting a simulation or contacting a model.

```powershell
python -m dev.work_items.alpha.a18b list
```

## Check the simulator

The [K002 harness](../../../docs/work_items/k002/index.md) covers [actor immersion](k002/actor_immersion.py), [checkpoint recovery](k002/recovery.py) and [MCP recovery](k002/mcp_recovery.py). Run each module with `--help` to see its required inputs. Real checks can start processes, exercise services or use paid inference.
