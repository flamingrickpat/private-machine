"""Run a player request through companion chat and verify the dig on a fresh Minecraft server."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
import unittest
from uuid import uuid4

from pydantic import AliasPath, BaseModel, Field

from pm.app.web_chat import MessagePage
from pm.utils.operating_system import OperatingSystem

from simulation.client import PMProcess
from simulation.personas import canon_home
from simulation.source import SimulationConfigOverrides, copy_simulation_config
from tests.live.minecraft_stack import MinecraftStack, autostart_enabled
from workflows.minecraft_project.acceptance import GoalEvidence
from workflows.minecraft_body.mcp_client import MinecraftTransport, MinecraftTransportSettings
from workflows.minecraft_body.world_text import WorldObservation
from workflows.minecraft_project.schemas import Point


class DigTarget(BaseModel):
    position: Point
    block_name: str


class PublicReply(BaseModel):
    action_id: str = Field(validation_alias=AliasPath("envelope", "payload", "action_id"))
    record_id: int = Field(validation_alias=AliasPath("envelope", "payload", "knoxel_id"))


class PlayerGameplayTests(unittest.TestCase):
    def test_player_dig_reaches_body_and_changes_requested_cell(self) -> None:
        source = Path(OperatingSystem.environment.get("PM_MODEL_CONFIG", "config.local.yaml"))
        if not source.is_file():
            self.fail(f"NOT RUN — missing prerequisite: chat and embedding configuration {source}")
        stack = MinecraftStack()
        if not autostart_enabled(stack.mcp_url):
            self.fail(f"NOT RUN — missing prerequisite: available isolated Minecraft test endpoint {stack.mcp_url}")
        self.addCleanup(stack.stop)
        stack.start()
        transport = MinecraftTransport(MinecraftTransportSettings(endpoint=stack.mcp_url), model=None)
        initial = transport.call("minecraft_observe", {"include_image": False})
        self.assertTrue(initial["ok"], initial)
        feet = WorldObservation.model_validate(initial["result"]).camera.block_position
        target: DigTarget | None = None
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            position = Point(x=feet.x + dx, y=feet.y - 1, z=feet.z + dz)
            cell = transport.call("minecraft_inspect_block", {"position": position.model_dump()})
            if cell["ok"]:
                candidate = DigTarget.model_validate(cell["result"])
                if candidate.block_name in {"grass_block", "dirt", "sand"}:
                    target = candidate
                    break
        self.assertIsNotNone(target, "Test world needs an adjacent hand-mineable block")
        assert target is not None
        root = Path(".runtime/live-minecraft-player") / uuid4().hex
        home = root / "persona"
        canon_home(home, config=source)
        config = root / "model.yaml"
        copy_simulation_config(source, config, SimulationConfigOverrides(body_url=stack.mcp_url,
                                                                       participant_runtime=home / "runtime"))
        player = PMProcess("primary", home.resolve(), str(config.resolve()), root / "endpoint.json",
                           minecraft_mcp_url=stack.mcp_url)
        self.addCleanup(player.close)
        player.launch(datetime.now(timezone.utc).isoformat())
        point = target.position
        goal = (f"Please mine the {target.block_name} at ({point.x}, {point.y}, {point.z}) "
                "in Minecraft now and tell me what you collected.")
        ack = player.post("/v1/chat/completions", {"user": "Jesse", "delivery_id": "one-dig",
                          "messages": [{"role": "user", "content": goal}]})
        self.assertEqual(ack["status"], "accepted")
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            player.state()
            path = next(home.glob("runtime/managed_tasks/*/outbox/goal-evidence.json"), None)
            if path is not None:
                evidence = GoalEvidence.model_validate_json(path.read_bytes())
                self.assertTrue(evidence.verified(), evidence)
                after = transport.call("minecraft_inspect_block", {"position": point.model_dump()})
                self.assertEqual(DigTarget.model_validate(after["result"]), DigTarget(position=point, block_name="air"))
                break
            time.sleep(1)
        else:
            self.fail(f"No whole-goal completion within ten minutes. Evidence: {root.resolve()}")
        run_id = path.parent.parent.name
        with (home / "runtime/telemetry.jsonl").open(encoding="utf-8") as stream:
            while time.monotonic() < deadline:
                player.state()
                position = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(position)
                    time.sleep(0.5)
                    continue
                if '"dialogue.reply"' not in line or f'task-reply:{run_id}:' not in line:
                    continue
                reply = PublicReply.model_validate_json(line)
                if reply.action_id.startswith(f"task-reply:{run_id}:"):
                    response = player.http.get(player.url + "/api/messages", params={"after": reply.record_id - 1})
                    response.raise_for_status()
                    page = MessagePage.model_validate(response.json())
                    self.assertTrue(any(message.id == reply.record_id and message.from_companion and message.text.strip()
                                        for message in page.messages))
                    return
        self.fail(f"The body finished but no terminal report reached player chat. Evidence: {root.resolve()}")
