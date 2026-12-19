"""Exercise the process-local body reservation and command locks."""
import asyncio
import threading
import unittest

from pm.context_render.turns import Role
from pm.host.durable_files import BodyBusy
from pm.host.mcp_listeners import serve_services
from workflows.dialogue_assistant.schemas import (
    AssistantFunctionCall, AssistantMessage, AssistantRequest, AssistantToolCall, McpEndpoint,
)
from workflows.dialogue_assistant.steps import execute_tool_calls
from workflows.minecraft_body.lease import BodyEpoch, BodyLeases, StaleEpoch
from workflows.minecraft_body.mcp_client import BODY_TOOL, MinecraftTransport, MinecraftTransportSettings
from workflows.minecraft_body.observation import MinecraftObservation
from workflows.public_speech.claim_review import capture_claim_request
from workflows.public_speech.public_context import PublicContext


class ObservationLeaseTests(unittest.IsolatedAsyncioTestCase):
    async def read_once(self, leases: BodyLeases, endpoint: str) -> None:
        async with leases.observation(endpoint, wait_seconds=1):
            with self.assertRaises(BodyBusy), leases.command(endpoint, wait=False):
                self.fail("A concurrent command displaced the read.")

    async def test_short_command_can_finish_while_observation_waits_on_the_same_loop(self) -> None:
        leases = BodyLeases()
        endpoint = "http://localhost:6767/mcp"
        with leases.command(endpoint):
            task = asyncio.create_task(self.read_once(leases, endpoint))
            await asyncio.sleep(0)
            self.assertFalse(task.done())
        await task
        with leases.command(endpoint, wait=False):
            self.assertTrue(task.done())

    async def test_local_contention_is_a_typed_mcp_failure_without_a_world_read(self) -> None:
        transport = MinecraftTransport(MinecraftTransportSettings(), None, leases=BodyLeases())
        public = PublicContext(companion_name="Spamuel", user_name="Jesse")
        request = AssistantRequest(companion_name="Spamuel", partner_name="Jesse", current_user_message="Look now.",
                                   tool_grant=[BODY_TOOL], public_context=public)
        function = AssistantFunctionCall(name=BODY_TOOL, arguments='{"include_ground":true}')
        call = AssistantMessage(role=Role.Assistant, tool_calls=[AssistantToolCall(id="look", function=function)])
        with serve_services({"observation": MinecraftObservation(transport).server()}, loopback_only=True) as listeners:  # pm-lint: allow PM005 -- scoped listener by service name
            server = McpEndpoint(url=listeners["observation"]["url"], provides_observations=True)
            with transport.leases.command(transport.settings.endpoint):
                result = await execute_tool_calls(call, request, [server])
        receipt, = result.receipts
        message, = result.messages
        self.assertFalse(receipt.succeeded)
        self.assertIsNone(receipt.observation)
        self.assertIn("locally", message.content)
        review = capture_claim_request("The rain stopped the reading.", public, [], [receipt.evidence()], None)
        assert review is not None
        self.assertIn("locally", review.facts[0].text)
        self.assertFalse(review.fresh_observation)
        self.assertIsNone(transport.latest)


class BodyLeaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.leases = BodyLeases()

    def test_second_actor_is_rejected_until_the_owner_finishes(self) -> None:
        leases = self.leases
        with leases.acquire("http://127.0.0.1:6767/mcp/", "first"):
            with self.assertRaises(BodyBusy):
                with leases.acquire("http://127.0.0.1:6767/mcp", "second"):
                    self.fail("A second actor obtained the avatar.")
            self.assertEqual(leases.owner("http://127.0.0.1:6767/mcp"), "first")
        with leases.acquire("http://127.0.0.1:6767/mcp", "second"):
            self.assertEqual(leases.owner("http://127.0.0.1:6767/mcp"), "second")

    def test_opportunistic_read_cannot_wait_on_or_displace_a_command(self) -> None:
        with (
            self.leases.command("http://127.0.0.1:6767/mcp"),
            self.assertRaises(BodyBusy),
            self.leases.command("http://localhost:6767/mcp/", wait=False),
        ):
            self.fail("A direct read displaced an active command.")
        with self.leases.command("http://localhost:6767/mcp/", wait=False):
            self.assertIsNone(self.leases.owner("http://127.0.0.1:6767/mcp"))

    def test_error_releases_ownership(self) -> None:
        leases = self.leases
        with self.assertRaises(ValueError):
            with leases.acquire("avatar", "first"):
                raise ValueError("The actor stopped before another action.")
        self.assertIsNone(leases.owner("avatar"))

    def test_same_owner_cannot_start_an_overlapping_session(self) -> None:
        leases = self.leases
        with leases.acquire("avatar", "first"):
            with self.assertRaises(BodyBusy):
                with leases.acquire("avatar", "first"):
                    self.fail("The session overlapped itself.")

    def test_same_owner_cannot_reuse_an_old_token(self) -> None:
        with self.leases.acquire("avatar", "same") as first:
            old = BodyEpoch(owner=first.owner, epoch=1, session=first.session)
            first.token = old
            self.leases.validate("avatar", old)
        with self.leases.acquire("avatar", "same") as second:
            second.token = BodyEpoch(owner=second.owner, epoch=2, session=second.session)
            with self.assertRaises(StaleEpoch):
                self.leases.validate("avatar", old)

    def test_other_thread_cannot_take_the_active_body(self) -> None:
        leases = self.leases
        denied = threading.Event()
        def contender() -> None:
            try:
                with leases.acquire("http://127.0.0.1:6767/mcp", "second"):
                    pass
            except BodyBusy:
                denied.set()
        with leases.acquire("http://localhost:6767/mcp/", "first"):
            thread = threading.Thread(target=contender)
            thread.start()
            thread.join(1)
            self.assertTrue(denied.is_set())

    def test_read_waits_between_commands_without_taking_ownership(self) -> None:
        leases = BodyLeases()
        entered = threading.Event()
        waiting = threading.Event()
        def read() -> None:
            waiting.set()
            with leases.command("avatar"):
                entered.set()
        with leases.acquire("avatar", "actor"):
            with leases.command("avatar"):
                thread = threading.Thread(target=read)
                thread.start()
                self.assertTrue(waiting.wait(1))
                self.assertFalse(entered.wait(0.1))
            thread.join(1)
            self.assertTrue(entered.is_set())
            self.assertEqual(leases.owner("avatar"), "actor")

    def test_cancelled_waiter_sends_no_command(self) -> None:
        from pm_workflows.runtime import WorkflowTerminated
        leases = BodyLeases()
        cancel, terminated = threading.Event(), threading.Event()
        def actor() -> None:
            try:
                with leases.command("avatar", cancel):
                    self.fail("A cancelled actor reached dispatch.")
            except WorkflowTerminated:
                terminated.set()
        with leases.command("avatar"):
            thread = threading.Thread(target=actor)
            thread.start()
            cancel.set()
            thread.join(1)
            self.assertTrue(terminated.is_set())
