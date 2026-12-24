"""Assistant dialogue contract tests.

The completion tool is a deterministic scripted sequence at the tool boundary.
This tests the real message builder, tool loop, denial, and receipt logic. Live
model behavior is covered separately in ``tests/live``.
"""
from __future__ import annotations



import json
from contextlib import redirect_stdout
from io import StringIO
import threading
from pathlib import Path
import unittest

from pm_workflows.runtime import WorkflowRuntime

from pm.runs.workflow_runner import PROJECT_ROOT, WorkflowRequest, WorkflowRunner, WorkflowStatus
from workflows.minecraft_body.mcp_client import MinecraftTransport, MinecraftTransportSettings
from pm.llm.prompt_encoding import OpenAIChatEncoder
from workflows.dialogue_assistant import steps
from workflows.dialogue_assistant.schemas import (
    AssistantFunctionCall,
    AssistantMessage,
    AssistantReport,
    AssistantRequest,
    AssistantToolCall,
    ToolDescriptor,
    ToolReceipt,
)
from pm.memory.bash_view import MemoryBashEnvironment
from workflows.public_speech.public_context import PublicContext

MANIFEST = PROJECT_ROOT / "workflows" / "dialogue_assistant" / "dialogue_assistant.workflow.md"


def example_request(**overrides) -> AssistantRequest:
    values = dict(
        companion_name="Spamuel",
        partner_name="Jesse",
        character_card="An acerbic, loyal companion.",
        abilities="- Cannot see, cannot move.",
        time="An ordinary evening.",
        prior_dialogue=[
            AssistantMessage(role="user", content="hey"),
            AssistantMessage(role="assistant", content="oh, you again"),
        ],
        current_user_message="did you start that task?",
        memories=["*(Fact: the task list is empty)*"],
        workspace="idle",
        tools=[
            ToolDescriptor(name="managed_start", description="Start a run."),
            ToolDescriptor(name="managed_status", description="Read a run."),
        ],
        tool_grant=["managed_start", "managed_status"],
    )
    values.update(overrides)
    return AssistantRequest(**values)


def completion(*messages) -> dict:
    return {"choices": [{"message": dict(messages[0])}]}


class MessageTests(unittest.TestCase):
    def test_context_calls_surround_conversation(self) -> None:
        messages = steps.build_messages(example_request(), steps.load_prompts())
        self.assertEqual(
            [message.role for message in messages],
            ["system", "user", "assistant", "tool", "assistant", "user", "assistant", "tool"],
        )
        self.assertIn("Spamuel", messages[0].content)
        self.assertIn("Cannot see", messages[0].content)
        self.assertEqual("get_history", messages[2].tool_calls[0].function.name)
        self.assertEqual(messages[2].tool_calls[0].id, messages[3].tool_call_id)
        self.assertEqual("oh, you again", messages[4].content)
        self.assertEqual("did you start that task?", messages[5].content)
        self.assertEqual("get_gwt_content", messages[6].tool_calls[0].function.name)
        self.assertEqual(messages[6].tool_calls[0].id, messages[7].tool_call_id)
        self.assertIn("idle", messages[7].content)

    def test_tool_schemas_are_function_shaped(self):
        schemas = steps.tool_schemas(example_request())
        self.assertEqual(schemas[0].type, "function")
        self.assertEqual(schemas[0].function.name, "managed_start")

    def test_prior_tool_structure_is_preserved(self):
        request = example_request(prior_dialogue=[
            AssistantMessage(role="assistant", content="", tool_calls=[
                {"id": "c1", "function": {"name": "managed_status", "arguments": "{}"}},
            ]),
            AssistantMessage(role="tool", content='{"state": "completed"}', tool_call_id="c1"),
        ])
        messages = steps.build_messages(request, steps.load_prompts())
        self.assertEqual(messages[1].role, "assistant")
        self.assertEqual(messages[1].tool_calls[0].function.name, "managed_status")
        self.assertEqual(messages[2].role, "tool")
        self.assertEqual(messages[2].tool_call_id, "c1")

    def test_wire_message_drops_empty_tool_fields(self):
        plain = OpenAIChatEncoder().message(steps.completion_turns([AssistantMessage(role="user", content="hi")])[0])
        self.assertEqual(plain, {"role": "user", "content": "hi"})
        tool = AssistantToolCall(id="c1", function=AssistantFunctionCall(name="managed_list", arguments="{}"))
        message = AssistantMessage(role="assistant", content="", tool_calls=[tool])
        call = OpenAIChatEncoder().message(steps.completion_turns([message])[0])
        self.assertIn("tool_calls", call)
        self.assertEqual(call["content"], "")
        result = OpenAIChatEncoder().message(steps.completion_turns([AssistantMessage(role="tool", content="[]", tool_call_id="c1")])[0])
        self.assertEqual(result, {"role": "tool", "content": "[]", "tool_call_id": "c1"})

    def test_wire_messages_never_contains_empty_tool_calls(self):
        messages = steps.build_messages(example_request(), steps.load_prompts())
        for message in OpenAIChatEncoder().encode(steps.completion_turns(messages))["messages"]:
            self.assertNotEqual(message.get("tool_calls"), [])


class ClaimTests(unittest.TestCase):
    def test_management_claim_needs_a_receipt(self):
        unsupported = steps.unsupported_management_claims(
            "I started the task for you.", [],
        )
        self.assertEqual(unsupported, ["started the task"])
        supported = steps.unsupported_management_claims(
            "I started the task for you.",
            [ToolReceipt(tool_call_id="c", name="managed_start", executed=True)],
        )
        self.assertEqual(supported, [])

    def test_denied_receipt_does_not_support_a_claim(self):
        denied = ToolReceipt(
            tool_call_id="c", name="managed_start", executed=False, error="denied",
        )
        self.assertIn(
            "started the task",
            steps.unsupported_management_claims("I started the task.", [denied]),
        )


class RepairTests(unittest.TestCase):
    """The correction loop in ``review_and_revise``. No kernel, no endpoint.

    These tests fix three rules. A blocked draft returns with its block reason.
    A repair call never carries tools. Ten follow-ups on one conversation, then
    the retained transcript alone.
    """

    def request(self) -> AssistantRequest:
        return AssistantRequest(
            companion_name="Spamuel", partner_name="Jesse",
            current_user_message="did you clear the floor?",
            # A terminal receipt carries the support for what already happened,
            # so the Python claim check stands aside and the review decides.
            public_context=PublicContext(companion_name="Spamuel", user_name="Jesse",
                                         task_receipt={"state": "failed"}),
        )

    def transcript(self) -> list[AssistantMessage]:
        return [
            AssistantMessage(role="user", content="did you clear the floor?"),
            AssistantMessage(role="assistant", content="", tool_calls=[
                {"id": "c1", "type": "function",
                 "function": {"name": "managed_status", "arguments": "{}"}},
            ]),
            AssistantMessage(role="tool", content='{"state": "failed"}', tool_call_id="c1"),
        ]

    def revise(self, drafts: list[str], blocked: list[bool]):
        """Run the loop over scripted drafts and scripted review verdicts."""
        calls: list[tuple] = []
        verdicts = list(blocked)

        async def complete(messages, tools=None, **generation):
            calls.append((messages, tools))
            return completion({"content": drafts[len(calls)]})

        async def review(messages, **generation):
            block = verdicts.pop(0)
            return json.dumps({"judgment": "block" if block else "accept",
                               "reason": "claimed a cleared floor" if block else "states the failure",
                               "false_task_result": block})

        output = StringIO()
        with redirect_stdout(output):
            text, spoken, trail = steps.review_and_revise(
                self.request(), drafts[0], self.transcript(), [], steps.load_prompts(), complete, review)
        return text, spoken, trail, calls, output.getvalue()

    def test_a_blocked_draft_returns_with_its_reason_and_its_tools_are_gone(self):
        text, spoken, trail, calls, output = self.revise(
            ["The floor is clear.", "Nothing got cleared. The run failed."], [True, False])
        self.assertEqual(text, "Nothing got cleared. The run failed.")
        self.assertFalse(spoken.false_task_result)
        self.assertEqual(spoken.reason, "states the failure")
        # One rejected draft, one repair call, and no tool grant on it.
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], [])
        roles = [turn.role.value for turn in calls[0][0]]
        self.assertEqual(roles[-2:], ["assistant", "user"])
        self.assertEqual(calls[0][0][-2].content.text, "The floor is clear.")
        self.assertIn("claimed a cleared floor", calls[0][0][-1].content.text)
        # The tool call and its real result stay in the repair context.
        self.assertIn("tool", roles)
        self.assertEqual([(item.role, item.content) for item in trail], [
            ("assistant", "The floor is clear."),
            ("user", steps.load_prompts()["rejected_reply_recovery"].format(reason="claimed a cleared floor")),
        ])
        self.assertIn("Reply rejected (attempt 1): claimed a cleared floor", output)
        self.assertIn("Reply accepted after 2 attempts", output)

    def test_repair_renders_only_the_current_diagnostic(self) -> None:
        from pm.context_render.prompt import RenderSettings
        from workflows.dialogue_assistant.rendering import AssistantContinuationInput, render_assistant_continuation

        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=2048)
        messages = (AssistantMessage(role="user", content="Did the task finish?"),)
        for attempt in range(1, 26):
            problem = f"Missing evidence for claim {attempt}."
            repair = AssistantContinuationInput(messages=messages, tools=(), problem=problem,
                                                rejected_answer="The task finished.")
            rendered = render_assistant_continuation(repair, settings)
            self.assertEqual(len(rendered.turns), 2)
            self.assertEqual(rendered.turns[0].content.text, messages[0].content)
            self.assertIn(problem, rendered.turns[1].content.text)
            self.assertNotIn(repair.rejected_answer, rendered.turns[1].content.text)

    def test_a_management_claim_without_a_receipt_is_blocked_the_same_way(self):
        request = AssistantRequest(
            companion_name="Spamuel", partner_name="Jesse", current_user_message="did you start it?",
            public_context=PublicContext(companion_name="Spamuel", user_name="Jesse"),
        )
        calls: list[tuple] = []

        async def complete(messages, tools=None, **generation):
            calls.append((messages, tools))
            return completion({"content": "No run started, Jesse. The list is empty."})

        async def review(messages, **generation):
            # The agentic review accepts the claim. The Python receipt check
            # still has to block it.
            return '{"judgment": "accept", "reason": "in character", "false_task_result": false}'

        output = StringIO()
        with redirect_stdout(output):
            text, _spoken, _trail = steps.review_and_revise(
                request, "I started the task already.", self.transcript(),
                [], steps.load_prompts(), complete, review)
        self.assertEqual(text, "No run started, Jesse. The list is empty.")
        self.assertIn("unsupported management claim: started the task", output.getvalue())
        self.assertEqual(calls[0][1], [])


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(".runtime/w6-direct-tests")
        self.root.mkdir(parents=True, exist_ok=True)
        self.calls: list[tuple] = []

    def _run(self, script, request: AssistantRequest, extra_tools: dict | None = None):
        responses = list(script)

        async def assistant_complete(messages, tools=None, **generation):
            return responses.pop(0)

        direct = {
            "managed_status": lambda run_id: {"run_id": run_id, "state": "completed"},
            "managed_terminate": lambda run_id: {"forbidden": True},
            "managed_start": lambda **kwargs: {"run_id": "new", "state": "accepted"},
            "managed_list": lambda: [],
            "managed_update": lambda run_id, instructions, request_id="": {"run_id": run_id},
            "managed_answer": lambda run_id, question_id, answer: {"run_id": run_id},
            "ghost_get": lambda knoxel_id: {},
            "ghost_search": lambda query: [],
            "ghost_gwt": lambda tick_id: {},
        }
        direct.update(extra_tools or {})
        # Keep the new manifest grant connected to the real client. These
        # retained dialogue fixtures do not execute the Minecraft read.
        minecraft = MinecraftTransport(MinecraftTransportSettings(), model=None).call
        direct["minecraft_observe"] = lambda include_image=False: minecraft("minecraft_observe", {"include_image": include_image})
        environment = MemoryBashEnvironment({}, {}, "read")
        runtime = WorkflowRuntime(
            environment=environment,
            stop_event=threading.Event(),
            tools={"assistant_complete": assistant_complete, "public_complete": assistant_complete, **direct},
            propagate_python_errors=True,
        )
        runner = WorkflowRunner(MANIFEST, self.root, namespace="assistant")
        result = runner.invoke(WorkflowRequest("assistant-1", request.model_dump(mode="json")), runtime)
        self.assertEqual(result.status, WorkflowStatus.Completed)
        return AssistantReport.model_validate(result.report)

    def test_allowed_tool_runs_and_result_reaches_the_transcript(self):
        request = example_request(current_user_message="status?")
        report = self._run([
            completion({
                "content": "",
                "tool_calls": [{
                    "id": "c1", "type": "function",
                    "function": {"name": "managed_status", "arguments": '{"run_id": "r1"}'},
                }],
            }),
            completion({"content": "The run is completed, per the record."}),
        ], request)
        self.assertEqual(len(report.tool_receipts), 1)
        self.assertTrue(report.tool_receipts[0].executed)
        tool_message = next(m for m in report.messages if m.role == "tool")
        self.assertIn("completed", tool_message.content)
        self.assertEqual(report.final_text, "The run is completed, per the record.")

    def test_denied_tool_does_not_run(self):
        request = example_request(tool_grant=["managed_status"])
        report = self._run([
            completion({
                "content": "",
                "tool_calls": [{
                    "id": "c1", "type": "function",
                    "function": {"name": "managed_terminate", "arguments": '{"run_id": "r1"}'},
                }],
            }),
            completion({"content": "I did not do that."}),
        ], request)
        receipt = report.tool_receipts[0]
        self.assertFalse(receipt.executed)
        self.assertIn("not granted", receipt.error)
        self.assertEqual(report.final_text, "I did not do that.")

    def test_tool_turn_budget_ends_with_a_text_result(self):
        request = example_request(max_tool_turns=2)
        tool_call = {
            "content": "",
            "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "managed_status", "arguments": '{"run_id": "r1"}'},
            }],
        }
        report = self._run([
            completion(tool_call),
            completion(tool_call),
            completion({"content": "I stopped looping and answered."}),
        ], request)
        self.assertEqual(report.final_text, "I stopped looping and answered.")
        # Only the first, allowed call produced a receipt.
        self.assertEqual(len(report.tool_receipts), 1)


# TODO: Verify an empty or repaired reply retains completed tool receipts without repeating actions.
# TODO: Check unverified management and task claims are corrected before a reply reaches the bus.


if __name__ == "__main__":
    unittest.main()
