"""Use the real process-local admission gate to verify memory yields every slot."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pm.llm.concurrency import InferenceAdmission, InferenceRole, inference_admission, inference_role


class MemoryAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_file_lock_blocks_an_independent_queue_until_release(self) -> None:
        with TemporaryDirectory() as folder:
            lock_path = Path(folder) / "chat.lock"
            first = InferenceAdmission(1, lock_path)
            second = InferenceAdmission(1, lock_path)
            order: list[InferenceRole] = []
            async with first.slot():
                waiting = asyncio.create_task(self.take_slot(second, InferenceRole.Interaction, order))
                await asyncio.sleep(0.1)
                self.assertFalse(waiting.done())
                waiting.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await waiting
                self.assertEqual(order, [])
            await asyncio.wait_for(self.take_slot(second, InferenceRole.Triage, order), timeout=2)
            self.assertEqual(order, [InferenceRole.Triage])

    async def test_second_client_cannot_reopen_an_occupied_single_slot(self) -> None:
        endpoint = "http://admission.test/v1"
        admission = inference_admission(endpoint, max_concurrent_requests=1)
        order: list[InferenceRole] = []
        async with admission.slot():
            for limit in (8, 9999, 0, None):
                shared = inference_admission(endpoint, max_concurrent_requests=limit)
                self.assertIs(shared, admission)
                self.assertEqual(shared.max_concurrent_requests, 1)
            waiting = asyncio.create_task(self.take_slot(shared, InferenceRole.Interaction, order))
            await asyncio.sleep(0)
            self.assertFalse(waiting.done())
        await asyncio.wait_for(waiting, timeout=2)
        self.assertEqual(order, [InferenceRole.Interaction])

    async def take_slot(self, admission: InferenceAdmission, role: InferenceRole,
                        order: list[InferenceRole]) -> None:
        with inference_role(role):
            async with admission.slot():
                order.append(role)

    async def test_foreground_and_private_calls_queued_after_memory_receive_the_next_slot(self) -> None:
        admission = InferenceAdmission(max_concurrent_requests=1)
        order: list[InferenceRole] = []
        async with admission.slot():
            pending: list[asyncio.Task[None]] = []
            for role in (InferenceRole.Reconsolidation, InferenceRole.Private, InferenceRole.Cognition,
                         InferenceRole.Interaction, InferenceRole.Critical, InferenceRole.Triage):
                pending.append(asyncio.create_task(self.take_slot(admission, role, order)))
                await asyncio.sleep(0)
        for task in pending:
            await task
        self.assertEqual(order, [InferenceRole.Triage, InferenceRole.Critical, InferenceRole.Interaction,
                                 InferenceRole.Private, InferenceRole.Cognition, InferenceRole.Reconsolidation])
