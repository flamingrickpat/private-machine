"""Budget arithmetic and real worker ownership need no model substitute."""
import asyncio
from threading import Barrier, Event
import unittest

from concurrent.futures import ThreadPoolExecutor
from pm.llm.concurrency import wait_model_futures
from pm.llm.reasoning import ReasoningBudget
from pm.llm.reasoning import ReasoningOptions
from pm.llm.http_client import ModelError


class ReasoningTests(unittest.TestCase):
    def test_budget_uses_remaining_output_after_answer_reserve(self):
        budget = ReasoningBudget(fraction=0.1, ceiling_tokens=8192, input_margin_fraction=0)
        result = budget.generation(context_window=10000, input_tokens=5000, max_output_tokens=8000)
        self.assertEqual(result.max_tokens, 295)

    def test_provider_output_limit_and_ceiling_both_apply(self):
        budget = ReasoningBudget(fraction=0.1, ceiling_tokens=512, input_margin_fraction=0)
        self.assertEqual(budget.generation(context_window=1000000, input_tokens=1000,
            max_output_tokens=131072).max_tokens, 512)
        self.assertEqual(budget.generation(context_window=1000000, input_tokens=1000,
            max_output_tokens=4096).max_tokens, 204)

    def test_low_headroom_fails_without_truncating_input(self):
        with self.assertRaises(ModelError):
            ReasoningBudget(fraction=0.1).generation(context_window=4096, input_tokens=3000, max_output_tokens=4096)

    def test_disabled_budget(self) -> None:
        options = ReasoningBudget(fraction=0).generation(context_window=1, input_tokens=1, max_output_tokens=1)
        self.assertEqual(options, ReasoningOptions(enabled=False))

    def test_effort_levels_and_defaults_remain_explicit(self):
        for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            self.assertEqual(ReasoningOptions(effort=effort).effort, effort)

    def test_contradictory_controls_fail_instead_of_losing_a_setting(self):
        for controls in ({"max_tokens": 512, "effort": "low"},
                         {"enabled": False, "max_tokens": 512},
                         {"enabled": True, "effort": "none"},
                         {"max_tokens": True}, {"max_tokens": 0}):
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                ReasoningOptions.model_validate(controls)


class ParallelTests(unittest.TestCase):
    def test_real_calls_overlap_but_results_keep_input_order(self):
        barrier, second_finished, cancel = Barrier(2), Event(), Event()

        def operation(index: int) -> int:
            barrier.wait(timeout=3)
            if index == 0:
                if not second_finished.wait(3):
                    raise TimeoutError("The second worker never ran.")
            else:
                second_finished.set()
            return index

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(operation, index) for index in (0, 1)]
            self.assertEqual(wait_model_futures(jobs, cancel), [0, 1])
        self.assertFalse(cancel.is_set())

    def test_failure_cancels_and_joins_sibling_before_return(self) -> None:
        started, closed, cancel = Event(), Event(), Event()

        def operation(index: int) -> int:
            if index == 0:
                if not started.wait(3):
                    raise TimeoutError("The sibling never started.")
                raise ValueError("original worker failure")
            started.set()
            try:
                if not cancel.wait(3):
                    raise TimeoutError("The sibling was not cancelled.")
                raise asyncio.CancelledError
            finally:
                closed.set()

        with self.assertRaisesRegex(ValueError, "original worker failure"):
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(operation, index) for index in (0, 1)]
                wait_model_futures(jobs, cancel)
        self.assertTrue(closed.is_set())

    # TODO: Check that a cancelled workflow admits no new inference requests through its capacity pool.
