"""Check exact-source typography repair.

These inputs check quotation mechanics, not a model's judgment or accuracy.
"""
import unittest

from dev.work_items.alpha.a18b.review import exact_quote_span


class CognitiveQuotationTests(unittest.TestCase):
    # TODO: Map the reviewer's typographic substitutions back to exact spans in a current captured source.

    def test_words_and_order_cannot_change(self):
        for source, attempted in (("not ready", "never ready"),
                                  ("I am ready.", "I am very ready"), ("red green", "green red")):
            with self.subTest(attempted=attempted):
                self.assertIsNone(exact_quote_span(source, attempted))

    def test_excerpt_case_is_restored_from_the_original_source(self):
        self.assertEqual(exact_quote_span("I am ready.", "i am ready"), "I am ready")
        self.assertEqual(exact_quote_span("The bee is lost.", "the bee is lost"), "The bee is lost")
        self.assertIsNone(exact_quote_span("Polish paint; polish paint.", "POLISH PAINT!"))

    def test_repair_rejects_ambiguous_normalized_spans(self):
        self.assertIsNone(exact_quote_span("ready, now. ready - now.", "ready; now!"))
        self.assertIsNone(exact_quote_span("ready", "!!!"))
        self.assertIsNone(exact_quote_span("ready", ""))

    def test_verbatim_quote_is_unchanged(self):
        quote = "ready, now."
        self.assertEqual(exact_quote_span("ready, now. ready, now.", quote), quote)
