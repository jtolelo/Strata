"""strata-dsv41's loop guard ends a thinking that says the same over and over (DONE "length" before max_tokens): the server closes the
thinking and lets the model answer, once, instead of an empty reply.  No engine: the stub of test_thinking_hold.

    python -m unittest serve.test_ds41_loop_guard
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import test_thinking_hold as H  # noqa: E402

LOOP = "Need the sum. Need the list. " * 200


class GuardEngine(H.WindowEngine):
    """Ends a pass after `guard` tokens while the thinking loops, as the engine's guard does."""
    guard, always = 300, False

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        cut = self.guard if self.always or not self.passes else max_new
        return super().generate(ids, min(max_new, cut), sampling, cancel, embeddings)


class LoopGuard(H.HoldCase):
    def start(self, dsv41=True, **kw):
        plain, H.WindowEngine = H.WindowEngine, GuardEngine
        try:
            super().start(thought=LOOP, **kw)
        finally:
            H.WindowEngine = plain
        self.svc.dsv41 = dsv41

    def test_the_model_answers_after_the_guard(self):
        self.start()
        reasoning, content = self.chat(max_tokens=2000)
        self.assertEqual(content, GuardEngine.ANSWER)
        self.assertTrue(reasoning.startswith(LOOP[:300]))
        first, second = self.engine.passes
        self.assertEqual(second["read"], len(self.engine.wrap) + 1)      # the thinking is not read again

    def test_max_tokens_reached_stays_length(self):
        self.start()
        self.engine.guard = 10 ** 6
        self.assertFalse(self.chat(max_tokens=250)[1])
        self.assertEqual(len(self.engine.passes), 1)

    def test_only_once(self):
        self.start()
        self.engine.always, self.engine.guard = True, 10
        self.chat(max_tokens=2000)
        self.assertEqual(len(self.engine.passes), 2)

    def test_other_engines_are_unchanged(self):
        self.start(dsv41=False)
        self.assertFalse(self.chat(max_tokens=2000)[1])
        self.assertEqual(len(self.engine.passes), 1)


if __name__ == "__main__":
    unittest.main()
