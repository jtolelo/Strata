"""A spent thinking budget on DeepSeek-V4.1-Flash-1214: the next turn's history continues the stream the engine holds.

The template writes an answer as the reasoning + `</think>` + the answer (a call's block after a blank line), with no line break of its own
around the tag.  The Qwen form's wrap-up (`...answer.\\n</think>\\n\\n`) put tokens into the stream that the next turn's history never renders.
No engine, no tokenizer: the text goes through the real parser and Service.render_prompt with the vendored template.

    python -m unittest serve.test_ds41_wrap_up
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import dsml, frontend as FE, server  # noqa: E402
from serve.server_parts.base import REASONING_WRAP_UP  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "run", "description": "Run a command",
                                           "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}]
FIRST = [{"role": "user", "content": "Which is larger, 17*23 or 19*21?"}]
THOUGHT = "17*23 = 391 and 19*21 = 399, so the second one is larger. Let me check 19*21 once more: 20*21 = 420"
ANSWER = "19×21 = 399 is larger than 17×23 = 391."
CALL = '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="run">\n<｜DSML｜ parameter name="cmd" string="true">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'


class Ds41WrapUp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct = FE.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def setUp(self):
        self.addCleanup(FE.use_family, None)
        svc = object.__new__(server.Service)
        svc.hy4 = svc.inkling = svc.muse = False
        svc.effort_end = ""
        svc.template, svc.stop_ids, svc.think_end, svc.tok = self.ct, set(), server.THINK_END, None
        from unittest import mock
        with mock.patch.object(server.dsv41_kind, "end_ids", return_value={1}):
            svc.set_family("deepseek41")
        self.svc = svc

    def next_turn(self, wrap, answer):
        """(the text the engine holds after the wrapped-up reply, the next turn's prompt from what the client got back)"""
        prompt = self.svc.render_prompt(FIRST, TOOLS, {})
        parser = dsml.DsmlOutputParser(thinking=True, tools=[t["function"] for t in TOOLS])
        text, evs = THOUGHT + wrap + answer, []
        for i in range(0, len(text), 7):
            evs += parser.feed(text[i:i + 7])
        evs += parser.finish("stop")
        reasoning = "".join(e.text or "" for e in evs if e.kind == "reasoning")
        content = "".join(e.text or "" for e in evs if e.kind == "content")
        msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
        calls = [e.call for e in evs if e.kind == "tool_call"]
        if calls:
            msg["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls]
        after = {"role": "tool", "tool_call_id": "c1", "content": "a.txt"} if calls else {"role": "user", "content": "Thanks."}
        return prompt + THOUGHT + wrap + answer, self.svc.render_prompt(FIRST + [msg, after], TOOLS, {})

    def test_the_next_turn_continues_the_wrap_up(self):
        stream, nxt = self.next_turn(self.svc.wrap_up_text(None), ANSWER)
        self.assertTrue(nxt.startswith(stream), nxt)

    def test_a_call_after_the_wrap_up_continues_too(self):
        stream, nxt = self.next_turn(self.svc.wrap_up_text(None), CALL)
        self.assertTrue(nxt.startswith(stream), nxt)

    def test_the_qwen_form_broke_the_next_turn(self):
        stream, nxt = self.next_turn(REASONING_WRAP_UP, ANSWER)
        self.assertFalse(nxt.startswith(stream))


if __name__ == "__main__":
    unittest.main()
