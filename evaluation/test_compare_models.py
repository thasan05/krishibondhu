"""No real photos, labels or model replies: every value here is made up for the test."""

import asyncio
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import anthropic
import httpx2

import compare_models as cm


def result_line(crop, disease):
    return f'Made-up advice.\nRESULT: {{"crop": "{crop}", "disease": "{disease}"}}'


class FakeProvider:
    def __init__(self, name, replies):
        self.name = name
        self.replies = iter(replies)
        self.asked = []

    async def ask(self, prompt, image, media_type):
        self.asked.append((prompt, image, media_type))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return {"model": f"{self.name}-test", "reply": reply}


class CompareTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.photos = Path(folder.name) / "photos"
        self.out = Path(folder.name) / "out"
        for place in ("cropA/spot/1.jpg", "cropA/spot/2.PNG", "cropB/healthy/3.webp", "cropB/healthy/notes.txt"):
            path = self.photos / place
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"not a real photo")
        (self.photos / "cropB" / "rot").mkdir()

    def compare(self, first, second, **options):
        self.providers = [FakeProvider("one", first), FakeProvider("two", second)]
        summary = asyncio.run(cm.compare(self.photos, self.providers, self.out, **options))
        with open(self.out / "replies.csv", encoding="utf-8-sig", newline="") as file:
            return summary, list(csv.DictReader(file))

    def test_scores_both_models_on_the_same_photos_and_prompt(self):
        summary, rows = self.compare(
            [result_line("cropA", "spot"), result_line("cropB", "rot"), result_line("cropB", "healthy")],
            [result_line("cropA", "unknown"), result_line("CROPA", "Spot"), "a reply without the last line"],
        )
        self.assertIn("Photos scored: 3", summary)
        self.assertIn("| Crop correct | 2/3 | 2/3 |", summary)
        self.assertIn("| Crop and disease correct | 2/3 | 1/3 |", summary)
        self.assertIn("| Wrong disease | 1/3 | 0/3 |", summary)
        self.assertIn("| Said it could not tell | 0/3 | 1/3 |", summary)
        self.assertIn("| No usable answer | 0/3 | 1/3 |", summary)
        self.assertIn("Both correct: 0. Only one: 2. Only two: 1. Neither: 0.", summary)
        self.assertIn("| cropA/spot | 1/2 | 1/2 |", summary)
        self.assertIn("agronomist", summary)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["reply"], result_line("cropA", "spot"))
        self.assertEqual(rows[0]["agronomist_dosage_ok"], "")
        self.assertEqual(self.providers[0].asked, self.providers[1].asked)
        self.assertEqual([a[2] for a in self.providers[0].asked], ["image/jpeg", "image/png", "image/webp"])

    def test_the_prompt_is_the_apps_own_plus_the_choices(self):
        _, choices = cm.load_photos(self.photos)
        prompt = cm.build_prompt(choices)
        self.assertTrue(prompt.startswith(cm.app.DIAGNOSE_PROMPT))
        self.assertIn('{"crop": "cropB", "disease": "rot"}', prompt)

    def test_a_failed_request_leaves_the_photo_out_for_both(self):
        good = [result_line("cropA", "spot"), result_line("cropA", "spot"), result_line("cropB", "healthy")]
        summary, rows = self.compare(good, [cm.ApiError("made-up 429"), *good[1:]])
        self.assertIn("Photos scored: 2", summary)
        self.assertIn("1 photos left out", summary)
        self.assertEqual(rows[1]["outcome"], "api error")

    def test_limit(self):
        summary, _ = self.compare([result_line("cropA", "spot")], [result_line("cropA", "spot")], limit=1)
        self.assertIn("Photos scored: 1", summary)

    def test_the_last_result_line_counts(self):
        text = result_line("cropA", "spot") + "\n**RESULT:** `" + '{"crop": "cropB", "disease": "rot"}`'
        self.assertEqual(cm.parse_result(text), ("cropb", "rot"))
        for bad in ("", "RESULT: cropA", 'RESULT: {"crop": "cropA"}', 'RESULT: {"crop": 1, "disease": 2}'):
            with self.assertRaises(cm.NoAnswer):
                cm.parse_result(bad)

    def test_stops_on_an_empty_folder_or_a_huge_photo(self):
        with self.assertRaises(SystemExit):
            cm.load_photos(self.out)
        with mock.patch.object(cm, "MAX_PHOTO_BYTES", 3), self.assertRaises(SystemExit):
            cm.load_photos(self.photos)

    def test_missing_keys_stop_the_run_instead_of_using_demo_answers(self):
        with mock.patch.object(cm.app, "API_KEY", ""), mock.patch.dict(os.environ, clear=True):
            with self.assertRaises(SystemExit) as stopped:
                cm.main([str(self.photos)])
        self.assertIn("GEMMA_API_KEY, ANTHROPIC_API_KEY", str(stopped.exception))


class ProviderTest(unittest.TestCase):
    def ask_claude(self, status=200, **message):
        sent = []

        def answer(request):
            sent.append(json.loads(request.content))
            body = {
                "id": "msg_fake", "type": "message", "role": "assistant", "model": cm.CLAUDE_MODEL,
                "content": [{"type": "text", "text": "made-up reply"}], "stop_reason": "end_turn",
                "stop_sequence": None, "usage": {"input_tokens": 7, "output_tokens": 3}, **message,
            }
            return httpx2.Response(status, json=body)

        async def run():
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(answer)) as http:
                client = anthropic.AsyncAnthropic(api_key="fake", http_client=http, max_retries=0)
                return await cm.Claude(client).ask("made-up prompt", "aGk=", "image/png")

        return sent, run

    def test_claude_request(self):
        sent, run = self.ask_claude()
        result = asyncio.run(run())
        self.assertEqual(result["reply"], "made-up reply")
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (7, 3))
        self.assertNotIn("problem", result)
        self.assertEqual(
            sent[0],
            {
                "model": "claude-opus-5-6",
                "max_tokens": cm.CLAUDE_MAX_TOKENS,
                "output_config": {"effort": "medium"},
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
                    {"type": "text", "text": "made-up prompt"},
                ]}],
            },
        )

    def test_claude_refusal_and_cut_off_replies_are_not_answers(self):
        for reason in ("refusal", "max_tokens"):
            _, run = self.ask_claude(stop_reason=reason, content=[])
            self.assertEqual(asyncio.run(run())["problem"], reason)

    def test_claude_api_error(self):
        _, run = self.ask_claude(status=529)
        with self.assertRaises(cm.ApiError):
            asyncio.run(run())

    def test_gemma_uses_the_apps_own_call(self):
        generate = mock.AsyncMock(return_value="made-up reply")
        with mock.patch.object(cm.app, "_generate", generate), mock.patch.object(cm.app, "_resolved_model", "gemma-test"):
            result = asyncio.run(cm.Gemma().ask("made-up prompt", "aGk=", "image/png"))
        self.assertEqual(result, {"model": "gemma-test", "reply": "made-up reply"})
        self.assertEqual(
            generate.call_args.args[0],
            [{"role": "user", "parts": [
                {"text": "made-up prompt"}, {"inline_data": {"mime_type": "image/png", "data": "aGk="}},
            ]}],
        )
        with mock.patch.object(cm.app, "_generate", mock.AsyncMock(side_effect=cm.app.GemmaError("made-up"))):
            with self.assertRaises(cm.ApiError):
                asyncio.run(cm.Gemma().ask("p", "aGk=", "image/png"))


if __name__ == "__main__":
    unittest.main()
