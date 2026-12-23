"""Run with: python -m unittest test_app

Gemma is replaced by a stand-in here: no key is needed and no request leaves the computer.
"""

import re
import unittest
from unittest import mock

import httpx
from fastapi.testclient import TestClient

import app

CHIPS = re.findall(r'class="chip">(.+?)<', (app.STATIC_DIR / "index.html").read_text(encoding="utf-8"))


def titles(question):
    return [doc["file"] for doc in app.retrieve(question)]


class RetrievalTest(unittest.TestCase):
    def test_a_named_crop_brings_only_its_own_docs(self):
        self.assertEqual(titles("আলুর মড়ক ঠেকাতে কী স্প্রে করব?"), ["potato.md"])
        self.assertEqual(titles("টমেটোর পাতা কুঁকড়ে যাচ্ছে কেন?"), ["tomato.md"])
        self.assertEqual(set(titles("বিঘা প্রতি ধানে কত সার লাগে?")), {"rice.md", "soil_fertilizer.md"})

    def test_both_ways_to_type_the_same_letter_find_the_same_docs(self):
        one = "ইউরি\u09af\u09bcা কখন দেব"
        other = one.replace("\u09af\u09bc", "\u09df")
        self.assertIn("soil_fertilizer.md", titles(one))
        self.assertEqual(titles(one), titles(other))


class DemoTest(unittest.TestCase):
    def test_a_sample_is_only_shown_for_its_own_crop(self):
        shown = {
            "ধানের পাতায় বাদামি দাগ, কী করব?": "ব্লাস্ট",
            "আলুর মড়ক ঠেকাতে কী স্প্রে করব?": "লেট ব্লাইট",
            "বিঘা প্রতি ধানে কত সার লাগে?": "ইউরিয়া: ২৫",
        }
        self.assertEqual(len(CHIPS), 5)
        for chip in CHIPS:
            with self.subTest(chip):
                self.assertIn(shown.get(chip, app.DEMO_DEFAULT), app.demo_answer(chip))
        self.assertIn(app.DEMO_DEFAULT, app.demo_answer("পেঁয়াজের পাতা পচা রোগ"))


class GemmaTest(unittest.TestCase):
    def ask(self, handler):
        self.sent = []

        def record(request):
            self.sent.append(request)
            return handler(request)

        real = httpx.AsyncClient
        client = lambda **options: real(transport=httpx.MockTransport(record), **options)
        with mock.patch.object(app, "API_KEY", "fake"), mock.patch.object(app, "_resolved_model", None), \
                mock.patch.object(app.httpx, "AsyncClient", client):
            return TestClient(app.app).post("/api/chat", json={"message": "ধান"})

    @staticmethod
    def reply(parts, reason="STOP"):
        return httpx.Response(200, json={"candidates": [{"content": {"parts": parts}, "finishReason": reason}]})

    def test_thinking_is_not_shown_to_the_farmer(self):
        response = self.ask(lambda _: self.reply([{"text": "Hidden", "thought": True}, {"text": "ক"}, {"text": "খ"}]))
        self.assertEqual(response.json()["reply"], "কখ")

    def test_falls_back_to_the_next_model_and_names_it(self):
        def handler(request):
            missing = app.MODEL_CANDIDATES[0] in request.url.path
            return httpx.Response(404) if missing else self.reply([{"text": "ক"}])

        self.assertEqual(self.ask(handler).json()["model"], app.MODEL_CANDIDATES[1])
        self.assertEqual(len(self.sent), 2)

    def test_a_cut_off_answer_says_so(self):
        response = self.ask(lambda _: self.reply([{"text": "ক"}], "MAX_TOKENS"))
        self.assertEqual(response.json()["reply"], "ক" + app.CUT_OFF_NOTE)

    def test_failures_give_a_plain_message(self):
        def slow(_):
            raise httpx.ReadTimeout("made-up")

        only_thinking = lambda _: self.reply([{"text": "", "thought": True}], "MAX_TOKENS")
        for handler in (slow, only_thinking, lambda _: httpx.Response(429, text="made-up quota text")):
            response = self.ask(handler)
            self.assertEqual((response.status_code, response.json()), (502, {"error": app.FAILED}))


if __name__ == "__main__":
    unittest.main()
