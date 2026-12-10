"""Checks of the web service (app/server.py) with the tiny model; no download, no network.

    python -m unittest tests.test_server -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.inference  # noqa: E402
from src.model import build_model  # noqa: E402
from tests.test_inference import TINY, tone  # noqa: E402

torch.manual_seed(0)
with mock.patch.object(src.inference, "load_detector", lambda *a, **k: build_model(TINY).eval()):
    from app import server  # noqa: E402  (app/app.py gets the tiny model instead of F-01)

import gradio as gr  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.inference import wav_bytes  # noqa: E402


def upload(data, name="clip.wav"):
    return {"file": (name, data, "audio/wav")}


class Bot:
    """Records what the webhook would send; download returns a fixed clip."""

    def __init__(self, data=b""):
        self.sent, self.data = [], data

    def send(self, chat_id, text, reply_to=None):
        self.sent.append(text)

    def download(self, file_id):
        return self.data

    def send_photo(self, chat_id, png, caption):
        self.photo = png
        self.sent.append(caption)


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(server.app)
        cls.clip = wav_bytes(*tone(3.0))

    def setUp(self):
        server.LIMIT.limit, server.LIMIT.count, server.LIMIT.day = 0, 0, None

    def test_healthz(self):
        for path in ("/health", "/healthz"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"status": "ok", "model": "F-01", "requests_today": 0, "daily_limit": 0})

    def test_docs_redirect(self):
        for path in ("/docs", "/redoc"):
            response = self.client.get(path, follow_redirects=False)
            self.assertEqual((response.status_code, response.headers["location"]), (307, "/api/docs"))
        self.assertEqual(self.client.get("/api/docs").status_code, 200)

    def test_openapi_schema(self):
        schema = self.client.get("/api/openapi.json").json()
        responses = schema["paths"]["/api/predict"]["post"]["responses"]
        ok = responses["200"]["content"]["application/json"]["schema"]
        self.assertEqual(ok["$ref"], "#/components/schemas/PredictResponse")
        model = schema["components"]["schemas"]["PredictResponse"]
        self.assertEqual(set(model["required"]), {"verdict", "p_fake", "threshold", "uncertain_band", "duration_s",
                                                  "model", "processing_seconds"})
        self.assertEqual(model["properties"]["verdict"]["enum"], ["likely real", "uncertain", "likely AI-generated"])
        self.assertTrue(model["examples"])
        for status in ("400", "415", "422", "429"):
            self.assertIn(status, responses)
        explain = schema["paths"]["/api/explain"]["post"]["responses"]["200"]["content"]
        self.assertEqual(explain["application/json"]["schema"]["$ref"], "#/components/schemas/ExplainResponse")
        self.assertIn("image/png", explain)
        for name in ("ClipLengthError", "DailyLimitError", "AudioErrorResponse", "RequestError", "HealthResponse"):
            self.assertIn(name, schema["components"]["schemas"])
        self.assertIn("4 to 30 s", schema["paths"]["/api/predict"]["post"]["description"])

    def test_predict(self):
        response = self.client.post("/api/predict", files=upload(self.clip))
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIn(body["verdict"], ("likely real", "uncertain", "likely AI-generated"))
        self.assertTrue(0 <= body["p_fake"] <= 1)
        self.assertEqual(body["threshold"], server.SETTINGS["threshold"]["decision"])
        self.assertEqual(len(body["uncertain_band"]), 2)
        self.assertAlmostEqual(body["duration_s"], 3.0, delta=0.1)
        self.assertEqual(body["model"], "F-01")
        self.assertIn("processing_seconds", body)

    def test_predict_errors(self):
        cases = [(upload(self.clip, "clip.txt"), 415, "unsupported_type"),
                 (upload(b"not audio at all"), 422, "unreadable"),
                 (upload(wav_bytes(*tone(0.5, silence=2.0))), 422, "no_speech"),
                 (upload(b""), 400, "empty_file")]
        for files, status, code in cases:
            response = self.client.post("/api/predict", files=files)
            self.assertEqual(response.status_code, status, code)
            self.assertEqual(response.json()["error"], code)
            self.assertTrue(response.json()["message"])
        self.assertEqual(self.client.post("/api/predict").status_code, 422)  # no file field

    def test_predict_length_limits(self):
        cases = [(tone(2.0, silence=0.15), "clip_too_short", 2.3),
                 (tone(30.05, sample_rate=8000, silence=0), "clip_too_long", 30.05)]
        for audio, code, seconds in cases:
            response = self.client.post("/api/predict", files=upload(wav_bytes(*audio)))
            self.assertEqual(response.status_code, 422)
            body = response.json()
            self.assertEqual({k: body[k] for k in ("error", "duration_s", "min_seconds", "max_seconds")},
                             {"error": code, "duration_s": seconds, "min_seconds": 4.0, "max_seconds": 30.0})
            self.assertIn("Please upload a clip between 4 and 30 seconds.", body["message"])
        for audio in (tone(4.0, silence=0), tone(30.0, sample_rate=8000, silence=0)):  # both limits are accepted
            self.assertEqual(self.client.post("/api/predict", files=upload(wav_bytes(*audio))).status_code, 200)
        self.assertEqual(server.LIMIT.today(), 2)  # rejected clips are not counted

    def test_explain(self):
        response = self.client.post("/api/explain", files=upload(self.clip))
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(set(body), {"verdict", "p_fake", "threshold", "duration_s", "model", "processing_seconds",
                                     "saliency"})
        saliency = body["saliency"]
        self.assertEqual(saliency["frame_seconds"], 0.05)
        self.assertAlmostEqual(len(saliency["values"]) * 0.05, body["duration_s"], delta=0.05)
        self.assertEqual(max(saliency["values"]), 1.0)
        self.assertTrue(all(0 <= v <= 1 for v in saliency["values"]))
        self.assertLessEqual(len(saliency["top_peaks_s"]), 3)
        self.assertTrue(all(0 <= t <= body["duration_s"] for t in saliency["top_peaks_s"]))
        self.assertAlmostEqual(sum(saliency["share_per_second"]), 1.0, delta=0.01)
        self.assertEqual(len(saliency["share_per_second"]), int(np.ceil(body["duration_s"])))

        png = self.client.post("/api/explain?format=png", files=upload(self.clip))
        self.assertEqual(png.headers["content-type"], "image/png")
        self.assertTrue(png.content.startswith(b"\x89PNG"))
        self.assertEqual(server.LIMIT.today(), 2)

    def test_explain_errors(self):
        short = self.client.post("/api/explain", files=upload(wav_bytes(*tone(2.0, silence=0.15))))
        self.assertEqual((short.status_code, short.json()["error"]), (422, "clip_too_short"))
        long = self.client.post("/api/explain", files=upload(wav_bytes(*tone(30.05, sample_rate=8000, silence=0))))
        self.assertEqual((long.status_code, long.json()["error"]), (422, "clip_too_long"))
        self.assertEqual(self.client.post("/api/explain", files=upload(self.clip, "a.txt")).status_code, 415)
        self.assertEqual(self.client.post("/api/explain?format=gif", files=upload(self.clip)).status_code, 422)
        server.LIMIT.limit = 1
        self.assertEqual(self.client.post("/api/explain", files=upload(self.clip)).status_code, 200)
        self.assertEqual(self.client.post("/api/explain", files=upload(self.clip)).status_code, 429)

    def test_daily_limit_on_the_api(self):
        server.LIMIT.limit = 2
        responses = [self.client.post("/api/predict", files=upload(self.clip)) for _ in range(3)]
        self.assertEqual([r.status_code for r in responses], [200, 200, 429])
        self.assertEqual(responses[2].json(), {"error": "daily_limit_reached", "limit": 2,
                                               "message": "Daily limit reached, please try again tomorrow."})
        self.assertEqual(self.client.get("/health").json()["requests_today"], 2)
        server.LIMIT.day = None  # a new UTC day resets the count
        self.assertEqual(self.client.post("/api/predict", files=upload(self.clip)).status_code, 200)

    def test_daily_limit_on_the_gradio_functions(self):
        server.LIMIT.limit = 1
        with tempfile.TemporaryDirectory() as folder:
            good, short = Path(folder, "good.wav"), Path(folder, "short.wav")
            good.write_bytes(self.clip)
            short.write_bytes(wav_bytes(*tone(2.0, silence=0.15)))
            with self.assertRaisesRegex(gr.Error, "This clip is 2.3 s long. Please upload a clip between 4 and 30"):
                server.ui.check(str(short))
            self.assertEqual(server.LIMIT.today(), 0)  # not counted
            server.ui.check(str(good))
            with self.assertRaisesRegex(gr.Error, "Daily limit"):
                server.ui.check(str(good))
            with self.assertRaisesRegex(gr.Error, "Daily limit"):
                server.ui.explain(str(good))

    def test_webhook_needs_a_token(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_WEBHOOK_SECRET": ""}):
            self.assertEqual(self.client.post("/telegram/webhook", json={"update_id": 1}).status_code, 503)

    def test_webhook_rejects_a_wrong_secret(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_WEBHOOK_SECRET": "right"}):
            for headers in ({}, {"X-Telegram-Bot-Api-Secret-Token": "wrong"}):
                response = self.client.post("/telegram/webhook", json={"update_id": 2}, headers=headers)
                self.assertEqual(response.status_code, 403)

    def test_webhook_scores_a_voice_note_once(self):
        bot = Bot(self.clip)
        update = {"update_id": 77, "message": {"message_id": 5, "chat": {"id": 9}, "voice": {"file_id": "f"}}}
        env = {"TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_WEBHOOK_SECRET": "right"}
        with mock.patch.dict(os.environ, env), mock.patch.object(server, "Telegram", lambda token: bot):
            for _ in range(2):  # the second delivery of the same update is ignored
                response = self.client.post("/telegram/webhook", json=update,
                                            headers={"X-Telegram-Bot-Api-Secret-Token": "right"})
                self.assertEqual(response.status_code, 200)
        self.assertEqual(len(bot.sent), 2)
        self.assertEqual(bot.sent[0], "Analysing your clip…")
        self.assertIn("p_fake", bot.sent[1])
        self.assertIn("not proof", bot.sent[1])

    def test_telegram_text_and_daily_limit(self):
        bot = Bot(self.clip)
        server.handle_update(bot, {"message": {"chat": {"id": 1}, "text": "hi"}})
        self.assertIn("voice note", bot.sent[-1])
        server.LIMIT.limit = 1
        self.assertTrue(server.LIMIT.take())
        server.handle_update(bot, {"message": {"chat": {"id": 1}, "audio": {"file_id": "f"}}})
        self.assertEqual(bot.sent[-1], "Daily limit reached, please try again tomorrow.")

    def test_telegram_length_limits(self):
        bot = Bot(wav_bytes(*tone(30.05, sample_rate=8000, silence=0)))
        server.handle_update(bot, {"message": {"chat": {"id": 1}, "voice": {"file_id": "f"}}})
        self.assertEqual(bot.sent[-1], "This clip is 30.1 s long. Please upload a clip between 4 and 30 seconds.")
        self.assertEqual(server.LIMIT.today(), 0)

    def test_telegram_explain_reuses_replied_audio(self):
        bot = Bot(self.clip)
        update = {
            "message": {
                "message_id": 6,
                "chat": {"id": 1},
                "text": "/explain",
                "reply_to_message": {"voice": {"file_id": "original"}},
            }
        }

        with (
            mock.patch.object(bot, "download", return_value=self.clip) as download,
            mock.patch.object(
                server, "saliency",
                side_effect=lambda model, wave, device: np.ones_like(wave),
            ),
        ):
            server.handle_update(bot, update)

        download.assert_called_once_with("original")
        self.assertIn("Verdict:", bot.sent[-2])
        self.assertIn("s of speech", bot.sent[-2])
        self.assertEqual(
            bot.sent[-1],
            "Orange highlights show where the model score was most sensitive.",
        )
        self.assertTrue(bot.photo.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_telegram_explain_without_audio_shows_help(self):
        bot = Bot()
        server.handle_update(bot, {
            "message": {"chat": {"id": 1}, "text": "/explain"},
        })
        self.assertIn("Reply /explain to the original", bot.sent[-1])
        self.assertEqual(server.LIMIT.today(), 0)


if __name__ == "__main__":
    unittest.main()


class TelegramClientTests(unittest.TestCase):
    def test_failed_call_names_the_step_and_hides_the_token(self):
        import httpx

        def refuse(request):
            raise httpx.ConnectError("connection refused", request=request)

        bot = server.Telegram("123:SECRET", client=httpx.Client(transport=httpx.MockTransport(refuse)))
        with self.assertRaises(server.TelegramError) as caught:
            bot.send(1, "hi")
        self.assertIn("sendMessage: ConnectError", str(caught.exception))
        self.assertNotIn("SECRET", str(caught.exception))

    def test_download_returns_the_file(self):
        import httpx

        def reply(request):
            if request.url.path.endswith("/getFile"):
                return httpx.Response(200, json={"ok": True, "result": {"file_path": "voice/a.oga"}})
            return httpx.Response(200, content=b"audio")

        bot = server.Telegram("123:SECRET", client=httpx.Client(transport=httpx.MockTransport(reply)))
        self.assertEqual(bot.download("f1"), b"audio")
