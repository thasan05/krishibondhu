"""Compare models on a folder of labelled crop photos.

    python evaluation/compare_models.py path/to/photos

Each photo goes to every provider with the app's own diagnosis prompt. The script scores the
crop and the disease, and saves every full reply for an agronomist to read. It is separate
from the app: running it changes nothing for farmers. See evaluation/README.md.
"""

import argparse
import asyncio
import base64
import csv
import json
import logging
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402

# Print results only, not a line for every request
logging.getLogger("httpx").setLevel(logging.WARNING)

MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
MAX_PHOTO_BYTES = 7 * 1024 * 1024  # Claude accepts 10 MB after base64 encoding
CLAUDE_MODEL = "claude-opus-5-6"
CLAUDE_EFFORT = "medium"
CLAUDE_MAX_TOKENS = 8000  # includes thinking
GEMMA_MAX_TOKENS = 2500  # the app uses 1200, which can cut off the last line in Bangla

COLUMNS = [
    "photo", "provider", "model", "expected_crop", "expected_disease", "crop", "disease",
    "outcome", "problem", "input_tokens", "output_tokens", "reply",
    "agronomist_dosage_ok", "agronomist_notes",
]


class ApiError(Exception):
    """The request failed, so the photo says nothing about the model."""


class NoAnswer(Exception):
    """The model replied, but not with something a farmer could use."""


# ---------------------------------------------------------------- photos

def load_photos(folder: Path):
    """Return ([(path, crop, disease)], [(crop, disease)]) from <crop>/<disease>/<photo>."""
    choices = sorted(
        (disease.parent.name, disease.name)
        for disease in folder.glob("*/*")
        if disease.is_dir()
    )
    photos = [
        (path, crop, disease)
        for crop, disease in choices
        for path in sorted((folder / crop / disease).iterdir())
        if path.suffix.lower() in MEDIA_TYPES
    ]
    if not photos:
        sys.exit(f"No photos found. Expected {folder}/<crop>/<disease>/<photo>.jpg")
    too_big = [str(path) for path, _, _ in photos if path.stat().st_size > MAX_PHOTO_BYTES]
    if too_big:
        sys.exit("Make these photos smaller than 7 MB first:\n" + "\n".join(too_big))
    return photos, choices


def build_prompt(choices) -> str:
    listed = "\n".join(json.dumps({"crop": c, "disease": d}) for c, d in choices)
    return f"""{app.DIAGNOSE_PROMPT}

This photo is part of a test. After the answer above, add one last line in exactly this form:
RESULT: {{"crop": "...", "disease": "..."}}
Copy one of these pairs:
{listed}
If the photo does not let you tell, write "unknown" for the disease, or for both."""


# ---------------------------------------------------------------- providers

class Gemma:
    """The app's existing path, including its fallback from one Gemma model to the next."""

    name = "gemma"
    key = "GEMMA_API_KEY"

    def ready(self):
        return bool(app.API_KEY)

    async def ask(self, prompt, image, media_type):
        parts = [{"text": prompt}, {"inline_data": {"mime_type": media_type, "data": image}}]
        try:
            text = await app._generate([{"role": "user", "parts": parts}], GEMMA_MAX_TOKENS)
        except (app.GemmaError, app.httpx.HTTPError) as error:
            raise ApiError(f"{type(error).__name__}: {error}") from error
        return {"model": app._resolved_model, "reply": text}


class Claude:
    name = "claude"
    key = "ANTHROPIC_API_KEY"

    def __init__(self, client=None):
        self.client = client

    def ready(self):
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    async def ask(self, prompt, image, media_type):
        import anthropic

        if self.client is None:
            self.client = anthropic.AsyncAnthropic()
        source = {"type": "base64", "media_type": media_type, "data": image}
        try:
            message = await self.client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=CLAUDE_MAX_TOKENS,
                output_config={"effort": CLAUDE_EFFORT},
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "image", "source": source}, {"type": "text", "text": prompt}],
                    }
                ],
            )
        except anthropic.APIError as error:
            raise ApiError(f"{type(error).__name__}: {error}") from error
        result = {
            "model": message.model,
            "reply": "".join(block.text for block in message.content if block.type == "text"),
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
        }
        if message.stop_reason != "end_turn":  # refusal, max_tokens and so on
            result["problem"] = message.stop_reason
        return result


PROVIDERS = {provider.name: provider for provider in (Gemma, Claude)}


# ---------------------------------------------------------------- scoring

def parse_result(reply: str):
    """Read the last RESULT line. Raises NoAnswer when there is none."""
    found = re.findall(r"RESULT:\W*(\{[^{}]*\})", reply)
    try:
        answer = json.loads(found[-1])
        return answer["crop"].strip().lower(), answer["disease"].strip().lower()
    except (IndexError, ValueError, KeyError, AttributeError) as error:
        raise NoAnswer("no RESULT line") from error


def outcome(expected, answer) -> str:
    if answer == tuple(label.lower() for label in expected):
        return "correct"
    return "unknown" if answer[1] == "unknown" else "wrong"


async def ask_and_score(provider, prompt, folder, path, crop, disease):
    row = {
        "photo": path.relative_to(folder).as_posix(),
        "provider": provider.name,
        "expected_crop": crop,
        "expected_disease": disease,
    }
    image = base64.b64encode(path.read_bytes()).decode()
    try:
        row.update(await provider.ask(prompt, image, MEDIA_TYPES[path.suffix.lower()]))
        if row.get("problem"):
            raise NoAnswer(row["problem"])
        row["crop"], row["disease"] = parse_result(row["reply"])
        row["outcome"] = outcome((crop, disease), (row["crop"], row["disease"]))
    except NoAnswer as error:
        row.update(outcome="no answer", problem=str(error))
    except ApiError as error:
        row.update(outcome="api error", problem=str(error))
    return row


def summarise(rows, names) -> str:
    """Markdown summary over the photos that every provider replied to."""
    by_photo = {}
    for row in rows:
        by_photo.setdefault(row["photo"], {})[row["provider"]] = row
    shared = [
        answers for answers in by_photo.values()
        if len(answers) == len(names) and all(a["outcome"] != "api error" for a in answers.values())
    ]
    left_out = len(by_photo) - len(shared)
    lines = [f"Photos scored: {len(shared)}"]
    if left_out:
        lines += ["", f"**{left_out} photos left out because a request failed. Run them again before deciding.**"]
    if not shared:
        return "\n".join(lines) + "\n"

    def cell(name, test):
        return f"{sum(test(a[name]) for a in shared)}/{len(shared)}"

    measures = [
        ("Crop correct", lambda r: r.get("crop") == r["expected_crop"].lower()),
        ("Crop and disease correct", lambda r: r["outcome"] == "correct"),
        ("Wrong disease", lambda r: r["outcome"] == "wrong"),
        ("Said it could not tell", lambda r: r["outcome"] == "unknown"),
        ("No usable answer", lambda r: r["outcome"] == "no answer"),
    ]
    header = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += ["", *header]
    models = [", ".join(sorted({str(a[name]["model"]) for a in shared})) for name in names]
    lines.append("| Model | " + " | ".join(models) + " |")
    for title, test in measures:
        lines.append(f"| {title} | " + " | ".join(cell(name, test) for name in names) + " |")

    if len(names) == 2:
        first, second = names
        pairs = Counter((a[first]["outcome"] == "correct", a[second]["outcome"] == "correct") for a in shared)
        lines += [
            "",
            f"Both correct: {pairs[True, True]}. Only {first}: {pairs[True, False]}. "
            f"Only {second}: {pairs[False, True]}. Neither: {pairs[False, False]}.",
        ]

    lines += ["", "Crop and disease correct, by label:", "", header[0].replace("| |", "| Label |", 1), header[1]]
    labels = sorted({(a[names[0]]["expected_crop"], a[names[0]]["expected_disease"]) for a in shared})
    for label in labels:
        group = [a for a in shared if (a[names[0]]["expected_crop"], a[names[0]]["expected_disease"]) == label]
        scores = [f"{sum(a[name]['outcome'] == 'correct' for a in group)}/{len(group)}" for name in names]
        lines.append(f"| {'/'.join(label)} | " + " | ".join(scores) + " |")
    lines += ["", "These scores say nothing about dosages. An agronomist must review the advice in replies.csv."]
    return "\n".join(lines) + "\n"


async def compare(folder: Path, providers, out: Path, limit=None, delay=0.0) -> str:
    photos, choices = load_photos(folder)
    photos = photos[:limit]
    prompt = build_prompt(choices)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    # utf-8-sig so that Excel shows Bangla correctly
    with open(out / "replies.csv", "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, restval="")
        writer.writeheader()
        for number, (path, crop, disease) in enumerate(photos, 1):
            for provider in providers:
                row = await ask_and_score(provider, prompt, folder, path, crop, disease)
                writer.writerow(row)
                file.flush()  # keep what was already paid for if the run stops
                rows.append(row)
                print(f"{number}/{len(photos)} {row['photo']} {provider.name}: {row['outcome']}")
                await asyncio.sleep(delay)
    summary = summarise(rows, [provider.name for provider in providers])
    (out / "summary.md").write_text(summary, encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare models on labelled crop photos.")
    parser.add_argument("photos", type=Path, help="folder laid out as <crop>/<disease>/<photo>.jpg")
    parser.add_argument("--provider", action="append", choices=PROVIDERS, help="repeat to pick; default: all")
    parser.add_argument("--limit", type=int, help="only the first N photos, for a trial run")
    parser.add_argument("--delay", type=float, default=0, help="seconds to wait after each request")
    parser.add_argument("--out", type=Path, help="default: evaluation/results/<date and time>")
    args = parser.parse_args(argv)

    providers = [PROVIDERS[name]() for name in dict.fromkeys(args.provider or PROVIDERS)]
    missing = [provider.key for provider in providers if not provider.ready()]
    if missing:
        sys.exit("Set these first: " + ", ".join(missing))
    out = args.out or ROOT / "evaluation" / "results" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print("\n" + asyncio.run(compare(args.photos, providers, out, args.limit, args.delay)))
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
