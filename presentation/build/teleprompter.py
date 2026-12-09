"""Build teleprompter.html from script.md.

    python3 build/teleprompter.py

Re-run after editing script.md. Each "### N · Title — **Name**" section becomes one
slide block; paragraphs written as *(...)* are stage cues, shown but not timed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLORS = {"Ryan": "#5ac8fa", "Elijah": "#7fe0a6", "Payton": "#ffd60a", "Joey": "#ff3b2f"}
ROLES = {"Ryan": "Vision", "Elijah": "Body", "Payton": "Track", "Joey": "Training"}
HEAD = re.compile(r"(\d+) · (.+?)(?: `\[▶\]`)? — \*\*(\w+)\*\*")
ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def say_int(n: int) -> str:
    """English for a whole number, tens hyphenated: 4096 -> 'four thousand ninety-six'."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    for size, name in ((1_000_000, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            rest = n % size
            return f"{say_int(n // size)} {name}" + (f" {say_int(rest)}" if rest else "")
    raise ValueError(n)


def say(token: str) -> str:
    """How a token is read aloud, so numerals get the time they take to say."""
    core = token.strip(".,;:?!()\"'")
    if not re.search(r"\d", core):
        return token
    suffix = {"%": " percent", "×": " times"}.get(core[-1], "")
    core = core.rstrip("%×")
    if time := re.fullmatch(
        r"(\d+):(\d\d)(?:\.(\d))?", core
    ):  # 2:54.3 -> two fifty-four point three
        sec = int(time[2])
        words = f"{say_int(int(time[1]))} {'oh ' + ONES[sec] if sec < 10 else say_int(sec)}"
        return words + (f" point {ONES[int(time[3])]}" if time[3] else "") + suffix
    if re.fullmatch(r"\d{4}", core):  # years and model numbers: 5090 -> fifty ninety
        return f"{say_int(int(core[:2]))} {say_int(int(core[2:]))}" + suffix
    if dec := re.fullmatch(r"([\d,]+)\.(\d+)", core):
        return (
            say_int(int(dec[1].replace(",", "")))
            + " point "
            + " ".join(ONES[int(d)] for d in dec[2])
            + suffix
        )
    if re.fullmatch(r"[\d,]+", core):
        return say_int(int(core.replace(",", ""))) + suffix
    return re.sub(r"\d+", lambda m: " " + say_int(int(m[0])) + " ", core).strip() + suffix  # T4, 3D


def parse(script: str) -> list[dict]:
    """One dict per slide: number, title, speaker, whether a video plays, paragraphs."""
    segments = []
    for section in re.split(r"^### ", script, flags=re.M)[1:]:
        head, _, body = section.partition("\n")
        match = HEAD.match(head.strip())
        assert match, head
        body = re.split(r"\n---", body)[0]
        paras = []
        for para in re.split(r"\n\s*\n", body.strip()):
            para = " ".join(para.split())
            cue = para.startswith("*(")
            text = para.strip("*").replace("**", "")
            paras.append(
                {
                    "cue": cue,
                    "text": text,
                    "weights": [len(say(token).split()) for token in text.split()],
                }
            )
        segments.append(
            {
                "num": int(match[1]),
                "title": match[2],
                "speaker": match[3],
                "video": "[▶]" in head,
                "paras": paras,
            }
        )
    return segments


def main() -> None:
    """Write teleprompter.html next to index.html and print a word-count check."""
    segments = parse((ROOT / "script.md").read_text())
    assert (
        say("4,096") == "four thousand ninety-six"
        and say("2:54.3,") == "two fifty-four point three"
    )
    assert (
        say("3:07.") == "three oh seven" and say("60–70%") != "" and say("5090") == "fifty ninety"
    )
    spoken = {}
    for seg in segments:
        words = sum(sum(p["weights"]) for p in seg["paras"] if not p["cue"])
        spoken[seg["speaker"]] = spoken.get(seg["speaker"], 0) + words
    assert [s["num"] for s in segments] == list(range(1, len(segments) + 1))
    assert {s["speaker"] for s in segments} <= COLORS.keys()
    data = json.dumps({"segments": segments, "colors": COLORS, "roles": ROLES}, ensure_ascii=False)
    template = (ROOT / "build" / "teleprompter_template.html").read_text()
    (ROOT / "teleprompter.html").write_text(
        template.replace("__SCRIPT_DATA__", data.replace("</", "<\\/"))
    )
    print(
        f"{len(segments)} slides, {sum(spoken.values())} spoken words {spoken} -> teleprompter.html"
    )


if __name__ == "__main__":
    main()
