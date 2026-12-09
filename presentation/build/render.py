"""Render the deck and the recorded voice takes into one MP4.

    python3 build/render.py          # every slide -> Formula-Fly-presentation.mp4
    python3 build/render.py 4 5      # only these slides -> takes/preview.mp4 (a quick check)

Each slide is a screenshot of the deck with its videos hidden, the videos composited back in by
ffmpeg at the exact boxes the browser lays them out in, then a transparent screenshot of everything
that sits above them. Its sound is takes/slide-NN.wav; a slide with no take gets its planned length
in silence. The studio (build/studio.py) calls render() for its Export button.
"""

from __future__ import annotations

import html
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teleprompter import parse  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TAKES = ROOT / "takes"
OUTPUT = ROOT / "Formula-Fly-presentation.mp4"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FPS = 30
TARGET_SEC, GAP_SEC = 870.0, 1.0  # same defaults as the teleprompter


def planned_durations(target: float = TARGET_SEC, gap: float = GAP_SEC) -> dict[int, float]:
    """Seconds per slide at the teleprompter's pace (same word weights as its JavaScript)."""
    segments = parse((ROOT / "script.md").read_text())
    weights = {}
    for seg in segments:
        total = 0.0
        for para in (p for p in seg["paras"] if not p["cue"]):
            tokens = para["text"].split()
            for j, token in enumerate(tokens):
                total += (para["weights"][j] or 1) + 0.6 * (j == len(tokens) - 1)
                total += 0.35 * bool(re.search(r"[,;:—–]$", token)) + 0.7 * bool(
                    re.search(r"[.?!][\"”']?$", token)
                )
        weights[seg["num"]] = total
    unit = (target - gap * (len(segments) - 1)) / sum(weights.values())
    return {num: w * unit + gap for num, w in weights.items()}


def take_path(num: int) -> Path:
    return TAKES / f"slide-{num:02d}.wav"


def media_info(path: Path) -> dict:
    """Duration (s) and, for video, width and height."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    info = json.loads(out)
    video = next((s for s in info.get("streams", []) if "width" in s), {})
    return {
        "duration": float(info["format"]["duration"]),
        "width": video.get("width"),
        "height": video.get("height"),
    }


def chrome(work: Path, *args: str) -> str:
    """One headless Chrome run with its own profile, so several can run at once."""
    profile = tempfile.mkdtemp(dir=work)
    result = subprocess.run(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--mute-audio",
            "--force-device-scale-factor=1",
            "--window-size=1920,1080",
            f"--user-data-dir={profile}",
            "--virtual-time-budget=4000",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def deck_url(mode: str, num: int = 1) -> str:
    return (ROOT / "index.html").as_uri() + f"?render={mode}#{num}"


def geometry(work: Path) -> list[list[dict]]:
    """Every slide's videos as laid out by the browser: box, crop anchor, corner radius, loop."""
    dom = chrome(work, "--dump-dom", deck_url("geom"))
    return json.loads(html.unescape(re.findall(r'<pre id="geom">(.*?)</pre>', dom, re.S)[-1]))


def screenshot(work: Path, num: int, layer: str) -> Path:
    path = work / f"{layer}-{num:02d}.png"
    clear = ["--default-background-color=00000000"] if layer == "top" else []
    chrome(work, *clear, f"--screenshot={path}", deck_url(layer, num))
    assert Image.open(path).size == (1920, 1080), path
    return path


def rounded_mask(work: Path, width: int, height: int, radius: int) -> Path:
    path = work / f"mask-{width}x{height}-{radius}.png"
    if not path.exists():
        image = Image.new("L", (width, height), 0)
        ImageDraw.Draw(image).rounded_rectangle(
            [0, 0, width - 1, height - 1], radius=radius, fill=255
        )
        image.save(path)
    return path


def render_slide(work: Path, num: int, videos: list[dict], duration: float) -> Path:
    """One slide as an MKV segment (H.264 + PCM, so the concat step needs no audio re-timing)."""
    duration = math.ceil(duration * FPS) / FPS
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(screenshot(work, num, "base")),
    ]
    graph, last, n = [], "0:v", 1
    for k, video in enumerate(videos):
        x, y, w, h = (round(video[key]) for key in ("x", "y", "w", "h"))
        info = media_info(ROOT / video["src"])
        scale = max(w / info["width"], h / info["height"])  # object-fit: cover
        sw, sh = max(w, round(info["width"] * scale)), max(h, round(info["height"] * scale))
        crop_x, crop_y = round((sw - w) * video["px"]), round((sh - h) * video["py"])
        cmd += (["-stream_loop", "-1"] if video["loop"] else []) + ["-i", str(ROOT / video["src"])]
        flags = "neighbor" if video["pixelated"] else "lanczos"
        graph.append(
            f"[{n}:v]fps={FPS},scale={sw}:{sh}:flags={flags},format=rgba,crop={w}:{h}:{crop_x}:{crop_y},setsar=1[v{k}]"
        )
        n += 1
        if video["radius"]:
            cmd += [
                "-loop",
                "1",
                "-framerate",
                str(FPS),
                "-i",
                str(rounded_mask(work, w, h, round(video["radius"]))),
            ]
            graph.append(f"[v{k}][{n}:v]alphamerge[m{k}]")
            n += 1
            layer = f"m{k}"
        else:
            layer = f"v{k}"
        # A video that ends before the slide holds its last frame (overlay's default eof_action).
        graph.append(f"[{last}][{layer}]overlay={x}:{y}[o{k}]")
        last = f"o{k}"
    if videos:
        cmd += ["-loop", "1", "-framerate", str(FPS), "-i", str(screenshot(work, num, "top"))]
        graph.append(f"[{last}][{n}:v]overlay=0:0[top]")
        last, n = "top", n + 1
    graph.append(f"[{last}]format=yuv420p[vout]")
    if take_path(num).exists():
        cmd += ["-i", str(take_path(num))]
        graph.append(f"[{n}:a]aresample=48000,apad[aout]")
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono"]
        graph.append(f"[{n}:a]anull[aout]")
    out = work / f"slide-{num:02d}.mkv"
    cmd += [
        "-filter_complex",
        ";".join(graph),
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-t",
        f"{duration:.4f}",
        "-r",
        str(FPS),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-g",
        str(FPS * 2),
        "-c:a",
        "pcm_s16le",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


def render(
    slides: list[int] | None = None,
    output: Path = OUTPUT,
    planned: dict[int, float] | None = None,
    progress: Callable[[float, str], None] = lambda f, m: print(f"{f:4.0%}  {m}", flush=True),
) -> Path:
    """Render the given slides (default: all) with their takes into one MP4 and return its path."""
    planned = planned or planned_durations()
    slides = slides or sorted(planned)
    work = Path(tempfile.mkdtemp(prefix="formula-fly-render-"))
    try:
        progress(0.0, "Measuring the slides")
        layout = geometry(work)
        durations = {
            num: media_info(take_path(num))["duration"] if take_path(num).exists() else planned[num]
            for num in slides
        }
        done, parts = 0, {}

        def one(num: int) -> None:
            nonlocal done
            parts[num] = render_slide(work, num, layout[num - 1], durations[num])
            done += 1
            progress(
                0.05 + 0.85 * done / len(slides), f"Rendered slide {num} ({done}/{len(slides)})"
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one, slides))  # list() re-raises the first failure
        progress(0.92, "Joining slides and levelling the voices")
        listing = work / "slides.txt"
        listing.write_text("".join(f"file '{parts[num]}'\n" for num in slides))
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c:v",
                "copy",
                "-af",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )
        total = media_info(output)["duration"]
        progress(1.0, f"Done: {output.name}, {int(total // 60)}:{int(total % 60):02d}")
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    picked = [int(a) for a in sys.argv[1:]]
    render(picked or None, output=TAKES / "preview.mp4" if picked else OUTPUT)
