"""Recording studio: the deck, the teleprompter and a voice recorder on one page.

    python3 build/studio.py

Opens http://127.0.0.1:8765/studio.html in Chrome. Voices are saved per slide in takes/
(slide-NN.wav), and Export renders Formula-Fly-presentation.mp4 with build/render.py.
Only this computer can reach the server (it listens on 127.0.0.1).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render  # noqa: E402
from teleprompter import COLORS, ROLES, parse  # noqa: E402

ROOT, TAKES = render.ROOT, render.TAKES
PORT = 8765
EXPORT = {"state": "idle", "progress": 0.0, "message": "", "output": None}
EXPORT_LOCK = threading.Lock()


def slide_count() -> int:
    return len(parse((ROOT / "script.md").read_text()))


def takes() -> dict[str, dict]:
    found = {}
    for path in sorted(TAKES.glob("slide-*.wav")):
        found[str(int(path.stem[6:]))] = {
            "duration": render.media_info(path)["duration"],
            "mtime": path.stat().st_mtime,
        }
    return found


def save_session(body: bytes, content_type: str, marks: list[dict]) -> None:
    """Store one recording and cut it into a take per slide at the marked times."""
    count = slide_count()
    for mark in marks:  # validate everything before touching any take
        if not (
            1 <= int(mark["slide"]) <= count and 0 <= float(mark["start"]) < float(mark["end"])
        ):
            raise ValueError(f"bad mark {mark}")
    raw = TAKES / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    source = raw / f"session-{stamp}.{'mp4' if 'mp4' in content_type else 'webm'}"
    source.write_bytes(body)  # kept, so a bad cut can always be redone by hand
    wav = raw / f"session-{stamp}.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            "48000",
            str(wav),
        ],
        check=True,
    )
    for mark in marks:
        start, end = float(mark["start"]), float(mark["end"])
        final, partial = (
            render.take_path(int(mark["slide"])),
            TAKES / f"partial-{int(mark['slide']):02d}.wav",
        )
        fade = f"afade=t=in:d=0.03,afade=t=out:st={max(0.0, end - start - 0.05):.3f}:d=0.05"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{start:.3f}",
                "-to",
                f"{end:.3f}",
                "-i",
                str(wav),
                "-af",
                fade,
                str(partial),
            ],
            check=True,
        )
        os.replace(partial, final)


def run_export(target: float) -> None:
    def progress(fraction: float, message: str) -> None:
        EXPORT.update(progress=fraction, message=message)

    try:
        out = render.render(planned=render.planned_durations(target), progress=progress)
        EXPORT.update(state="done", output=out.name)
    except Exception as error:  # surfaced in the studio instead of a silent dead thread
        EXPORT.update(state="error", message=f"Export failed: {error}")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, *args) -> None:
        pass

    def handle(self) -> None:
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            super().handle()  # same for plain file requests the browser cancels

    def send_json(self, data, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def query(self) -> dict[str, str]:
        return {key: values[0] for key, values in parse_qs(urlparse(self.path).query).items()}

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/studio.html")
            self.end_headers()
        elif path == "/api/script":
            segments = parse((ROOT / "script.md").read_text())
            self.send_json({"segments": segments, "colors": COLORS, "roles": ROLES})
        elif path == "/api/takes":
            self.send_json(takes())
        elif path == "/api/status":
            self.send_json(EXPORT)
        elif "Range" in self.headers:
            self.send_range()
        else:
            super().do_GET()

    def send_range(self) -> None:
        """Byte ranges, so Chrome can seek and loop the deck's videos."""
        file = Path(self.translate_path(self.path))
        match = re.match(r"bytes=(\d*)-(\d*)", self.headers["Range"])
        if not file.is_file() or not match:
            return super().do_GET()
        size = file.stat().st_size
        start = int(match[1]) if match[1] else max(0, size - int(match[2] or 0))
        end = min(size - 1, int(match[2])) if match[1] and match[2] else size - 1
        if start >= size:
            self.send_error(416)
            return
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(file)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with file.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            try:
                while remaining > 0:
                    chunk = handle.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Chrome drops video requests it no longer needs (slide change, seek)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            if path == "/api/session":
                save_session(
                    body, self.headers.get("Content-Type", ""), json.loads(self.query()["marks"])
                )
                self.send_json(takes())
            elif path == "/api/export":
                target = float(json.loads(body or b"{}").get("target", render.TARGET_SEC))
                with EXPORT_LOCK:
                    if EXPORT["state"] == "running":
                        return self.send_json({"error": "An export is already running"}, 409)
                    EXPORT.update(state="running", progress=0.0, message="Starting", output=None)
                threading.Thread(target=run_export, args=(target,), daemon=True).start()
                self.send_json(EXPORT)
            else:
                self.send_error(404)
        except (ValueError, KeyError, subprocess.CalledProcessError) as error:
            self.send_json({"error": str(error)}, 400)

    def do_DELETE(self) -> None:
        if urlparse(self.path).path != "/api/take":
            return self.send_error(404)
        num = int(self.query().get("slide", 0))
        if not 1 <= num <= slide_count():
            return self.send_json({"error": "bad slide"}, 400)
        render.take_path(num).unlink(missing_ok=True)
        self.send_json(takes())


def main() -> None:
    TAKES.mkdir(exist_ok=True)
    for port in range(PORT, PORT + 20):  # first free port
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit(f"No free port between {PORT} and {PORT + 19}")
    url = f"http://127.0.0.1:{port}/studio.html"
    print(f"Studio running at {url}  (Ctrl+C to stop)", flush=True)
    if "--no-open" not in sys.argv:
        opened = (
            subprocess.run(["open", "-a", "Google Chrome", url], capture_output=True).returncode
            == 0
        )
        if not opened:
            subprocess.run(["open", url])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStudio stopped. Your takes are in takes/.")


if __name__ == "__main__":
    main()
