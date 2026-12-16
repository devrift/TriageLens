"""Local HTTP bridge for the Python rPPG engine.

Run:  python -m triagelens_rppg.server --port 8765
Then POST a recorded face video (raw bytes) to http://127.0.0.1:8765/analyze

Example:
  curl --data-binary @face.mp4 -H "Content-Type: video/mp4" http://127.0.0.1:8765/analyze

Binds to 127.0.0.1 by default. No video is stored after the request finishes.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .pipeline import analyze_video

MAX_BODY_BYTES = 200 * 1024 * 1024


class RppgHandler(BaseHTTPRequestHandler):
    server_version = "TriageLensRPPG/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] == "/health":
            self._send_json(200, {"ok": True, "service": "triagelens-rppg"})
        else:
            self._send_json(404, {"error": "Use GET /health or POST /analyze"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?")[0] != "/analyze":
            self._send_json(404, {"error": "Use POST /analyze with a video body"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self._send_json(400, {"error": "Empty body. Send a recorded face video."})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "Video is too large (max 200 MB)."})
            return
        data = self.rfile.read(length)
        suffix = ".mp4"
        content_type = (self.headers.get("Content-Type") or "").lower()
        if "webm" in content_type:
            suffix = ".webm"
        elif "quicktime" in content_type or "mov" in content_type:
            suffix = ".mov"
        path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(data)
                path = tmp.name
            result = analyze_video(path)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})
        finally:
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass

    def log_message(self, fmt: str, *args) -> None:
        print("[rppg] " + fmt % args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local HTTP bridge for the TriageLens Python rPPG engine.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), RppgHandler)
    print(f"TriageLens Python rPPG server on http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
