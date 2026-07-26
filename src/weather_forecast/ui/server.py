"""Local HTTP server for the dashboard: stdlib ``http.server`` only.

Single-user, local-only tool — no auth, no concurrency concerns beyond what
``ThreadingHTTPServer`` gives for free. Each ``/api/run`` request performs
one fit+predict+evaluate cycle in the handling thread; that's seconds for
baselines/ridge/hybrid, low tens of seconds for deep models, which is fine
for an interactive click.
"""

from __future__ import annotations

import json
import logging
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from weather_forecast.ui.dashboard_html import DASHBOARD_HTML
from weather_forecast.ui.runner import RunError, list_plugins, run_experiment

log = logging.getLogger(__name__)


class _Handler(BaseHTTPRequestHandler):
    server_version = "weather-forecast-ui/1.0"

    def log_message(self, fmt: str, *args) -> None:  # route through logging, not stderr
        log.info("%s - %s", self.address_string(), fmt % args)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, body: str) -> None:
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler's naming)
        if self.path == "/" or self.path.startswith("/?"):
            self._send_html(DASHBOARD_HTML)
        elif self.path == "/api/plugins":
            self._send_json(200, list_plugins())
        elif self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._send_json(404, {"error": f"no such route: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/run":
            self._send_json(404, {"error": f"no such route: {self.path}"})
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._send_json(400, {"error": f"invalid JSON body: {exc}"})
            return
        try:
            result = run_experiment(payload)
        except RunError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:  # last-resort guard: never crash the server thread
            log.exception("unhandled error in /api/run")
            self._send_json(500, {"error": f"internal error: {exc}"})
        else:
            self._send_json(200, result)


def run_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Serve the dashboard until interrupted (Ctrl+C)."""
    httpd = ThreadingHTTPServer((host, port), _Handler)
    url = f"http://{host}:{httpd.server_port}/"
    print(f"weather-forecast dashboard: {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
