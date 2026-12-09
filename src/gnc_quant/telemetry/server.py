"""Lightweight HTTP ground-station server exposing /metrics, /healthz, and /readyz."""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from gnc_quant.telemetry.metrics import TelemetryMetrics


class TelemetryServer:
    """Background HTTP server for Prometheus scraping and Kubernetes health probes."""

    def __init__(
        self,
        metrics: TelemetryMetrics,
        host: str = "0.0.0.0",
        port: int = 8000,
        mode: str = "paper",
    ) -> None:
        self.metrics = metrics
        self.host = host
        self.port = port
        self.mode = mode
        self._started_at = time.monotonic()
        self._ready = True
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        if self._httpd is None:
            return self.port
        return int(self._httpd.server_address[1])

    def set_ready(self, ready: bool) -> None:
        self._ready = ready

    def start(self) -> None:
        """Start the HTTP telemetry server on a background daemon thread."""
        if self._httpd is not None:
            return

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/metrics":
                    payload = generate_latest(parent.metrics.registry)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", CONTENT_TYPE_LATEST)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if path == "/healthz":
                    body = json.dumps(
                        {
                            "status": "ok",
                            "mode": parent.mode,
                            "uptime_sec": round(time.monotonic() - parent._started_at, 2),
                        }
                    ).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/readyz":
                    status = HTTPStatus.OK if parent._ready else HTTPStatus.SERVICE_UNAVAILABLE
                    body = json.dumps({"ready": parent._ready}).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # Suppress noisy per-scrape stderr logs from Prometheus
                return

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.25},
            name="gnc-telemetry-http",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Shut down the HTTP telemetry server cleanly."""
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> TelemetryServer:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
