"""HTTP bridge: classifier --POST /emotion--> preset --> bulb  (report 6.5).

  python -m iot.server --dry-run          # no hardware
  python -m iot.server                    # real bulb (needs TUYA_* env vars)
"""
from __future__ import annotations

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config
from common.constants import normalize_emotion
from .controller import DryRunBulb, IoTController, PresetManager, TuyaBulb

log = logging.getLogger("iot")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "last_emotion": self.server.controller.last_emotion})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/emotion":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            emotion = normalize_emotion(json.loads(self.rfile.read(min(n, 4096)))["emotion"])
            if emotion is None:
                raise ValueError("unknown emotion")
        except Exception:                          # noqa: BLE001
            return self._send(400, {"error": 'expected JSON like {"emotion": "sadness"}'})
        try:
            self._send(200, self.server.controller.handle_emotion(emotion))
        except Exception as exc:                   # noqa: BLE001
            self._send(502, {"error": str(exc)})

    def log_message(self, fmt, *args):
        log.info("%s - %s", self.address_string(), fmt % args)


def make_server(host: str, port: int, controller: IoTController) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.controller = controller
    return srv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=config.IOT_HOST)
    ap.add_argument("--port", type=int, default=config.IOT_PORT)
    ap.add_argument("--presets", default=str(config.PRESETS_PATH))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bulb = DryRunBulb() if a.dry_run else TuyaBulb(**config.tuya_settings())
    srv = make_server(a.host, a.port, IoTController(bulb, PresetManager(a.presets)))
    log.info("IoT server on http://%s:%d  (dry-run=%s)", a.host, a.port, a.dry_run)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
