"""Fire-and-forget client so the vision loop never blocks on the network."""
from __future__ import annotations

import json
import logging
import threading
import urllib.request

log = logging.getLogger("iot")


def send_emotion(url: str, emotion: str, timeout: float = 2.0) -> None:
    req = urllib.request.Request(url, data=json.dumps({"emotion": emotion}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            log.info("IoT <- %s : %s", emotion, r.read().decode())
    except Exception as exc:                        # noqa: BLE001
        log.warning("IoT request failed: %s", exc)


def send_emotion_async(url: str, emotion: str) -> None:
    threading.Thread(target=send_emotion, args=(url, emotion), daemon=True).start()
