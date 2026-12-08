"""Preset mapping + bulb drivers (Tuya via tinytuya, or a dry-run stand-in)."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Optional

log = logging.getLogger("iot")


class PresetManager:
    """Locally saved emotion -> preset map (report 6.5)."""

    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        self.presets = data["presets"]
        self.emotion_to_preset = data["emotion_to_preset"]

    def name_for(self, emotion: str) -> Optional[str]:
        return self.emotion_to_preset.get(emotion)


class DryRunBulb:
    def apply_preset(self, preset: dict) -> None:
        log.info("[dry-run] would apply preset: %s", preset)


class TuyaBulb:
    def __init__(self, device_id: str, ip: str, local_key: str, version: float = 3.3):
        import tinytuya
        self.dev = tinytuya.BulbDevice(device_id, ip, local_key)
        self.dev.set_version(version)
        self.dev.set_socketPersistent(True)

    def apply_preset(self, preset: dict) -> None:
        for attempt in (1, 2):                      # one retry on a dropped socket
            try:
                self.dev.turn_on()
                if preset.get("mode") == "white":
                    self.dev.set_white_percentage(preset.get("brightness", 100),
                                                  preset.get("colour_temp", 0))
                else:
                    r, g, b = preset["rgb"]
                    k = preset.get("brightness", 100) / 100.0
                    self.dev.set_colour(int(r * k), int(g * k), int(b * k))
                return
            except Exception as exc:                # noqa: BLE001
                log.warning("tuya attempt %d failed: %s", attempt, exc)
        raise RuntimeError("could not reach the bulb")


class IoTController:
    def __init__(self, bulb, presets: PresetManager):
        self.bulb, self.presets = bulb, presets
        self.last_emotion: Optional[str] = None
        self._lock = threading.Lock()

    def handle_emotion(self, emotion: str) -> dict:
        name = self.presets.name_for(emotion)
        if name is None:
            return {"emotion": emotion, "preset": None}
        with self._lock:
            self.bulb.apply_preset(self.presets.presets[name])
            self.last_emotion = emotion
        return {"emotion": emotion, "preset": name}
