"""The sim monitor's config.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"
KEYS = {"rate_hz", "instances", "workers", "xy_jitter_m", "horizon_s", "table_fix", "dr_difficulty", "held",
        "models_dir"}


@dataclass(frozen=True)
class SimMonitorConfig:
    path: Path
    rate_hz: float
    instances: int
    workers: int
    xy_jitter_m: float
    horizon_s: float
    table_fix: bool
    dr_difficulty: float
    held_finger_distance_m: float
    models_dir: Path

    @classmethod
    def load(cls, path: Optional[Path] = None, rate_hz: Optional[float] = None) -> "SimMonitorConfig":
        path = Path(path or DEFAULT_CONFIG).resolve()
        raw = yaml.safe_load(path.read_text()) or {}
        unknown = set(raw) - KEYS
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        held = raw.get("held") or {}
        cfg = cls(path=path, rate_hz=float(rate_hz if rate_hz is not None else raw.get("rate_hz", 1.0)),
                  instances=int(raw.get("instances", 10)), workers=int(raw.get("workers", 10)),
                  xy_jitter_m=float(raw.get("xy_jitter_m", 0.003)), horizon_s=float(raw.get("horizon_s", 4.0)),
                  table_fix=bool(raw.get("table_fix", True)), dr_difficulty=float(raw.get("dr_difficulty", 1.0)),
                  held_finger_distance_m=float(held.get("finger_distance_m", 0.012)),
                  models_dir=(path.parent / raw.get("models_dir", "models")).resolve())
        if cfg.rate_hz <= 0 or cfg.instances < 1 or cfg.workers < 1 or cfg.horizon_s <= 0:
            raise ValueError(f"{path}: rate_hz, horizon_s must be > 0 and instances, workers >= 1")
        if not 0.0 <= cfg.dr_difficulty <= 1.0:
            raise ValueError(f"{path}: dr_difficulty must be in [0, 1]")
        return cfg

    def describe(self) -> dict:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in self.__dict__.items()}


def model_dir(cfg: SimMonitorConfig, object_name: str) -> Path:
    return cfg.models_dir / object_name
