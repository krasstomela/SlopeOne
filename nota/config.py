"""Settings from the environment (/etc/nota.env on the home server)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    host: str
    port: int
    max_minutes: float  # longest song accepted
    max_upload_mb: int
    auto_update: bool

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"


def load(env: dict[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    return Settings(
        data_dir=Path(env.get("DATA_DIR") or Path.home() / ".local/share/nota"),
        host=env.get("HOST", "127.0.0.1"),
        port=int(env.get("PORT", "8788")),
        max_minutes=float(env.get("MAX_MINUTES", "12")),
        max_upload_mb=int(env.get("MAX_UPLOAD_MB", "200")),
        auto_update=env.get("AUTO_UPDATE") == "1",
    )
