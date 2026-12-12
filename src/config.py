"""Configuration loader for DatsEscape bot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent.parent

TEST_URL = "https://games-test.datsteam.dev"
PROD_URL = "https://games.datsteam.dev"


def _parse_center(raw: str | None) -> Optional[tuple[int, int]]:
    if not raw or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        return None
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError:
        return None


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the DatsEscape bot."""

    token: str
    base_url: str
    max_rps: float = 2.8
    total_turns: int = 900
    center: Optional[tuple[int, int]] = None
    log_dir: Path = PACKAGE_ROOT / "logs"
    enable_ring_runner: bool = False

    @classmethod
    def load(
        cls,
        env_mode: Optional[str] = None,
        use_http: bool = False,
        env_path: Optional[Path] = None,
    ) -> "Settings":
        """Load settings from .env and optional CLI overrides."""
        target_env = env_path or (PACKAGE_ROOT / ".env")
        if target_env.exists():
            load_dotenv(target_env, override=False)

        token = os.getenv("DATS_TOKEN", "").strip()
        if not token:
            raise ValueError(
                "DATS_TOKEN is missing. Set it in datsescape/.env or environment variables."
            )

        if env_mode == "prod":
            base_url = PROD_URL
        elif env_mode == "test":
            base_url = TEST_URL
        else:
            base_url = os.getenv("DATS_BASE_URL", TEST_URL).strip() or TEST_URL

        base_url = base_url.rstrip("/")
        env_use_http = os.getenv("DATS_USE_HTTP", "").strip().lower() in ("1", "true", "yes", "on")
        if (use_http or env_use_http) and base_url.startswith("https://"):
            base_url = "http://" + base_url[len("https://") :]

        max_rps = float(os.getenv("DATS_MAX_RPS", "2.8"))
        max_rps = max(0.5, min(max_rps, 2.95))

        total_turns = int(os.getenv("DATS_TOTAL_TURNS", "900"))
        center = _parse_center(os.getenv("DATS_CENTER"))

        raw_log_dir = os.getenv("DATS_LOG_DIR", "logs").strip() or "logs"
        log_path = Path(raw_log_dir)
        if not log_path.is_absolute():
            log_path = PACKAGE_ROOT / log_path

        raw_ring = os.getenv("DATS_ENABLE_RING_RUNNER", "false").strip().lower()
        enable_ring_runner = raw_ring in ("1", "true", "yes", "on")

        return cls(
            token=token,
            base_url=base_url,
            max_rps=max_rps,
            total_turns=total_turns,
            center=center,
            log_dir=log_path,
            enable_ring_runner=enable_ring_runner,
        )
