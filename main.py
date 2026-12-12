"""CLI entrypoint for the DatsEscape bot."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from src.client import ApiError, GameApiClient
from src.config import Settings
from src.runner import BotRunner


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DatsEscape RatRace Bot")
    parser.add_argument(
        "--env",
        choices=["test", "prod"],
        default=None,
        help="Override target server (test = games-test.datsteam.dev, prod = games.datsteam.dev)",
    )
    parser.add_argument(
        "--http",
        action="store_true",
        help="Use http:// instead of https:// to save TLS handshake overhead",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single arena/move iteration and exit",
    )
    parser.add_argument(
        "--check-rounds",
        action="store_true",
        help="Print GET /api/rounds and exit",
    )
    parser.add_argument(
        "--check-logs",
        action="store_true",
        help="Print GET /api/logs and exit",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose debug logging")

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        settings = Settings.load(env_mode=args.env, use_http=args.http)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.check_rounds:
        with GameApiClient(settings.base_url, settings.token, settings.max_rps) as client:
            try:
                rounds = client.get_rounds()
                print(json.dumps(rounds.model_dump(), indent=2, ensure_ascii=False))
                return 0
            except Exception as exc:
                print(f"Error calling /api/rounds on {settings.base_url}: {exc}", file=sys.stderr)
                return 1

    if args.check_logs:
        with GameApiClient(settings.base_url, settings.token, settings.max_rps) as client:
            try:
                logs = client.get_logs()
                print(json.dumps([x.model_dump() for x in logs], indent=2, ensure_ascii=False))
                return 0
            except ApiError as exc:
                print(f"Error calling /api/logs on {settings.base_url}: {exc}", file=sys.stderr)
                return 1

    runner = BotRunner(settings)
    if args.once:
        runner.run_once()
        runner.client.close()
        return 0

    runner.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
