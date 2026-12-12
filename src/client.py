"""HTTP API client with keep-alive, fast timeouts, and strict rate limiting (<= 3 req/sec per token)."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Optional

import httpx

from .models import CommandPlayer, LogMessage, PlayerResponse, PublicError, RoundsResponse


class ApiError(RuntimeError):
    """Raised when the game server returns an HTTP error or invalid payload."""

    def __init__(self, status_code: int, message: str, body: Any = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message
        self.body = body


class SlidingWindowRateLimiter:
    """Thread-safe sliding window limiter guaranteeing <= max_requests in window_sec."""

    def __init__(self, max_requests: int = 3, window_sec: float = 1.08) -> None:
        self._max_requests = max(1, max_requests)
        self._window_sec = max(0.2, window_sec)
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def time_until_n_slots_free(self, needed: int = 2) -> float:
        """Return seconds until at least `needed` request slots are free in the window."""
        needed = min(max(1, needed), self._max_requests)
        keep_allowed = self._max_requests - needed
        with self._lock:
            now = time.monotonic()
            while self._timestamps and (now - self._timestamps[0]) >= self._window_sec:
                self._timestamps.popleft()
            if len(self._timestamps) <= keep_allowed:
                return 0.0
            expire_idx = len(self._timestamps) - keep_allowed - 1
            return max(0.0, self._window_sec - (now - self._timestamps[expire_idx]) + 0.01)

    def acquire(self) -> float:
        """Block until a request slot is available. Returns seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= self._window_sec:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._max_requests:
                    self._timestamps.append(now)
                    return waited
                sleep_for = self._window_sec - (now - self._timestamps[0]) + 0.005
            if sleep_for > 0:
                time.sleep(sleep_for)
                waited += sleep_for


class GameApiClient:
    """Keep-alive HTTP client for DatsEscape server endpoints."""

    def __init__(
        self,
        base_url: str,
        token: str,
        max_rps: float = 2.8,
        timeout_sec: float = 2.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self._timeout_sec = timeout_sec
        self._transport = transport
        # Enforce at most 3 requests per ~1.08s window (and optionally tighter via max_rps).
        window_sec = max(1.08, 3.0 / max(0.5, max_rps))
        self.limiter = SlidingWindowRateLimiter(max_requests=3, window_sec=window_sec)
        self.last_limit_wait_ms: float = 0.0
        self._client = self._build_client()

    def _build_client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            http2=False,
            headers={
                "X-Auth-Token": self.token,
                "Accept": "application/json",
                "Connection": "keep-alive",
            },
            timeout=httpx.Timeout(
                connect=3.5,
                read=self._timeout_sec,
                write=1.5,
                pool=1.5,
            ),
            limits=httpx.Limits(
                max_keepalive_connections=4,
                max_connections=4,
                keepalive_expiry=20.0,
            ),
            transport=self._transport,
        )

    def reset_connection(self) -> None:
        """Close and recreate underlying HTTP pool after a transport/timeout failure."""
        if self._transport is not None:
            return
        try:
            self._client.close()
        except Exception:
            pass
        self._client = self._build_client()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GameApiClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _request(self, method: str, path: str, json_body: Optional[dict] = None) -> httpx.Response:
        waited_sec = self.limiter.acquire()
        self.last_limit_wait_ms = waited_sec * 1000.0
        return self._client.request(method, path, json=json_body)

    def get_rounds(self) -> RoundsResponse:
        resp = self._request("GET", "/api/rounds")
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, resp.text, resp.text)
        return RoundsResponse.model_validate(resp.json())

    def get_arena(self) -> tuple[PlayerResponse, dict]:
        resp = self._request("GET", "/api/arena")
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, resp.text, resp.text)
        raw = resp.json()
        return PlayerResponse.model_validate(raw), raw

    def send_move(self, command: CommandPlayer) -> tuple[int, PublicError]:
        payload = command.to_payload()
        resp = self._request("POST", "/api/move", json_body=payload)
        try:
            data = resp.json()
            parsed = PublicError.model_validate(data)
        except Exception:
            parsed = PublicError(code=resp.status_code, errors=[resp.text])
        if resp.status_code >= 500 or resp.status_code == 429:
            raise ApiError(resp.status_code, "; ".join(parsed.errors) or resp.text, parsed)
        return resp.status_code, parsed

    def get_logs(self) -> list[LogMessage]:
        resp = self._request("GET", "/api/logs")
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, resp.text, resp.text)
        raw = resp.json()
        if not isinstance(raw, list):
            return []
        return [LogMessage.model_validate(item) for item in raw]
