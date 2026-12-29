"""Minimal read-only Groww Trading API client.

The browser must never see the token. This client is only used by the local
backend in ``scripts/live/server.py``.
"""

from __future__ import annotations

import os
import base64
import hashlib
import hmac
import time
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKEN_FILES = [
    PROJECT_ROOT / "data/secrets/groww_access_token.txt",
    PROJECT_ROOT / "data/secrets/groww_token.txt",
]
DEFAULT_API_KEY_FILES = [
    PROJECT_ROOT / "data/secrets/groww_api_key.txt",
]
DEFAULT_TOTP_SECRET_FILES = [
    PROJECT_ROOT / "data/secrets/groww_totp_secret.txt",
]


class GrowwAPIError(RuntimeError):
    """Raised when a read-only Groww request fails."""


def read_access_token() -> str | None:
    """Read the Groww access token from env or ignored local secret files."""

    token = os.environ.get("GROWW_ACCESS_TOKEN")
    if token and token.strip():
        return token.strip()

    for path in DEFAULT_TOKEN_FILES:
        if path.exists():
            token = path.read_text(encoding="utf-8").strip()
            if token:
                return token
    return None


def _read_first_secret(env_name: str, paths: list[Path]) -> str | None:
    value = os.environ.get(env_name)
    if value and value.strip():
        return value.strip()
    for path in paths:
        if path.exists():
            value = path.read_text(encoding="utf-8").strip()
            if value:
                return value
    return None


def read_api_key() -> str | None:
    return _read_first_secret("GROWW_API_KEY", DEFAULT_API_KEY_FILES)


def read_totp_secret() -> str | None:
    return _read_first_secret("GROWW_TOTP_SECRET", DEFAULT_TOTP_SECRET_FILES)


def generate_totp(secret: str, timestamp: int | None = None, period: int = 30, digits: int = 6) -> str:
    """Generate a standard RFC 6238 TOTP code from a base32 secret."""

    cleaned = secret.strip().replace(" ", "").upper()
    cleaned += "=" * ((8 - len(cleaned) % 8) % 8)
    key = base64.b32decode(cleaned, casefold=True)
    counter = int((timestamp if timestamp is not None else time.time()) // period)
    digest = hmac.new(key, counter.to_bytes(8, "big"), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = int.from_bytes(digest[offset : offset + 4], "big") & 0x7FFFFFFF
    return str(code_int % (10**digits)).zfill(digits)


def chunked(values: list[str], size: int) -> list[list[str]]:
    return [values[i : i + size] for i in range(0, len(values), size)]


class GrowwClient:
    """Small REST wrapper for quote, holdings, and positions endpoints."""

    base_url = "https://api.groww.in/v1"

    def __init__(self, token: str | None = None, timeout: float = 8.0, ttl_seconds: int = 15) -> None:
        self.timeout = timeout
        self._api_key = read_api_key()
        self._totp_secret = read_totp_secret()
        self.token = token if token is not None else self._resolve_token()
        self.ttl_seconds = ttl_seconds
        self._ltp_cache: dict[tuple[str, ...], tuple[float, dict[str, float]]] = {}

    @property
    def configured(self) -> bool:
        return bool(self.token)

    def _headers(self) -> dict[str, str]:
        if not self.token:
            raise GrowwAPIError("Groww access token not configured")
        return {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.token}",
            "X-API-VERSION": "1.0",
        }

    def _resolve_token(self) -> str | None:
        if os.environ.get("MOMENTUM_DISABLE_GROWW", "").strip().lower() in {"1", "true", "yes"}:
            return None

        env_token = os.environ.get("GROWW_ACCESS_TOKEN")
        if env_token and env_token.strip():
            return env_token.strip()

        if self._api_key and self._totp_secret:
            try:
                return self.generate_access_token(api_key=self._api_key, totp_secret=self._totp_secret)
            except GrowwAPIError:
                # Fall back to any manually generated token file. The caller will
                # surface the actual read error on quote/portfolio fetch.
                pass
        return read_access_token()

    def refresh_access_token(self) -> bool:
        """Refresh a stale Groww access token using API-key + TOTP credentials."""

        if not self._api_key or not self._totp_secret:
            return False
        self.token = self.generate_access_token(api_key=self._api_key, totp_secret=self._totp_secret)
        self._ltp_cache.clear()
        return True

    def generate_access_token(self, api_key: str, totp_secret: str) -> str:
        """Generate a daily access token from Groww API key + TOTP secret."""

        code = generate_totp(totp_secret)
        url = f"{self.base_url}/token/api/access"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-VERSION": "1.0",
        }
        try:
            response = requests.post(
                url,
                headers=headers,
                json={"key_type": "totp", "totp": code},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise GrowwAPIError(f"Groww token request failed: {exc}") from exc

        if response.status_code >= 400:
            message = response.text[:240].replace("\n", " ")
            raise GrowwAPIError(f"Groww token HTTP {response.status_code}: {message}")
        try:
            body = response.json()
        except ValueError as exc:
            raise GrowwAPIError("Groww token endpoint returned non-JSON response") from exc

        payload = body.get("payload") if isinstance(body, dict) else None
        token = None
        if isinstance(payload, dict):
            token = payload.get("token") or payload.get("access_token") or payload.get("accessToken")
        if not token and isinstance(body, dict):
            token = body.get("token") or body.get("access_token") or body.get("accessToken")
        if not token:
            raise GrowwAPIError("Groww token endpoint did not return token")
        return str(token)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        refreshed = False
        while True:
            try:
                response = requests.get(url, headers=self._headers(), params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                raise GrowwAPIError(f"Groww request failed: {exc}") from exc

            if response.status_code == 401 and not refreshed and self.refresh_access_token():
                refreshed = True
                continue

            if response.status_code >= 400:
                message = response.text[:240].replace("\n", " ")
                raise GrowwAPIError(f"Groww HTTP {response.status_code}: {message}")

            try:
                body = response.json()
            except ValueError as exc:
                raise GrowwAPIError("Groww returned non-JSON response") from exc

            if body.get("status") != "SUCCESS":
                if body.get("errorCode") == 401 and not refreshed and self.refresh_access_token():
                    refreshed = True
                    continue
                error = body.get("error") or {}
                message = error.get("message") or body.get("message") or "Groww response status was not SUCCESS"
                raise GrowwAPIError(str(message))
            return body.get("payload") or {}

    def get_ltp(self, symbols: list[str]) -> dict[str, float]:
        """Fetch NSE CASH latest traded prices for up to many symbols.

        Groww's LTP endpoint supports 50 instruments per request, so we chunk
        under that limit and return keys as bare NSE trading symbols.
        """

        cleaned = sorted({symbol.strip().upper() for symbol in symbols if symbol and symbol.strip()})
        if not cleaned:
            return {}

        output: dict[str, float] = {}
        for group in chunked(cleaned, 50):
            cache_key = tuple(group)
            cached = self._ltp_cache.get(cache_key)
            now = time.time()
            if cached and now - cached[0] <= self.ttl_seconds:
                output.update(cached[1])
                continue

            exchange_symbols = [f"NSE_{symbol}" for symbol in group]
            payload = self._get(
                "/live-data/ltp",
                params={"segment": "CASH", "exchange_symbols": ",".join(exchange_symbols)},
            )
            prices: dict[str, float] = {}
            for exchange_symbol, value in payload.items():
                bare = str(exchange_symbol).split("_", 1)[-1].upper()
                try:
                    prices[bare] = float(value)
                except (TypeError, ValueError):
                    continue
            self._ltp_cache[cache_key] = (now, prices)
            output.update(prices)
        return output

    def get_holdings(self) -> list[dict[str, Any]]:
        payload = self._get("/holdings/user")
        return list(payload.get("holdings") or [])

    def get_positions(self, segment: str = "CASH") -> list[dict[str, Any]]:
        payload = self._get("/positions/user", params={"segment": segment})
        return list(payload.get("positions") or [])
