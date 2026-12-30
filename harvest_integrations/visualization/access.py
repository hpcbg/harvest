"""
Who may fetch the camera preview: the dashboard's own page, and nothing else a
browser is running.

The rest of HARVEST's API answers every origin (``Access-Control-Allow-Origin:
*``) because it was built for a single-user local tool.  A camera picture is a
different kind of data, so the three preview routes are SAME-ORIGIN ONLY:

  * no CORS header is sent, so another site's script cannot read the status;
  * ``Cross-Origin-Resource-Policy: same-origin`` makes a browser refuse to
    render the image in another site's ``<img>``;
  * and the request is refused outright when the browser itself says it came
    from somewhere else (``Sec-Fetch-Site``, ``Origin``, ``Referer``).

This is a browser-side boundary.  It adds nothing against a non-browser client
that can already reach the port -- who can reach the port is decided, as
before, by ``HARVEST_HOST`` and whatever sits in front of it.

Pure stdlib.
"""
from __future__ import annotations

import os
from typing import Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

ALLOWED_ORIGINS_ENV = "HARVEST_PREVIEW_ALLOWED_ORIGINS"

#: Sent with every preview response.
RESPONSE_HEADERS: Tuple[Tuple[str, str], ...] = (
    ("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0"),
    ("Pragma", "no-cache"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("X-Content-Type-Options", "nosniff"),
    ("Vary", "Origin"),
)


def allowed_origins_from_env() -> Tuple[str, ...]:
    """Extra origins an operator trusts, e.g. a reverse proxy that rewrites
    ``Host``.  Comma-separated ``scheme://host[:port]``; empty by default."""
    raw = os.environ.get(ALLOWED_ORIGINS_ENV, "")
    return tuple(o.strip().rstrip("/").lower() for o in raw.split(",") if o.strip())


def _host_of(url: str) -> Optional[str]:
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    return parts.netloc.lower() or None


def _origin_of(url: str) -> Optional[str]:
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if not parts.scheme or not parts.netloc:
        return None
    return f"{parts.scheme}://{parts.netloc}".lower()


def same_origin_request(headers: Mapping[str, str],
                        allowed_origins: Sequence[str] = ()) -> bool:
    """True when the request may read the preview.

    ``headers`` is anything with a case-insensitive ``get`` (the handler's
    ``self.headers``).  Requests with none of the three browser headers -- curl,
    tests, health checks -- are allowed: there is no page to protect them from.
    """
    get = headers.get
    origin = (get("Origin") or "").strip().lower().rstrip("/")
    referer = (get("Referer") or "").strip()
    if origin and origin in allowed_origins:
        return True
    if not origin and referer and (_origin_of(referer) or "") in allowed_origins:
        return True

    site = (get("Sec-Fetch-Site") or "").strip().lower()
    if site:
        # The browser's own statement; it cannot be set by page script.
        # "none" is a direct navigation (the address bar, a bookmark).
        return site in ("same-origin", "none")

    hosts = {h.strip().lower() for h in (get("Host") or "",
                                         get("X-Forwarded-Host") or "") if h.strip()}
    if origin:
        return origin != "null" and _host_of(origin) in hosts
    if referer:
        return _host_of(referer) in hosts
    return True


__all__ = ["ALLOWED_ORIGINS_ENV", "RESPONSE_HEADERS", "allowed_origins_from_env",
           "same_origin_request"]
