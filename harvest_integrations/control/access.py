"""Who may press Start: authorisation for the simulator-control routes.

Standard library only; no sockets and no globals, so every rule here is unit
tested with plain dictionaries.

THE MODEL.  Watching is open to anyone who can open the dashboard (as before).
CHANGING something -- starting the simulator, moving the shared camera -- needs
an OPERATOR, and a request is an operator's in exactly two ways:

1. LOCAL OPERATOR.  The launcher published the dashboard on the loopback
   interface only (the default for ``./run_harvest_dashboard.sh``), so the only
   people who can reach it at all are users of this computer.  The server
   cannot see that from a request, so it is TOLD by the launcher
   (``HARVEST_PUBLISHED_BIND``, the very value Compose used for the port
   mapping) and then requires every request to look like one that came through
   that mapping: the TCP peer is this machine (loopback, or the container's own
   gateway, which is where Docker's NAT makes host connections appear from),
   the ``Host`` header names a loopback host (which defeats DNS rebinding), and
   no forwarding header is present.  Forwarding headers are never used to GRANT
   anything: their presence only ever removes the local-operator status, since
   it means a proxy is in front and "local" no longer describes the person.

2. SIGNED-IN OPERATOR.  Anywhere else (a LAN, a reverse proxy) an operator
   signs in with the operator token the launcher wrote to a private file on the
   host.  The token travels once, in a POST body; the browser then holds an
   HttpOnly, SameSite=Strict session cookie.  Everyone else is a viewer.

Every mutation, from either kind of operator, must also be same-origin, carry
``Content-Type: application/json``, and present the CSRF token the server gave
that operator in the status document (a cross-origin page can read neither).
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import secrets
import threading
import time
from typing import Any, Dict, Mapping, Optional, Tuple

COOKIE_NAME = "harvest_operator"
CSRF_HEADER = "X-HARVEST-CSRF"
SESSION_TTL_S = 12 * 3600.0
MAX_SESSIONS = 64
MAX_BODY_BYTES = 1024
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "[::1]")
#: Present on a request that passed through a proxy.  Never trusted for a
#: value; their presence alone ends local-operator status.
FORWARDING_HEADERS = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host",
                      "X-Forwarded-Proto", "X-Real-IP", "Via")

ROLE_OPERATOR_LOCAL = "local_operator"
ROLE_OPERATOR = "operator"
ROLE_VIEWER = "viewer"


def is_loopback_bind(value: Optional[str]) -> bool:
    """True when a published bind address is reachable from this machine only."""
    if not value:
        return False
    text = value.strip().strip("[]")
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def container_gateway(route_text: Optional[str] = None) -> Optional[str]:
    """The default gateway from ``/proc/net/route`` -- in a container, the
    address host connections arrive from through Docker's port mapping."""
    if route_text is None:
        try:
            with open("/proc/net/route", "r", encoding="ascii") as handle:
                route_text = handle.read()
        except OSError:
            return None
    for line in route_text.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 3 and fields[1] == "00000000":
            try:
                raw = bytes.fromhex(fields[2])
                return str(ipaddress.ip_address(raw[::-1]))
            except ValueError:
                return None
    return None


def _host_name(host_header: Optional[str]) -> str:
    host = (host_header or "").strip().lower()
    if host.startswith("["):
        return host.split("]")[0] + "]"
    return host.rsplit(":", 1)[0] if ":" in host else host


def is_local_request(headers: Mapping[str, str], peer: str, *,
                     published_bind: Optional[str], in_container: bool,
                     gateway: Optional[str]) -> bool:
    """Did this request come from a user of this computer?  (Rule 1 above.)"""
    if any(headers.get(name) for name in FORWARDING_HEADERS):
        return False
    if _host_name(headers.get("Host")) not in LOOPBACK_HOSTS:
        return False
    try:
        address = ipaddress.ip_address(peer.split("%")[0])
        if getattr(address, "ipv4_mapped", None):
            address = address.ipv4_mapped
    except ValueError:
        return False
    if in_container:
        # The port must be published on loopback only, AND the connection must
        # come through that mapping (not from another container on the network).
        return (is_loopback_bind(published_bind) and gateway is not None
                and str(address) == gateway)
    return address.is_loopback


def same_origin_mutation(headers: Mapping[str, str], allowed_origins: Any = ()) -> bool:
    """Stricter than the read-only preview rule: a mutation MUST say where it
    came from (every browser sends ``Origin`` on a POST), that origin must be
    this dashboard's own ``Host`` (or an origin the operator listed), and a
    browser's ``Sec-Fetch-Site`` must agree.  ``X-Forwarded-Host`` is ignored."""
    site = (headers.get("Sec-Fetch-Site") or "").strip().lower()
    if site and site != "same-origin":
        return False
    origin = (headers.get("Origin") or "").strip().lower().rstrip("/")
    if not origin or origin == "null":
        return False
    if origin in tuple(allowed_origins or ()):
        return True
    host = (headers.get("Host") or "").strip().lower()
    scheme, _, netloc = origin.partition("://")
    return bool(host) and scheme in ("http", "https") and netloc == host


class RateLimiter:
    """Token buckets keyed by (peer, action).  Bounded memory."""

    def __init__(self, limits: Dict[str, Tuple[float, float]]):
        self._limits = limits                    # action -> (per second, burst)
        self._buckets: Dict[Tuple[str, str], Tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, peer: str, action: str, now: Optional[float] = None) -> bool:
        rate, burst = self._limits[action]
        now = time.monotonic() if now is None else now
        with self._lock:
            if len(self._buckets) > 4096:
                self._buckets.clear()
            tokens, stamp = self._buckets.get((peer, action), (burst, now))
            tokens = min(burst, tokens + (now - stamp) * rate)
            if tokens < 1.0:
                self._buckets[(peer, action)] = (tokens, now)
                return False
            self._buckets[(peer, action)] = (tokens - 1.0, now)
            return True


class OperatorAccess:
    """Roles, sessions and CSRF tokens for one server process."""

    def __init__(self, *, published_bind: Optional[str] = None,
                 in_container: bool = False, gateway: Optional[str] = None,
                 operator_token: Optional[str] = None) -> None:
        self.published_bind = published_bind
        self.in_container = in_container
        self.gateway = gateway
        self._token = operator_token.strip() if operator_token else None
        self._secret = secrets.token_bytes(32)
        self._sessions: Dict[str, float] = {}     # sha256(session id) -> expiry
        self._lock = threading.Lock()
        self.limiter = RateLimiter({"start": (0.2, 6.0), "camera": (15.0, 40.0),
                                    "session": (0.1, 5.0),
                                    # each recheck may run a short subprocess on the host
                                    "recheck": (0.1, 3.0),
                                    # each switch starts or stops one container
                                    "ros": (0.2, 4.0),
                                    # the charging policy: its switch, and one
                                    # request for each tractor of a small fleet
                                    "charging": (1.0, 10.0)})

    @property
    def sign_in_available(self) -> bool:
        return bool(self._token) and len(self._token) >= 24

    # ------------------------------------------------------------- roles --
    def _session_id(self, headers: Mapping[str, str]) -> Optional[str]:
        for part in (headers.get("Cookie") or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == COOKIE_NAME and 16 <= len(value) <= 128:
                return value
        return None

    def _session_valid(self, session_id: Optional[str]) -> bool:
        if not session_id:
            return False
        digest = hashlib.sha256(session_id.encode("utf-8", "replace")).hexdigest()
        with self._lock:
            expiry = self._sessions.get(digest)
            if expiry is None:
                return False
            if expiry < time.time():
                del self._sessions[digest]
                return False
            return True

    def role(self, headers: Mapping[str, str], peer: str) -> str:
        if is_local_request(headers, peer, published_bind=self.published_bind,
                            in_container=self.in_container, gateway=self.gateway):
            return ROLE_OPERATOR_LOCAL
        if self._session_valid(self._session_id(headers)):
            return ROLE_OPERATOR
        return ROLE_VIEWER

    # -------------------------------------------------------------- CSRF --
    def csrf_token(self, headers: Mapping[str, str], peer: str) -> Optional[str]:
        """The token this operator must echo in ``X-HARVEST-CSRF``.  Bound to
        the session (or, for a local operator, to this server process)."""
        role = self.role(headers, peer)
        if role == ROLE_VIEWER:
            return None
        binding = "local" if role == ROLE_OPERATOR_LOCAL else (
            self._session_id(headers) or "")
        return hmac.new(self._secret, binding.encode("utf-8", "replace"),
                        hashlib.sha256).hexdigest()

    def check_mutation(self, headers: Mapping[str, str], peer: str,
                       allowed_origins: Any = ()) -> Optional[Tuple[int, str]]:
        """None when the request may change something, else (status, reason)."""
        if not same_origin_mutation(headers, allowed_origins):
            return 403, "cross_origin"
        content_type = (headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            return 415, "content_type"
        expected = self.csrf_token(headers, peer)
        if expected is None:
            return 403, "operator_required"
        supplied = headers.get(CSRF_HEADER) or ""
        if not hmac.compare_digest(expected.encode(), supplied.encode("utf-8", "replace")):
            return 403, "csrf"
        return None

    # ----------------------------------------------------------- sign-in --
    def sign_in(self, supplied: Any) -> Optional[str]:
        """A new session id for a correct operator token, else None."""
        if not self.sign_in_available or not isinstance(supplied, str):
            return None
        if not hmac.compare_digest(self._token.encode(),
                                   supplied.strip().encode("utf-8", "replace")):
            return None
        session_id = secrets.token_urlsafe(32)
        digest = hashlib.sha256(session_id.encode()).hexdigest()
        with self._lock:
            now = time.time()
            for key in [k for k, v in self._sessions.items() if v < now]:
                del self._sessions[key]
            while len(self._sessions) >= MAX_SESSIONS:
                del self._sessions[min(self._sessions, key=self._sessions.get)]
            self._sessions[digest] = now + SESSION_TTL_S
        return session_id

    @staticmethod
    def cookie(session_id: str, secure: bool = False) -> str:
        return (f"{COOKIE_NAME}={session_id}; Path=/api/simulator; HttpOnly; "
                f"SameSite=Strict; Max-Age={int(SESSION_TTL_S)}"
                + ("; Secure" if secure else ""))


__all__ = ["COOKIE_NAME", "CSRF_HEADER", "FORWARDING_HEADERS", "MAX_BODY_BYTES",
           "OperatorAccess", "ROLE_OPERATOR", "ROLE_OPERATOR_LOCAL", "ROLE_VIEWER",
           "RateLimiter", "container_gateway", "is_local_request",
           "is_loopback_bind", "same_origin_mutation"]
