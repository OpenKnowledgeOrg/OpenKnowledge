"""What the app believes about a request's origin and sender."""

from ipaddress import IPv4Address, IPv6Address, IPv6Network, ip_address

from fastapi import Request

from services.app.settings import Settings
from services.http import Problem, matches

# Set by Cloudflare, which overwrites what a browser sends.
CLIENT_IP_HEADER = "CF-Connecting-IP"
# Added by our own rule at Cloudflare.
EDGE_SECRET_HEADER = "X-OK-Edge-Secret"
_LOOPBACK = ("127.0.0.1", "::1")

type Client = IPv4Address | IPv6Network


def require_edge(request: Request, config: Settings) -> None:
    """Admit only what came through Cloudflare. The settings demand a secret when hosted."""
    if config.ok_edge_secret:
        supplied = request.headers.getlist(EDGE_SECRET_HEADER)
        if len(supplied) != 1 or not matches(config.ok_edge_secret, supplied[0]):
            raise Problem(403, "access_denied")


def require_origin(request: Request, config: Settings) -> str:
    if config.ok_app_mode == "dev":
        server = request.scope.get("server")
        if (
            not server
            or server[0] not in _LOOPBACK
            or not request.client
            or request.client.host not in _LOOPBACK
            or request.url.scheme != "http"
            or any(
                k == "forwarded" or k == "x-real-ip" or k.startswith("x-forwarded-")
                for k in request.headers
            )
        ):
            raise Problem(403, "access_denied")
        address = "[::1]" if server[0] == "::1" else "127.0.0.1"
        origin = f"http://{address}:{server[1]}"
    elif config.hosted and request.url.scheme == "https":
        origin = str(config.ok_app_origin).rstrip("/")
    else:
        raise Problem(403, "access_denied")
    if request.headers.getlist("host") != [origin.split("://")[1]] or request.headers.getlist(
        "origin"
    ) not in ([], [origin]):
        raise Problem(403, "access_denied")
    return origin


def identify(request: Request, config: Settings) -> Client:
    """Return the key for limits. Keep it in memory only and never log it."""
    if config.ok_app_mode == "dev":
        supplied = [request.client.host] if request.client else []
    else:
        supplied = request.headers.getlist(CLIENT_IP_HEADER)
    try:
        [value] = supplied
        address = ip_address(value)
    except ValueError:
        raise Problem(403, "access_denied") from None
    if isinstance(address, IPv6Address):
        if address.scope_id is not None:
            raise Problem(403, "access_denied")
        # One subscriber usually holds a whole /64.
        return address.ipv4_mapped or IPv6Network((address, 64), strict=False)
    return address
