"""SSRF protection, URL validation, DNS resolution checks, and content-type guards."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlparse

ALLOWED_SCHEMES = {"http", "https"}
BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata",
}
ALLOWED_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
)


class UnsafeURLError(ValueError):
    """Raised when a URL fails SSRF, scheme, IP, DNS, or safety checks."""


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address is private, loopback, link-local, reserved, or non-public."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_blocked_ip(ip_obj.ipv4_mapped)

    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def validate_url_syntax(raw_url: str) -> str:
    """Validate URL scheme, hostname, and absence of credentials or local hostnames."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise UnsafeURLError("URL must be a non-empty string.")

    cleaned = raw_url.strip()
    parsed = urlparse(cleaned)

    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise UnsafeURLError(
            f"Unsupported URL scheme '{parsed.scheme}'. Only HTTP and HTTPS are permitted."
        )

    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs containing embedded credentials are not permitted.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise UnsafeURLError("URL is missing a valid hostname.")

    if (
        hostname in BLOCKED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise UnsafeURLError(f"Blocked local or internal hostname '{hostname}'.")

    # Reject literal private/loopback/reserved IP addresses immediately
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None and _is_blocked_ip(ip_literal):
        raise UnsafeURLError(f"Blocked non-public IP address '{hostname}'.")

    return cleaned


def _resolve_hostname_ips(hostname: str, port: int | None) -> list[str]:
    """Resolve hostname via DNS and validate all returned IP addresses."""
    lookup_port = port or 443
    try:
        infos = socket.getaddrinfo(hostname, lookup_port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"DNS resolution failed for '{hostname}': {exc}") from exc

    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0]).split("%")[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise UnsafeURLError(f"Invalid resolved IP '{ip_str}' for '{hostname}'.") from exc

        if _is_blocked_ip(ip_obj):
            raise UnsafeURLError(
                f"Blocked destination '{hostname}' resolving to non-public IP '{ip_str}'."
            )
        ips.append(ip_str)

    if not ips:
        raise UnsafeURLError(f"No public IP addresses resolved for '{hostname}'.")

    return ips


async def validate_public_url(raw_url: str) -> str:
    """Validate URL syntax, public hostname, and DNS-resolved IP addresses."""
    cleaned = validate_url_syntax(raw_url)
    parsed = urlparse(cleaned)
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")

    try:
        ipaddress.ip_address(hostname)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False

    if not is_ip_literal:
        await asyncio.to_thread(_resolve_hostname_ips, hostname, parsed.port)

    return cleaned


def validate_content_type(content_type_header: str | None) -> str:
    """Verify the HTTP response Content-Type is an allowed readable text/HTML format."""
    raw = (content_type_header or "").split(";")[0].strip().lower()
    if not raw:
        return "text/html"
    if raw not in ALLOWED_CONTENT_TYPES:
        raise UnsafeURLError(
            f"Unsupported content type '{raw}'. Only HTML and plain text pages can be read."
        )
    return raw
