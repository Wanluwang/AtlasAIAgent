
from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from dataclasses import dataclass
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup


USER_AGENT = (
    "Mozilla/5.0 (compatible; AtlasAIAgent/1.0; "
    "+https://example.com/bot)"
)

MAX_RESPONSE_BYTES = 2_000_000
MAX_REDIRECTS = 3
REQUEST_TIMEOUT = httpx.Timeout(10.0, connect=5.0)


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class WebToolError(Exception):
    """Base exception for web tool errors."""


class UnsafeURLError(WebToolError):
    """Raised when a URL points to an unsafe destination."""


class WebRequestError(WebToolError):
    """Raised when a web request fails."""


async def _validate_url(url: str) -> str:
    """
    Accept only public HTTP/HTTPS destinations.

    Resolve the hostname and reject local/private IP addresses.
    """
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise UnsafeURLError("Invalid URL.") from exc

    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURLError("Only HTTP and HTTPS URLs are allowed.")

    if not parsed.hostname:
        raise UnsafeURLError("URL must contain a hostname.")

    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs containing credentials are not allowed.")

    hostname = parsed.hostname.lower()

    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise UnsafeURLError("Localhost destinations are not allowed.")

    if hostname.endswith(".local"):
        raise UnsafeURLError("Local network destinations are not allowed.")

    try:
        addresses = await asyncio.to_thread(
            socket.getaddrinfo,
            hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            socket.AF_UNSPEC,
            socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise WebRequestError(
            f"Unable to resolve hostname: {hostname}"
        ) from exc

    if not addresses:
        raise WebRequestError("Hostname resolved to no addresses.")

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])

        if not ip.is_global:
            raise UnsafeURLError(
                f"Non-public IP destinations are not allowed: {ip}"
            )

    return url


async def _request_public_url(url: str) -> tuple[str, bytes, str]:
    """
    Fetch a public URL while checking every redirect destination.

    Redirects are handled manually to prevent redirects to private networks.
    """
    current_url = url

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=False,
        trust_env=False,
    ) as client:

        for redirect_count in range(MAX_REDIRECTS + 1):
            await _validate_url(current_url)

            try:
                async with client.stream("GET", current_url) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        if redirect_count >= MAX_REDIRECTS:
                            raise WebRequestError(
                                "Maximum redirect count exceeded."
                            )

                        location = response.headers.get("location")
                        if not location:
                            raise WebRequestError(
                                "Redirect response has no Location header."
                            )

                        current_url = urljoin(current_url, location)
                        continue

                    response.raise_for_status()

                    content_length = response.headers.get("content-length")
                    if content_length:
                        try:
                            if int(content_length) > MAX_RESPONSE_BYTES:
                                raise WebRequestError(
                                    "Response exceeds maximum size."
                                )
                        except ValueError:
                            raise WebRequestError(
                                "Invalid Content-Length header."
                            )

                    content = bytearray()

                    async for chunk in response.aiter_bytes():
                        content.extend(chunk)

                        if len(content) > MAX_RESPONSE_BYTES:
                            raise WebRequestError(
                                "Response exceeds maximum size."
                            )

                    content_type = response.headers.get(
                        "content-type", ""
                    )

                    return current_url, bytes(content), content_type

            except httpx.HTTPError as exc:
                raise WebRequestError(
                    f"HTTP request failed: {type(exc).__name__}: {exc}"
                ) from exc

    raise WebRequestError("Unable to retrieve URL.")


async def search(
    query: str,
    max_results: int = 5,
) -> list[dict[str, str]]:
    """
    Search the web using DuckDuckGo HTML.

    Returns dictionaries containing title, url, and snippet.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise TypeError("max_results must be an integer.")

    if not 1 <= max_results <= 10:
        raise ValueError("max_results must be between 1 and 10.")

    search_url = (
        "https://html.duckduckgo.com/html/?q="
        + quote_plus(query.strip())
    )

    try:
        _, content, _ = await _request_public_url(search_url)
    except WebToolError:
        raise
    except Exception as exc:
        raise WebRequestError(
            f"Search failed: {type(exc).__name__}"
        ) from exc

    soup = BeautifulSoup(content, "html.parser")
    print("Search response length:", len(content))
    print("Page title:", soup.title.get_text(strip=True) if soup.title else "No title")
    print("Result elements:", len(soup.select(".result")))
    print("HTML preview:", soup.get_text(" ", strip=True)[:500])

    results: list[dict[str, str]] = []

    for item in soup.select(".result"):
        link = item.select_one(".result__a")
        snippet_element = item.select_one(".result__snippet")

        if not link:
            continue

        title = link.get_text(" ", strip=True)
        raw_url = link.get("href", "")

        if not title or not raw_url:
            continue

        # DuckDuckGo may wrap destinations in a redirect URL.
        parsed = urlparse(raw_url)
        if "duckduckgo.com" in (parsed.hostname or ""):
            destination = parse_qs(parsed.query).get("uddg", [])
            if destination:
                raw_url = destination[0]

        if not raw_url.startswith(("http://", "https://")):
            continue

        snippet = (
            snippet_element.get_text(" ", strip=True)
            if snippet_element
            else ""
        )

        results.append(
            {
                "title": title,
                "url": raw_url,
                "snippet": snippet,
            }
        )

        if len(results) >= max_results:
            break

    return results


async def fetch_page(
    url: str,
    max_chars: int = 3500,
) -> str:
    """
    Retrieve a web page and extract readable text.

    Removes scripts, styles, navigation, headers, footers,
    and other common non-content elements.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string.")

    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        raise TypeError("max_chars must be an integer.")

    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero.")

    _, content, content_type = await _request_public_url(url)

    if content_type and not (
        "text/html" in content_type
        or "application/xhtml+xml" in content_type
    ):
        raise WebRequestError(
            f"Unsupported content type: {content_type}"
        )

    soup = BeautifulSoup(content, "html.parser")

    for element in soup(
        [
            "script",
            "style",
            "noscript",
            "svg",
            "nav",
            "header",
            "footer",
            "aside",
            "form",
            "iframe",
        ]
    ):
        element.decompose()

    # Remove common cookie and advertisement containers.
    noise_pattern = re.compile(
        r"(cookie|advert|navigation|sidebar|social|popup)",
        re.IGNORECASE,
    )

    for element in soup.find_all(
        attrs={"class": noise_pattern}
    ):
        element.decompose()

    for element in soup.find_all(
        attrs={"id": noise_pattern}
    ):
        element.decompose()

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    text = main.get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()

    return text[:max_chars]
