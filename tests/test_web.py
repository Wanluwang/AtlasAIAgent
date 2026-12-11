
import pytest

from atlas.app.tools import web


@pytest.mark.asyncio
async def test_search_returns_structured_results(monkeypatch):
    html = """
    <div class="result">
        <a class="result__a" href="https://example.com/page">
            Example Page
        </a>
        <a class="result__snippet">Example description</a>
    </div>
    """

    async def fake_request(url):
        return url, html.encode(), "text/html"

    monkeypatch.setattr(web, "_request_public_url", fake_request)

    results = await web.search("example", max_results=5)

    assert len(results) == 1
    assert results[0] == {
        "title": "Example Page",
        "url": "https://example.com/page",
        "snippet": "Example description",
    }


@pytest.mark.asyncio
async def test_search_respects_max_results(monkeypatch):
    html = "".join(
        f"""
        <div class="result">
            <a class="result__a" href="https://example.com/{i}">
                Page {i}
            </a>
            <a class="result__snippet">Snippet {i}</a>
        </div>
        """
        for i in range(5)
    )

    async def fake_request(url):
        return url, html.encode(), "text/html"

    monkeypatch.setattr(web, "_request_public_url", fake_request)

    results = await web.search("example", max_results=2)

    assert len(results) == 2


@pytest.mark.asyncio
async def test_search_unwraps_duckduckgo_redirect(monkeypatch):
    html = """
    <div class="result">
        <a class="result__a"
           href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Farticle">
            Example Article
        </a>
        <a class="result__snippet">Article snippet</a>
    </div>
    """

    async def fake_request(url):
        return url, html.encode(), "text/html"

    monkeypatch.setattr(web, "_request_public_url", fake_request)

    results = await web.search("example")

    assert results[0]["url"] == "https://example.com/article"


@pytest.mark.asyncio
async def test_search_validates_query():
    with pytest.raises(ValueError):
        await web.search("   ")


@pytest.mark.asyncio
async def test_search_validates_max_results():
    with pytest.raises(ValueError):
        await web.search("example", max_results=0)

    with pytest.raises(ValueError):
        await web.search("example", max_results=11)

    with pytest.raises(TypeError):
        await web.search("example", max_results=True)


@pytest.mark.asyncio
async def test_fetch_page_extracts_clean_text(monkeypatch):
    html = """
    <html>
      <head>
        <title>Example</title>
        <script>alert('bad')</script>
        <style>.hidden { display: none; }</style>
      </head>
      <body>
        <header>Site Header</header>
        <nav>Navigation Menu</nav>
        <main>
          <h1>Useful Article</h1>
          <p>This is the actual article content.</p>
        </main>
        <footer>Site Footer</footer>
      </body>
    </html>
    """

    async def fake_request(url):
        return url, html.encode(), "text/html"

    monkeypatch.setattr(web, "_request_public_url", fake_request)

    result = await web.fetch_page("https://example.com")

    assert "Useful Article" in result
    assert "actual article content" in result
    assert "alert" not in result
    assert "Navigation Menu" not in result
    assert "Site Footer" not in result


@pytest.mark.asyncio
async def test_fetch_page_respects_max_chars(monkeypatch):
    html = "<main>" + ("A" * 1000) + "</main>"

    async def fake_request(url):
        return url, html.encode(), "text/html"

    monkeypatch.setattr(web, "_request_public_url", fake_request)

    result = await web.fetch_page(
        "https://example.com",
        max_chars=100,
    )

    assert len(result) == 100


@pytest.mark.asyncio
async def test_fetch_page_rejects_invalid_max_chars():
    with pytest.raises(ValueError):
        await web.fetch_page("https://example.com", max_chars=0)

    with pytest.raises(TypeError):
        await web.fetch_page("https://example.com", max_chars=True)


@pytest.mark.asyncio
async def test_fetch_page_rejects_non_html(monkeypatch):
    async def fake_request(url):
        return url, b"some image data", "image/png"

    monkeypatch.setattr(web, "_request_public_url", fake_request)

    with pytest.raises(web.WebRequestError):
        await web.fetch_page("https://example.com/image.png")


@pytest.mark.asyncio
async def test_validate_url_rejects_localhost():
    with pytest.raises(web.UnsafeURLError):
        await web._validate_url("http://localhost:8000")


@pytest.mark.asyncio
async def test_validate_url_rejects_private_ip():
    with pytest.raises(web.UnsafeURLError):
        await web._validate_url("http://127.0.0.1:8000")

    with pytest.raises(web.UnsafeURLError):
        await web._validate_url("http://192.168.1.1")


@pytest.mark.asyncio
async def test_validate_url_rejects_non_http_scheme():
    with pytest.raises(web.UnsafeURLError):
        await web._validate_url("file:///etc/passwd")

    with pytest.raises(web.UnsafeURLError):
        await web._validate_url("ftp://example.com")


@pytest.mark.asyncio
async def test_validate_url_rejects_credentials():
    with pytest.raises(web.UnsafeURLError):
        await web._validate_url(
            "https://user:password@example.com"
        )


@pytest.mark.asyncio
async def test_request_rechecks_redirect_destination(monkeypatch):
    calls = []

    async def fake_validate(url):
        calls.append(url)

        if "127.0.0.1" in url:
            raise web.UnsafeURLError("Private destination")

        return url

    class FakeResponse:
        status_code = 302
        headers = {"location": "http://127.0.0.1:8000"}

    class FakeStreamContext:
        async def __aenter__(self):
            return FakeResponse()

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def stream(self, *args, **kwargs):
            return FakeStreamContext()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(web, "_validate_url", fake_validate)
    monkeypatch.setattr(web.httpx, "AsyncClient", FakeClient)

    with pytest.raises(web.UnsafeURLError):
        await web._request_public_url("https://example.com")

    assert len(calls) == 2
    assert "127.0.0.1" in calls[1]


@pytest.mark.asyncio
async def test_search_reports_network_errors(monkeypatch):
    async def fake_request(url):
        raise web.WebRequestError("Connection timeout")

    monkeypatch.setattr(web, "_request_public_url", fake_request)

    with pytest.raises(web.WebRequestError, match="Connection timeout"):
        await web.search("example")
