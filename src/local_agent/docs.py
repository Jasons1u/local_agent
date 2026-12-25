"""Owned local docs fetcher & cache (lightweight Context7 alternative, pure stdlib, zero telemetry)."""
import hashlib
from html.parser import HTMLParser
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from .context import truncate_middle

_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header"}
_BLOCK_TAGS = {"p", "div", "section", "article", "li", "h1", "h2", "h3", "h4", "pre", "tr", "br"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_pre = False
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
        elif t == "pre":
            self._in_pre = True
            self.parts.append("\n```\n")
        elif t in _BLOCK_TAGS and self._skip_depth == 0:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "pre":
            self._in_pre = False
            self.parts.append("\n```\n")
        elif t in _BLOCK_TAGS and self._skip_depth == 0:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self.parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return parser.get_text()


class DocsFetcher:
    """Fetches official documentation pages / local markdown files and caches them locally."""

    def __init__(self, cache_dir: str, max_age_s: int = 7 * 86400, timeout_s: float = 15.0):
        self.cache_dir = cache_dir
        self.max_age_s = max_age_s
        self.timeout_s = timeout_s
        os.makedirs(self.cache_dir, exist_ok=True)

    def _cache_path(self, key: str) -> str:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return os.path.join(self.cache_dir, f"{digest}.json")

    def _read_cache(self, key: str) -> str | None:
        fp = self._cache_path(key)
        if not os.path.isfile(fp):
            return None
        try:
            with open(fp, encoding="utf-8") as f:
                data = json.load(f)
            if time.time() - float(data.get("ts", 0)) <= self.max_age_s:
                return str(data.get("text", ""))
        except (ValueError, OSError):
            pass
        return None

    def _write_cache(self, key: str, source: str, text: str) -> None:
        fp = self._cache_path(key)
        tmp = fp + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "source": source, "text": text}, f, ensure_ascii=False)
        os.replace(tmp, fp)

    def fetch_url(self, url: str, query: str = "", max_chars: int = 4000, use_cache: bool = True) -> str:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return f"Error: only http/https URLs supported (got '{parsed.scheme}')."
        cached = self._read_cache(url) if use_cache else None
        if cached is not None:
            text = cached
            src = f"{url} (cached)"
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "local-agent-docs/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    ctype = resp.headers.get("Content-Type", "")
                    raw = resp.read(2_000_000).decode("utf-8", errors="replace")
            except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
                return f"Error fetching {url}: {e}"
            text = html_to_text(raw) if ("html" in ctype.lower() or "<html" in raw[:500].lower()) else raw.strip()
            self._write_cache(url, url, text)
            src = url

        if query:
            text = _extract_matching_sections(text, query, max_chars)
        else:
            text = truncate_middle(text, max_chars)
        return f"Docs: {src}\n\n{text}"

    def read_local_doc(self, path: str, query: str = "", max_chars: int = 4000) -> str:
        if not os.path.isfile(path):
            return f"Error: doc file not found: {path}"
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if query:
            text = _extract_matching_sections(text, query, max_chars)
        else:
            text = truncate_middle(text, max_chars)
        return f"Local doc: {path}\n\n{text}"


def _extract_matching_sections(text: str, query: str, max_chars: int) -> str:
    """Keep paragraphs matching query terms (compact, high-signal for smaller contexts)."""
    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_.-]{2,}", query)]
    if not terms:
        return truncate_middle(text, max_chars)
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    scored = []
    for idx, p in enumerate(paras):
        low = p.lower()
        score = sum(low.count(t) for t in terms)
        if score > 0:
            scored.append((score, idx, p))
    if not scored:
        return f"(no exact matches for {query!r}; showing overview)\n" + truncate_middle(text, max_chars)
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked: list[tuple[int, str]] = []
    used = 0
    for _, idx, p in scored:
        if used + len(p) + 2 > max_chars and picked:
            break
        picked.append((idx, p))
        used += len(p) + 2
    picked.sort(key=lambda x: x[0])
    return truncate_middle("\n\n".join(p for _, p in picked), max_chars)


def web_search(query: str, max_results: int = 5, timeout_s: float = 12.0, search_url: str = "") -> str:
    """Query a user-configured JSON search endpoint (e.g., self-hosted SearXNG via LOCAL_AGENT_SEARCH_URL)."""
    q = (query or "").strip()
    if not q:
        return "Error: empty search query."
    endpoint = (search_url or os.environ.get("LOCAL_AGENT_SEARCH_URL", "")).strip()
    if not endpoint:
        return (
            "Error: web_search requires LOCAL_AGENT_SEARCH_URL pointing to a JSON search endpoint "
            "(for example a self-hosted SearXNG instance)."
        )
    sep = "&" if "?" in endpoint else "?"
    params = urllib.parse.urlencode({"q": q, "format": "json"})
    url = f"{endpoint}{sep}{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "local-agent/1.0", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read(1_000_000).decode("utf-8", errors="replace")
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
        return f"Error searching web: {e}"

    try:
        data = json.loads(raw)
    except ValueError:
        return f"Error: search endpoint did not return JSON ({endpoint})."

    results = data.get("results") or []
    if not results:
        return f"No web results found for {q!r}."

    out = []
    for idx, item in enumerate(results[:max_results]):
        title = str(item.get("title") or "").strip()
        real_url = str(item.get("url") or "").strip()
        snip = re.sub(r"\s+", " ", str(item.get("content") or item.get("snippet") or "")).strip()
        out.append(f"{idx + 1}. {title}\n   {real_url}" + (f"\n   {snip[:220]}" if snip else ""))
    return "\n\n".join(out)
