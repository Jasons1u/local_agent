"""Owned local browser automation wrapper (isolated Playwright profile, compact DOM snapshots, no MCP bloat)."""
import os
from typing import Protocol
import urllib.parse

from .context import truncate_middle

# Interactive element extractor injected into the page; returns compact numbered targets
_SNAPSHOT_JS = """() => {
  const els = Array.from(document.querySelectorAll(
    'a[href], button, input, textarea, select, [role="button"], [role="link"]'
  ));
  let idx = 0;
  const items = [];
  for (const el of els) {
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    idx += 1;
    el.setAttribute('data-la-id', String(idx));
    const tag = el.tagName.toLowerCase();
    const type = el.getAttribute('type') || '';
    const label = (
      el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') ||
      el.getAttribute('name') || el.getAttribute('value') || ''
    ).replace(/\\s+/g, ' ').trim().slice(0, 70);
    items.push(`[${idx}] ${tag}${type ? '(' + type + ')' : ''} "${label}"`);
    if (items.length >= 60) break;
  }
  const text = (document.body.innerText || '').replace(/\\n{3,}/g, '\\n\\n').trim();
  return {title: document.title, url: location.href, items, text};
}"""

class BrowserBackend(Protocol):
    def execute(self, action: str, params: dict) -> str: ...
    def close(self) -> None: ...


class PlaywrightBrowser:
    """Lazy-loaded local Playwright wrapper using a dedicated isolated profile directory."""

    def __init__(self, profile_dir: str | None = None, headless: bool = False, screenshot_dir: str | None = None):
        self.profile_dir = profile_dir or os.path.expanduser("~/.local/share/local_agent/browser_profile")
        self.screenshot_dir = screenshot_dir or os.path.expanduser("~/.local/share/local_agent/screenshots")
        self.headless = headless
        self._pw = None
        self._ctx = None
        self._page = None

    def _ensure_page(self):
        if self._page is not None:
            return self._page
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as e:
            raise RuntimeError(
                "Playwright is not installed. Run: pip install playwright && playwright install chromium"
            ) from e
        os.makedirs(self.profile_dir, exist_ok=True)
        os.makedirs(self.screenshot_dir, exist_ok=True)
        self._pw = sync_playwright().start()
        self._ctx = self._pw.chromium.launch_persistent_context(
            user_data_dir=self.profile_dir,
            headless=self.headless,
            accept_downloads=False,
        )
        self._page = self._ctx.pages[0] if self._ctx.pages else self._ctx.new_page()
        self._page.set_default_timeout(15000)
        return self._page

    def _snapshot(self, page, max_text_chars: int = 2500) -> str:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                snap = page.evaluate(_SNAPSHOT_JS)
                header = f"Title: {snap['title']}\nURL: {snap['url']}"
                elems = "\n".join(snap["items"]) or "(no interactive elements)"
                body = truncate_middle(snap["text"], max_text_chars)
                return f"{header}\n\nElements:\n{elems}\n\nText:\n{body}"
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if "execution context was destroyed" in msg or "navigation" in msg:
                    page.wait_for_timeout(500 * (attempt + 1))
                    continue
                raise
        return f"Error: page kept navigating while reading snapshot ({last_err})."

    def execute(self, action: str, params: dict) -> str:
        try:
            return self._execute_inner(action, params)
        except Exception as e:
            return f"Error: browser '{action}' failed: {e}"

    def _execute_inner(self, action: str, params: dict) -> str:
        page = self._ensure_page()

        if action == "open":
            url = str(params.get("url") or "").strip()
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme not in ("http", "https"):
                return f"Error: only http/https URLs allowed (got '{parsed.scheme}')."
            page.goto(url, wait_until="domcontentloaded")
            # Let immediate meta-refresh / JS redirects settle before snapshotting
            try:
                page.wait_for_load_state("networkidle", timeout=4000)
            except Exception:
                page.wait_for_timeout(300)
            return self._snapshot(page)

        if action == "read":
            return self._snapshot(page)

        if action == "click":
            eid = str(params.get("element_id") or "").strip()
            if not eid.isdigit():
                return "Error: provide numeric element_id from the latest snapshot."
            loc = page.locator(f'[data-la-id="{eid}"]').first
            loc.click()
            page.wait_for_timeout(400)
            return self._snapshot(page)

        if action == "type":
            eid = str(params.get("element_id") or "").strip()
            text = str(params.get("text") or "")
            if not eid.isdigit():
                return "Error: provide numeric element_id from the latest snapshot."
            loc = page.locator(f'[data-la-id="{eid}"]').first
            loc.fill(text)
            if params.get("press_enter"):
                loc.press("Enter")
                page.wait_for_timeout(400)
            return self._snapshot(page)

        if action == "screenshot":
            name = os.path.basename(str(params.get("name") or "page.png"))
            dest = os.path.join(self.screenshot_dir, name)
            page.screenshot(path=dest, full_page=False)
            return f"Saved screenshot to {dest}"

        return f"Error: unknown browser action '{action}'."

    def close(self) -> None:
        try:
            if self._ctx:
                self._ctx.close()
            if self._pw:
                self._pw.stop()
        except Exception:
            pass
        self._ctx = None
        self._pw = None
        self._page = None
