import os
import re
import json
import asyncio
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus
from playwright.async_api import async_playwright, BrowserContext, Page, TimeoutError as PlaywrightTimeoutError
from loguru import logger

DEFAULT_PROFILE_DIR = os.path.abspath("./linkedin_profile")
DEFAULT_SCREENSHOT_DIR = os.path.abspath("./screenshots")

# JavaScript injected into the active page to label visible interactive elements
# with deterministic `data-pw-agent-id` attributes and extract compact page state.
DOM_STATE_SCRIPT = r"""
(maxTextChars) => {
    // Remove previous agent IDs so numbering stays fresh for the current view
    document.querySelectorAll('[data-pw-agent-id]').forEach(el => {
        el.removeAttribute('data-pw-agent-id');
    });

    const isVisible = (el) => {
        const style = window.getComputedStyle(el);
        if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) {
            return false;
        }
        const rect = el.getBoundingClientRect();
        if (rect.width < 2 || rect.height < 2) {
            return false;
        }
        return true;
    };

    const isInViewport = (rect) => {
        return (
            rect.bottom > 0 &&
            rect.right > 0 &&
            rect.top < window.innerHeight &&
            rect.left < window.innerWidth
        );
    };

    const cleanText = (str, maxLen = 90) => {
        if (!str) return '';
        const s = str.replace(/\s+/g, ' ').trim();
        return s.length > maxLen ? s.slice(0, maxLen - 3) + '...' : s;
    };

    const getAssociatedLabel = (el) => {
        if (el.id) {
            const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
            if (lbl) return cleanText(lbl.innerText, 60);
        }
        const parentLabel = el.closest('label');
        if (parentLabel) return cleanText(parentLabel.innerText, 60);
        return '';
    };

    const selectors = [
        'a[href]',
        'button',
        'input:not([type="hidden"])',
        'textarea',
        'select',
        'summary',
        '[role="button"]',
        '[role="link"]',
        '[role="menuitem"]',
        '[role="option"]',
        '[role="tab"]',
        '[role="checkbox"]',
        '[role="radio"]',
        '[role="switch"]',
        '[role="combobox"]',
        '[role="searchbox"]',
        '[contenteditable="true"]',
        '[contenteditable=""]'
    ].join(',');

    const rawNodes = Array.from(document.querySelectorAll(selectors));
    const seen = new Set();
    const candidates = [];

    for (const el of rawNodes) {
        if (seen.has(el) || !isVisible(el)) continue;
        if (el.disabled || el.getAttribute('aria-disabled') === 'true') continue;
        seen.add(el);

        const rect = el.getBoundingClientRect();
        const tag = el.tagName.toLowerCase();
        const role = el.getAttribute('role') || '';
        const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : '';

        let label =
            cleanText(el.getAttribute('aria-label')) ||
            cleanText(el.getAttribute('placeholder')) ||
            cleanText(el.getAttribute('title')) ||
            cleanText(el.getAttribute('alt')) ||
            getAssociatedLabel(el) ||
            cleanText(el.innerText);

        if (tag === 'input' && (inputType === 'submit' || inputType === 'button') && !label) {
            label = cleanText(el.value);
        }

        const href = tag === 'a' ? (el.getAttribute('href') || '') : '';
        // Skip empty decorative anchors without text/label or href
        if (!label && !href && !['input', 'textarea', 'select'].includes(tag) && !el.isContentEditable) {
            continue;
        }

        const inView = isInViewport(rect);
        candidates.push({ el, tag, role, inputType, label, href, inView, top: rect.top });
    }

    // Prioritize elements currently visible in the viewport, then offscreen elements
    candidates.sort((a, b) => {
        if (a.inView !== b.inView) return a.inView ? -1 : 1;
        return a.top - b.top;
    });

    const maxElements = 90;
    const elements = [];
    for (let i = 0; i < Math.min(candidates.length, maxElements); i++) {
        const item = candidates[i];
        const id = i + 1;
        item.el.setAttribute('data-pw-agent-id', String(id));

        const info = {
            id,
            tag: item.tag,
            in_viewport: item.inView,
        };
        if (item.inputType) info.type = item.inputType;
        if (item.role) info.role = item.role;
        if (item.label) info.label = item.label;
        if (item.href && !item.href.startsWith('javascript:')) {
            info.href = item.href.length > 100 ? item.href.slice(0, 97) + '...' : item.href;
        }
        if (item.tag === 'input' || item.tag === 'textarea') {
            if (item.inputType === 'checkbox' || item.inputType === 'radio') {
                info.checked = Boolean(item.el.checked);
            } else if (item.inputType !== 'password' && item.el.value) {
                info.value = cleanText(item.el.value, 60);
            }
        } else if (item.tag === 'select') {
            const opts = Array.from(item.el.options || []).slice(0, 12).map(o => ({
                value: o.value,
                text: cleanText(o.text, 40),
                selected: o.selected,
            }));
            info.options = opts;
        }
        elements.push(info);
    }

    const rawBodyText = (document.body && document.body.innerText) ? document.body.innerText : '';
    const normalizedText = rawBodyText
        .split('\n')
        .map(line => line.trim())
        .filter(line => line.length > 0)
        .join('\n');
    const clippedText = normalizedText.length > maxTextChars
        ? normalizedText.slice(0, maxTextChars) + '\n...[text truncated]...'
        : normalizedText;

    const scrollHeight = Math.max(document.documentElement.scrollHeight || 0, document.body ? document.body.scrollHeight : 0);
    const viewportHeight = window.innerHeight || 800;
    const scrollY = window.scrollY || 0;

    return {
        url: window.location.href,
        title: document.title,
        scroll: {
            y: Math.round(scrollY),
            viewport_height: Math.round(viewportHeight),
            total_height: Math.round(scrollHeight),
            can_scroll_down: (scrollY + viewportHeight) < (scrollHeight - 20),
            can_scroll_up: scrollY > 20,
        },
        total_interactive_found: candidates.length,
        elements,
        page_text: clippedText,
    };
}
"""


def _pid_is_running(pid: int) -> bool:
    """Checks whether a Linux process with the given PID is currently running."""
    return os.path.exists(f"/proc/{pid}")


class PlaywrightBrowserSession:
    """
    Persistent Playwright Chromium controller exposing general-purpose browser actions
    (navigation, web search, DOM state observation, clicking, typing, forms, tabs, scrolling).
    """

    def __init__(self, user_data_dir: str = DEFAULT_PROFILE_DIR, headless: bool = False):
        self.user_data_dir = user_data_dir
        self.headless = headless
        self._playwright = None
        self._context: Optional[BrowserContext] = None
        self._active_page: Optional[Page] = None
        self._lock = asyncio.Lock()

    def _cleanup_stale_locks(self) -> None:
        """Removes stale Chromium lock files when the recorded PID is no longer alive."""
        lock_file = os.path.join(self.user_data_dir, "SingletonLock")
        if os.path.islink(lock_file):
            try:
                target = os.readlink(lock_file)
                match = re.search(r"-(\d+)$", target)
                if match and _pid_is_running(int(match.group(1))):
                    logger.warning(
                        f"Chromium profile lock belongs to active PID {match.group(1)}; leaving locks intact."
                    )
                    return
            except OSError:
                pass

        for lock_name in ["SingletonLock", "SingletonCookie", "SingletonSocket"]:
            lock_path = os.path.join(self.user_data_dir, lock_name)
            if os.path.exists(lock_path) or os.path.islink(lock_path):
                try:
                    os.remove(lock_path)
                    logger.debug(f"Removed stale Chromium lock: {lock_name}")
                except OSError as e:
                    logger.warning(f"Could not remove lock {lock_name}: {e}")

    def _on_new_page(self, page: Page) -> None:
        """Automatically tracks new tabs/popups opened during browsing."""
        logger.debug(f"New browser tab opened: {page.url}")
        self._active_page = page

        def _on_close(_):
            if self._active_page == page and self._context:
                open_pages = [p for p in self._context.pages if not p.is_closed()]
                self._active_page = open_pages[-1] if open_pages else None

        page.on("close", _on_close)

    async def start(self) -> None:
        """Starts the persistent Chromium browser context if not already running."""
        if self._context:
            return

        os.makedirs(self.user_data_dir, exist_ok=True)
        self._cleanup_stale_locks()
        logger.info(f"Launching Playwright Chromium (headless={self.headless}, profile={self.user_data_dir})")
        self._playwright = await async_playwright().start()
        self._context = await self._playwright.chromium.launch_persistent_context(
            user_data_dir=self.user_data_dir,
            headless=self.headless,
            viewport={"width": 1280, "height": 800},
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
            ],
        )
        self._context.on("page", self._on_new_page)
        pages = [p for p in self._context.pages if not p.is_closed()]
        self._active_page = pages[0] if pages else await self._context.new_page()

    async def close(self) -> None:
        """Cleanly closes the browser context and Playwright runtime."""
        if self._context:
            try:
                await self._context.close()
            except Exception:
                pass
            self._context = None
            self._active_page = None
        if self._playwright:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None

    async def _get_page(self) -> Page:
        """Returns the current active Playwright Page, starting the browser if needed."""
        await self.start()
        assert self._context is not None
        open_pages = [p for p in self._context.pages if not p.is_closed()]
        if self._active_page and not self._active_page.is_closed():
            return self._active_page
        if open_pages:
            self._active_page = open_pages[-1]
            return self._active_page
        self._active_page = await self._context.new_page()
        return self._active_page

    async def _list_tabs_info(self) -> List[Dict[str, Any]]:
        """Collects metadata for all currently open tabs."""
        if not self._context:
            return []
        tabs = []
        active = await self._get_page()
        for idx, p in enumerate(self._context.pages):
            if p.is_closed():
                continue
            try:
                title = await p.title()
            except Exception:
                title = ""
            tabs.append({
                "tab_index": idx,
                "url": p.url,
                "title": title,
                "is_active": p == active,
            })
        return tabs

    async def get_page_state(self, max_text_chars: int = 4500) -> Dict[str, Any]:
        """Captures current URL, title, open tabs, interactive element IDs, and readable page text."""
        async with self._lock:
            page = await self._get_page()
            try:
                await page.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception:
                pass

            try:
                state = await page.evaluate(DOM_STATE_SCRIPT, max_text_chars)
            except Exception as e:
                logger.warning(f"Failed to extract DOM state: {e}")
                state = {
                    "url": page.url,
                    "title": "",
                    "scroll": {},
                    "total_interactive_found": 0,
                    "elements": [],
                    "page_text": "",
                    "error": str(e),
                }

            state["tabs"] = await self._list_tabs_info()
            return state

    async def navigate(self, url: str) -> Dict[str, Any]:
        """Navigates the active tab to the given URL."""
        async with self._lock:
            page = await self._get_page()
            target = url.strip()
            if not target:
                return {"status": "error", "message": "URL cannot be empty."}
            if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", target):
                target = "https://" + target

            try:
                logger.info(f"Navigating to: {target}")
                await page.goto(target, wait_until="domcontentloaded", timeout=25000)
                await page.wait_for_timeout(1200)
                return {
                    "status": "success",
                    "url": page.url,
                    "title": await page.title(),
                }
            except PlaywrightTimeoutError:
                return {
                    "status": "partial",
                    "message": f"Navigation to {target} timed out waiting for DOM load, but page may be partially loaded.",
                    "url": page.url,
                }
            except Exception as e:
                return {"status": "error", "message": f"Navigation failed: {e}"}

    async def web_search(self, query: str, engine: str = "google") -> Dict[str, Any]:
        """Opens a web search results page for the query."""
        q = query.strip()
        if not q:
            return {"status": "error", "message": "Search query cannot be empty."}
        encoded = quote_plus(q)
        if engine.lower() == "duckduckgo":
            url = f"https://duckduckgo.com/?q={encoded}"
        else:
            url = f"https://www.google.com/search?q={encoded}"
        return await self.navigate(url)

    async def click(self, element_id: int, double_click: bool = False) -> Dict[str, Any]:
        """Clicks an interactive element identified by its `data-pw-agent-id`."""
        async with self._lock:
            page = await self._get_page()
            locator = page.locator(f'[data-pw-agent-id="{element_id}"]').first
            try:
                if await locator.count() == 0:
                    return {
                        "status": "error",
                        "message": f"Element [{element_id}] not found on the current page. Call browser_get_page_state to refresh element IDs.",
                    }

                await locator.scroll_into_view_if_needed(timeout=4000)
                prev_pages = len(self._context.pages) if self._context else 1
                if double_click:
                    await locator.dblclick(timeout=6000)
                else:
                    await locator.click(timeout=6000)

                await page.wait_for_timeout(1200)

                # If click opened a new tab, switch active page to it
                if self._context and len(self._context.pages) > prev_pages:
                    newest = [p for p in self._context.pages if not p.is_closed()][-1]
                    self._active_page = newest
                    page = newest
                    try:
                        await page.wait_for_load_state("domcontentloaded", timeout=8000)
                    except Exception:
                        pass

                return {
                    "status": "success",
                    "clicked_id": element_id,
                    "url": page.url,
                    "title": await page.title(),
                }
            except Exception as e:
                return {"status": "error", "message": f"Click on [{element_id}] failed: {e}"}

    async def type_text(
        self,
        element_id: int,
        text: str,
        clear_first: bool = True,
        press_enter: bool = False,
    ) -> Dict[str, Any]:
        """Types text into an input, textarea, or contenteditable element."""
        async with self._lock:
            page = await self._get_page()
            locator = page.locator(f'[data-pw-agent-id="{element_id}"]').first
            try:
                if await locator.count() == 0:
                    return {
                        "status": "error",
                        "message": f"Element [{element_id}] not found. Call browser_get_page_state to refresh IDs.",
                    }

                await locator.scroll_into_view_if_needed(timeout=4000)
                await locator.click(timeout=4000)

                if clear_first:
                    try:
                        await locator.fill("", timeout=3000)
                    except Exception:
                        await page.keyboard.press("Control+a")
                        await page.keyboard.press("Backspace")

                try:
                    if clear_first:
                        await locator.fill(text, timeout=4000)
                    else:
                        await locator.press_sequentially(text, delay=25)
                except Exception:
                    # Fallback for custom contenteditable editors
                    await page.keyboard.type(text, delay=25)

                if press_enter:
                    await page.keyboard.press("Enter")
                    await page.wait_for_timeout(1500)
                else:
                    await page.wait_for_timeout(400)

                return {
                    "status": "success",
                    "element_id": element_id,
                    "typed_length": len(text),
                    "pressed_enter": press_enter,
                    "url": page.url,
                    "title": await page.title(),
                }
            except Exception as e:
                return {"status": "error", "message": f"Typing into [{element_id}] failed: {e}"}

    async def press_key(self, key: str) -> Dict[str, Any]:
        """Presses a keyboard key or shortcut (e.g., Enter, Escape, Tab, ArrowDown, Control+a)."""
        async with self._lock:
            page = await self._get_page()
            try:
                await page.keyboard.press(key)
                await page.wait_for_timeout(800)
                return {"status": "success", "key": key, "url": page.url}
            except Exception as e:
                return {"status": "error", "message": f"Key press '{key}' failed: {e}"}

    async def select_option(self, element_id: int, value_or_label: str) -> Dict[str, Any]:
        """Selects an option from a <select> dropdown by value or visible label."""
        async with self._lock:
            page = await self._get_page()
            locator = page.locator(f'[data-pw-agent-id="{element_id}"]').first
            try:
                if await locator.count() == 0:
                    return {"status": "error", "message": f"Element [{element_id}] not found."}
                try:
                    selected = await locator.select_option(label=value_or_label, timeout=4000)
                except Exception:
                    selected = await locator.select_option(value=value_or_label, timeout=4000)
                await page.wait_for_timeout(500)
                return {"status": "success", "element_id": element_id, "selected": selected}
            except Exception as e:
                return {"status": "error", "message": f"Selecting option on [{element_id}] failed: {e}"}

    async def hover(self, element_id: int) -> Dict[str, Any]:
        """Hovers over an element to reveal menus or tooltips."""
        async with self._lock:
            page = await self._get_page()
            locator = page.locator(f'[data-pw-agent-id="{element_id}"]').first
            try:
                if await locator.count() == 0:
                    return {"status": "error", "message": f"Element [{element_id}] not found."}
                await locator.scroll_into_view_if_needed(timeout=4000)
                await locator.hover(timeout=4000)
                await page.wait_for_timeout(500)
                return {"status": "success", "hovered_id": element_id}
            except Exception as e:
                return {"status": "error", "message": f"Hover on [{element_id}] failed: {e}"}

    async def scroll(self, direction: str = "down", amount: int = 600) -> Dict[str, Any]:
        """Scrolls the page (or inner scrollable container if window does not scroll)."""
        async with self._lock:
            page = await self._get_page()
            dir_norm = direction.lower().strip()
            try:
                result = await page.evaluate(
                    """({direction, amount}) => {
                        const prevY = window.scrollY;
                        if (direction === 'top') {
                            window.scrollTo(0, 0);
                        } else if (direction === 'bottom') {
                            window.scrollTo(0, document.documentElement.scrollHeight);
                        } else {
                            const delta = direction === 'up' ? -Math.abs(amount) : Math.abs(amount);
                            window.scrollBy(0, delta);
                            // Fallback for SPAs whose main content scrolls inside a container
                            if (window.scrollY === prevY) {
                                const centerEl = document.elementFromPoint(window.innerWidth / 2, window.innerHeight / 2);
                                let node = centerEl;
                                while (node && node !== document.body) {
                                    const style = window.getComputedStyle(node);
                                    if ((style.overflowY === 'auto' || style.overflowY === 'scroll') && node.scrollHeight > node.clientHeight) {
                                        node.scrollBy(0, delta);
                                        return { scrolled: 'container', scrollTop: Math.round(node.scrollTop) };
                                    }
                                    node = node.parentElement;
                                }
                            }
                        }
                        return { scrolled: 'window', scrollY: Math.round(window.scrollY) };
                    }""",
                    {"direction": dir_norm, "amount": amount},
                )
                await page.wait_for_timeout(700)
                return {"status": "success", "direction": dir_norm, **result}
            except Exception as e:
                return {"status": "error", "message": f"Scroll failed: {e}"}

    async def go_back(self) -> Dict[str, Any]:
        """Navigates back in browser history."""
        async with self._lock:
            page = await self._get_page()
            try:
                await page.go_back(wait_until="domcontentloaded", timeout=15000)
                await page.wait_for_timeout(1000)
                return {"status": "success", "url": page.url, "title": await page.title()}
            except Exception as e:
                return {"status": "error", "message": f"Go back failed: {e}"}

    async def go_forward(self) -> Dict[str, Any]:
        """Navigates forward in browser history."""
        async with self._lock:
            page = await self._get_page()
            try:
                await page.go_forward(wait_until="domcontentloaded", timeout=15000)
                await page.wait_for_timeout(1000)
                return {"status": "success", "url": page.url, "title": await page.title()}
            except Exception as e:
                return {"status": "error", "message": f"Go forward failed: {e}"}

    async def wait(self, seconds: float = 2.0) -> Dict[str, Any]:
        """Waits briefly for dynamic content to load."""
        clamped = max(0.2, min(float(seconds), 10.0))
        page = await self._get_page()
        await page.wait_for_timeout(int(clamped * 1000))
        return {"status": "success", "waited_seconds": clamped, "url": page.url}

    async def manage_tabs(self, action: str, tab_index: int = 0, url: str = "") -> Dict[str, Any]:
        """Lists, opens, switches, or closes browser tabs."""
        async with self._lock:
            await self.start()
            assert self._context is not None
            act = action.lower().strip()

            if act == "list":
                return {"status": "success", "tabs": await self._list_tabs_info()}

            if act == "new":
                page = await self._context.new_page()
                self._active_page = page
                if url.strip():
                    target = url.strip()
                    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", target):
                        target = "https://" + target
                    await page.goto(target, wait_until="domcontentloaded", timeout=20000)
                    await page.wait_for_timeout(800)
                return {"status": "success", "tabs": await self._list_tabs_info()}

            open_pages = [p for p in self._context.pages if not p.is_closed()]
            if not (0 <= tab_index < len(open_pages)):
                return {"status": "error", "message": f"Invalid tab_index {tab_index}; open tabs: {len(open_pages)}"}

            target_page = open_pages[tab_index]
            if act == "switch":
                self._active_page = target_page
                await target_page.bring_to_front()
                return {"status": "success", "active_url": target_page.url, "tabs": await self._list_tabs_info()}

            if act == "close":
                await target_page.close()
                remaining = [p for p in self._context.pages if not p.is_closed()]
                self._active_page = remaining[-1] if remaining else await self._context.new_page()
                return {"status": "success", "tabs": await self._list_tabs_info()}

            return {"status": "error", "message": f"Unknown tab action '{action}'. Use list, new, switch, or close."}

    async def screenshot(self, filename: str = "browser_screenshot.png") -> Dict[str, Any]:
        """Saves a screenshot of the current browser viewport."""
        async with self._lock:
            page = await self._get_page()
            os.makedirs(DEFAULT_SCREENSHOT_DIR, exist_ok=True)
            safe_name = os.path.basename(filename or "browser_screenshot.png")
            if not safe_name.lower().endswith(".png"):
                safe_name += ".png"
            out_path = os.path.join(DEFAULT_SCREENSHOT_DIR, safe_name)
            await page.screenshot(path=out_path, full_page=False)
            return {"status": "success", "path": out_path, "url": page.url}


# OpenAI-compatible function schemas for all Playwright browser tools
PLAYWRIGHT_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "browser_get_page_state",
            "description": (
                "Inspects the current browser page: returns the URL, title, open tabs, scroll position, "
                "all numbered interactive elements ([id] tag, label, href/value/options), and readable page text. "
                "Always call this when you need to see what is on the page or refresh element IDs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max_text_chars": {
                        "type": "integer",
                        "description": "Maximum characters of visible page text to return (default 4500).",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_navigate",
            "description": "Navigates the active browser tab to any URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target URL, e.g. 'https://news.ycombinator.com' or 'linkedin.com'"}
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_web_search",
            "description": "Performs a web search by opening Google or DuckDuckGo search results for the query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string"},
                    "engine": {
                        "type": "string",
                        "enum": ["google", "duckduckgo"],
                        "description": "Search engine to use (default google; use duckduckgo if Google blocks or asks for CAPTCHA).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_click",
            "description": "Clicks an interactive element by its numeric ID from browser_get_page_state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": "integer", "description": "Numeric element ID shown in the latest page state."},
                    "double_click": {"type": "boolean", "description": "Set true to double-click (default false)."},
                },
                "required": ["element_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_type",
            "description": "Types text into an input, search box, textarea, or contenteditable element by its numeric ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": "integer", "description": "Numeric element ID of the input field."},
                    "text": {"type": "string", "description": "Text to type into the field."},
                    "clear_first": {"type": "boolean", "description": "Clear existing text first (default true)."},
                    "press_enter": {"type": "boolean", "description": "Press Enter right after typing (default false)."},
                },
                "required": ["element_id", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_press_key",
            "description": "Presses a keyboard key or shortcut (e.g. 'Enter', 'Escape', 'Tab', 'ArrowDown', 'Control+a').",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Playwright key name, e.g. 'Enter', 'Escape', 'ArrowDown'."}
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_select_option",
            "description": "Selects an option in a <select> dropdown element by visible label or option value.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": "integer", "description": "Numeric element ID of the <select> element."},
                    "value_or_label": {"type": "string", "description": "Option label or value to select."},
                },
                "required": ["element_id", "value_or_label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_hover",
            "description": "Hovers the mouse over an element to open hover menus or tooltips.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": "integer", "description": "Numeric element ID to hover over."}
                },
                "required": ["element_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_scroll",
            "description": "Scrolls the page or active scrollable panel up, down, to top, or to bottom.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["down", "up", "top", "bottom"],
                        "description": "Scroll direction.",
                    },
                    "amount": {"type": "integer", "description": "Pixels to scroll for up/down (default 600)."},
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_go_back",
            "description": "Goes back to the previous page in browser history.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_go_forward",
            "description": "Goes forward in browser history.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_wait",
            "description": "Waits a few seconds for dynamic content or network requests to finish.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "description": "Seconds to wait (0.2 to 10.0)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_manage_tabs",
            "description": "Lists, opens, switches, or closes browser tabs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "new", "switch", "close"],
                        "description": "Tab operation to perform.",
                    },
                    "tab_index": {"type": "integer", "description": "Zero-based tab index for switch/close."},
                    "url": {"type": "string", "description": "Optional URL when opening a new tab."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_screenshot",
            "description": "Saves a screenshot of the current browser viewport to disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "PNG filename, e.g. 'result.png'."}
                },
            },
        },
    },
]


def format_page_state_for_llm(state: Dict[str, Any]) -> str:
    """Formats the JSON page state into a compact, LLM-friendly text observation."""
    lines = [
        f"URL: {state.get('url', '')}",
        f"TITLE: {state.get('title', '')}",
    ]

    scroll = state.get("scroll") or {}
    if scroll:
        lines.append(
            f"SCROLL: y={scroll.get('y', 0)} / {scroll.get('total_height', 0)} "
            f"(can_scroll_down={scroll.get('can_scroll_down')}, can_scroll_up={scroll.get('can_scroll_up')})"
        )

    tabs = state.get("tabs") or []
    if len(tabs) > 1:
        tab_str = ", ".join(
            f"[{t['tab_index']}{'*' if t.get('is_active') else ''}] {t.get('title') or t.get('url')}"
            for t in tabs
        )
        lines.append(f"OPEN TABS: {tab_str}")

    elements = state.get("elements") or []
    lines.append(f"INTERACTIVE ELEMENTS ({len(elements)} shown of {state.get('total_interactive_found', len(elements))}):")
    for el in elements:
        parts = [f"[{el['id']}] <{el['tag']}"]
        if el.get("type"):
            parts[0] += f" type={el['type']}"
        if el.get("role"):
            parts[0] += f" role={el['role']}"
        parts[0] += ">"
        if el.get("label"):
            parts.append(f"\"{el['label']}\"")
        if "checked" in el:
            parts.append(f"checked={el['checked']}")
        if el.get("value"):
            parts.append(f"value=\"{el['value']}\"")
        if el.get("href"):
            parts.append(f"href=\"{el['href']}\"")
        if el.get("options"):
            opts_preview = ", ".join(f"{o['text']}({o['value']})" for o in el["options"][:6])
            parts.append(f"options=[{opts_preview}]")
        if not el.get("in_viewport", True):
            parts.append("[offscreen]")
        lines.append("  " + " ".join(parts))

    page_text = state.get("page_text", "").strip()
    if page_text:
        lines.append("\nVISIBLE PAGE TEXT:\n" + page_text)

    return "\n".join(lines)
