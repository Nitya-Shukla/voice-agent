import os
import json
import asyncio
from typing import Any, Dict, List, Optional
from openai import AsyncOpenAI
from dotenv import load_dotenv
from loguru import logger

import sheet_sync
from sheet_formatter import format_google_sheet
from playwright_tools import (
    PlaywrightBrowserSession,
    PLAYWRIGHT_TOOL_SCHEMAS,
    format_page_state_for_llm,
)

load_dotenv()

SHEET_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "sheet_list_companies",
            "description": "Lists all tracked companies and their LinkedIn URLs from the user's Google Sheet.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sheet_get_rows",
            "description": "Fetches rows from the Google Sheet so you can inspect existing contacts, roles, emails, or companies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of rows to return including header (default 50).",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sheet_append_contact",
            "description": "Appends a contact/person record (e.g. found while browsing LinkedIn or a website) to the user's Google Sheet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "company_name": {"type": "string"},
                    "company_linkedin": {"type": "string"},
                    "people": {"type": "string", "description": "Full name of the person"},
                    "role": {"type": "string", "description": "Job title or role"},
                    "linkedin_url": {"type": "string", "description": "Profile or source URL"},
                    "email": {"type": "string", "description": "Email address or 'Not Found'"},
                    "phone": {"type": "string", "description": "Phone number or 'Not Found'"},
                },
                "required": ["company_name", "people", "role"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sheet_update_email",
            "description": "Updates the Email (and optional Phone) for an existing person in the Google Sheet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "people": {"type": "string", "description": "Exact person name in the sheet"},
                    "email": {"type": "string"},
                    "phone": {"type": "string"},
                },
                "required": ["people", "email"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sheet_format",
            "description": "Reorganizes and formats the Google Sheet grouped cleanly by company.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

AGENT_SYSTEM_PROMPT = """You are an autonomous Playwright browser automation agent controlling a real, live Chromium browser.
You can perform any web task a human does in a browser: searching the web, navigating websites, clicking links and buttons, filling forms, selecting dropdowns, scrolling, switching tabs, reading articles, inspecting web apps, and reading or updating the user's Google Sheet.

How to operate:
1. Each browser observation gives you the current URL, title, open tabs, numbered INTERACTIVE ELEMENTS ([id] <tag> "label"...), and VISIBLE PAGE TEXT.
2. Always use the numeric element IDs from the most recent observation when calling browser_click, browser_type, browser_select_option, or browser_hover.
3. If an element isn't visible yet, scroll down/up or wait briefly for dynamic content to load.
4. If Google Search shows a CAPTCHA or consent wall, switch to DuckDuckGo via browser_web_search(query=..., engine="duckduckgo") or navigate directly to a relevant website instead of trying to bypass any CAPTCHA.
5. Never bypass CAPTCHAs, 2FA, or login prompts—if a task requires login, 2FA, or solving a CAPTCHA, pause immediately and report clearly to the user so they can complete it in the open browser window.
6. Never submit irreversible actions (purchases, payments, account deletion, sending emails/messages, or final job applications) without stopping to ask the user for explicit confirmation first.
7. Only report facts, URLs, names, or results that you directly observed in tool outputs or page text.
8. When the task is complete (or blocked), reply concisely with a clear factual summary of what you did and found."""

STATE_CHANGING_ACTIONS = {
    "browser_navigate",
    "browser_web_search",
    "browser_click",
    "browser_type",
    "browser_press_key",
    "browser_select_option",
    "browser_hover",
    "browser_scroll",
    "browser_go_back",
    "browser_go_forward",
    "browser_wait",
    "browser_manage_tabs",
}


class BrowserAgent:
    """Autonomous multi-step Playwright agent powered by an OpenAI-compatible tool-calling LLM."""

    def __init__(
        self,
        browser: Optional[PlaywrightBrowserSession] = None,
        headless: bool = False,
        max_steps: int = 18,
    ):
        self.browser = browser or PlaywrightBrowserSession(headless=headless)
        self.max_steps = max_steps
        self.model = os.getenv("OPENAI_MODEL", "combo/smart-fallback")
        self.client = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
        self._all_tools = PLAYWRIGHT_TOOL_SCHEMAS + SHEET_TOOL_SCHEMAS

    async def _execute_tool(self, name: str, args: Dict[str, Any]) -> str:
        """Executes a single browser or sheet tool call and returns serialized output."""
        logger.info(f"[BrowserAgent] Tool -> {name}({json.dumps(args, ensure_ascii=False)})")

        try:
            if name == "browser_get_page_state":
                state = await self.browser.get_page_state(
                    max_text_chars=int(args.get("max_text_chars", 4500))
                )
                return format_page_state_for_llm(state)

            if name == "browser_navigate":
                res = await self.browser.navigate(args.get("url", ""))
            elif name == "browser_web_search":
                res = await self.browser.web_search(
                    query=args.get("query", ""),
                    engine=args.get("engine", "google"),
                )
            elif name == "browser_click":
                res = await self.browser.click(
                    element_id=int(args["element_id"]),
                    double_click=bool(args.get("double_click", False)),
                )
            elif name == "browser_type":
                res = await self.browser.type_text(
                    element_id=int(args["element_id"]),
                    text=str(args.get("text", "")),
                    clear_first=bool(args.get("clear_first", True)),
                    press_enter=bool(args.get("press_enter", False)),
                )
            elif name == "browser_press_key":
                res = await self.browser.press_key(str(args.get("key", "")))
            elif name == "browser_select_option":
                res = await self.browser.select_option(
                    element_id=int(args["element_id"]),
                    value_or_label=str(args.get("value_or_label", "")),
                )
            elif name == "browser_hover":
                res = await self.browser.hover(element_id=int(args["element_id"]))
            elif name == "browser_scroll":
                res = await self.browser.scroll(
                    direction=str(args.get("direction", "down")),
                    amount=int(args.get("amount", 600)),
                )
            elif name == "browser_go_back":
                res = await self.browser.go_back()
            elif name == "browser_go_forward":
                res = await self.browser.go_forward()
            elif name == "browser_wait":
                res = await self.browser.wait(seconds=float(args.get("seconds", 2.0)))
            elif name == "browser_manage_tabs":
                res = await self.browser.manage_tabs(
                    action=str(args.get("action", "list")),
                    tab_index=int(args.get("tab_index", 0)),
                    url=str(args.get("url", "")),
                )
            elif name == "browser_screenshot":
                res = await self.browser.screenshot(filename=str(args.get("filename", "browser_screenshot.png")))
                return json.dumps(res, ensure_ascii=False)

            # Google Sheet tools
            elif name == "sheet_list_companies":
                companies = await sheet_sync.get_companies()
                return json.dumps({"status": "success", "companies": companies, "total": len(companies)}, ensure_ascii=False)
            elif name == "sheet_get_rows":
                rows = await sheet_sync.get_sheet_rows()
                limit = int(args.get("limit", 50))
                return json.dumps({"status": "success", "rows": rows[:limit], "total_rows": len(rows)}, ensure_ascii=False)
            elif name == "sheet_append_contact":
                ok = await sheet_sync.append_recruiter(
                    company_name=str(args.get("company_name", "")),
                    company_linkedin=str(args.get("company_linkedin", "")),
                    people=str(args.get("people", "")),
                    role=str(args.get("role", "")),
                    linkedin_url=str(args.get("linkedin_url", "")),
                    email=str(args.get("email", "Not Found")),
                    phone=str(args.get("phone", "Not Found")),
                )
                return json.dumps({"status": "success" if ok else "error", "synced": ok}, ensure_ascii=False)
            elif name == "sheet_update_email":
                ok = await sheet_sync.update_email(
                    people=str(args.get("people", "")),
                    email=str(args.get("email", "")),
                    phone=args.get("phone"),
                )
                return json.dumps({"status": "success" if ok else "error", "synced": ok}, ensure_ascii=False)
            elif name == "sheet_format":
                res = await format_google_sheet()
                return json.dumps(res, ensure_ascii=False)
            else:
                return json.dumps({"status": "error", "message": f"Unknown tool: {name}"})

            # Attach fresh page state after browser actions so the LLM doesn't spend an extra turn observing
            if name in STATE_CHANGING_ACTIONS:
                state = await self.browser.get_page_state()
                return (
                    f"ACTION RESULT: {json.dumps(res, ensure_ascii=False)}\n\n"
                    f"CURRENT PAGE STATE:\n{format_page_state_for_llm(state)}"
                )

            return json.dumps(res, ensure_ascii=False)

        except Exception as e:
            logger.exception(f"Error executing tool {name}: {e}")
            return json.dumps({"status": "error", "message": str(e)}, ensure_ascii=False)

    @staticmethod
    def _compact_old_observations(messages: List[Dict[str, Any]], keep_recent: int = 2) -> None:
        """Trims verbose older page-state snapshots in-place to keep context lean."""
        state_indices = [
            i for i, m in enumerate(messages)
            if m.get("role") == "tool" and "CURRENT PAGE STATE:" in str(m.get("content", ""))
        ]
        for idx in state_indices[:-keep_recent]:
            content = str(messages[idx]["content"])
            header, _sep, _rest = content.partition("CURRENT PAGE STATE:")
            messages[idx]["content"] = header.strip() + "\n[older page state compacted]"

    async def run_task(self, task: str) -> Dict[str, Any]:
        """Runs a multi-step autonomous Playwright task until completion or max_steps."""
        await self.browser.start()
        initial_state = await self.browser.get_page_state()

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"TASK: {task}\n\n"
                    f"INITIAL BROWSER STATE:\n{format_page_state_for_llm(initial_state)}"
                ),
            },
        ]

        steps_used = 0
        for step in range(1, self.max_steps + 1):
            steps_used = step
            self._compact_old_observations(messages, keep_recent=2)

            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self._all_tools,
                tool_choice="auto",
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                final_text = (msg.content or "").strip()
                page = await self.browser._get_page()
                return {
                    "status": "success",
                    "summary": final_text or "Completed the browser task.",
                    "current_url": page.url,
                    "steps_used": steps_used,
                }

            assistant_entry: Dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
            messages.append(assistant_entry)

            for tc in msg.tool_calls:
                raw_args = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}

                tool_output = await self._execute_tool(tc.function.name, parsed_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                })

        # Max steps reached: ask for a final summary without tools
        messages.append({
            "role": "user",
            "content": "You reached the step limit. Summarize what you accomplished and what is currently on the screen.",
        })
        final_resp = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        page = await self.browser._get_page()
        return {
            "status": "partial",
            "summary": (final_resp.choices[0].message.content or "").strip(),
            "current_url": page.url,
            "steps_used": steps_used,
        }


if __name__ == "__main__":
    async def cli_loop():
        agent = BrowserAgent(headless=False)
        print("\n" + "=" * 60)
        print("Playwright Browser Automation Agent (Interactive CLI)")
        print("Type any browser task (or 'quit' to exit).")
        print("=" * 60 + "\n")
        try:
            while True:
                task = (await asyncio.to_thread(input, "\nTask> ")).strip()
                if not task or task.lower() in {"quit", "exit", "q"}:
                    break
                result = await agent.run_task(task)
                print(f"\n[{result['status'].upper()} | {result['steps_used']} step(s) | {result['current_url']}]")
                print(result["summary"])
        finally:
            await agent.browser.close()

    asyncio.run(cli_loop())
