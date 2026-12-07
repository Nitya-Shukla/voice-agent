import asyncio
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from playwright_tools import PlaywrightBrowserSession, format_page_state_for_llm
from browser_agent import BrowserAgent


HTML_INDEX = """<!doctype html>
<html>
<head><title>Automation Test Home</title></head>
<body style="height: 1800px; font-family: sans-serif;">
  <h1>Playwright Task Test</h1>
  <form id="task-form" onsubmit="event.preventDefault(); document.getElementById('status').innerText = 'Submitted: ' + document.getElementById('name-input').value + ' | ' + document.getElementById('role-select').value;">
    <label for="name-input">Full Name</label>
    <input id="name-input" type="text" placeholder="Enter your name" />
    <label for="role-select">Role</label>
    <select id="role-select">
      <option value="eng">Engineer</option>
      <option value="rec">Recruiter</option>
    </select>
    <button id="submit-btn" type="submit">Submit Form</button>
  </form>
  <p id="status">Waiting</p>
  <a id="next-link" href="/page2">Go to Page 2</a>
  <a id="new-tab-link" href="/page2" target="_blank">Open Page 2 in New Tab</a>
</body>
</html>
"""

HTML_PAGE2 = """<!doctype html>
<html>
<head><title>Page Two</title></head>
<body>
  <h1>Second Page Reached</h1>
  <p>Task navigation verified.</p>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = HTML_PAGE2 if self.path.startswith("/page2") else HTML_INDEX
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def log_message(self, format, *args):
        pass


async def run_tests():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    with tempfile.TemporaryDirectory() as tmpdir:
        session = PlaywrightBrowserSession(user_data_dir=tmpdir, headless=True)
        try:
            base_url = f"http://127.0.0.1:{port}"
            nav_res = await session.navigate(base_url)
            assert nav_res["status"] == "success", nav_res
            assert "Automation Test Home" in nav_res["title"], nav_res

            state = await session.get_page_state()
            formatted = format_page_state_for_llm(state)
            assert "Playwright Task Test" in formatted
            elements = {el.get("label", ""): el["id"] for el in state["elements"]}

            name_id = next(el["id"] for el in state["elements"] if el["tag"] == "input")
            select_id = next(el["id"] for el in state["elements"] if el["tag"] == "select")
            submit_id = next(el["id"] for el in state["elements"] if el["tag"] == "button")

            t_res = await session.type_text(name_id, "Ada Lovelace")
            assert t_res["status"] == "success", t_res

            s_res = await session.select_option(select_id, "Recruiter")
            assert s_res["status"] == "success", s_res

            c_res = await session.click(submit_id)
            assert c_res["status"] == "success", c_res

            after_submit = await session.get_page_state()
            assert "Submitted: Ada Lovelace | rec" in after_submit["page_text"], after_submit["page_text"]

            # Test scroll
            sc_res = await session.scroll("down", 400)
            assert sc_res["status"] == "success" and sc_res.get("scrollY", 0) > 0, sc_res

            # Test new tab click + tab management
            new_tab_id = next(
                el["id"] for el in after_submit["elements"] if "Open Page 2 in New Tab" in el.get("label", "")
            )
            tab_click_res = await session.click(new_tab_id)
            assert tab_click_res["status"] == "success", tab_click_res
            assert "/page2" in tab_click_res["url"], tab_click_res

            tabs_res = await session.manage_tabs("list")
            assert len(tabs_res["tabs"]) == 2, tabs_res

            close_res = await session.manage_tabs("close", tab_index=1)
            assert len(close_res["tabs"]) == 1, close_res

            # Test normal link navigation + back/forward
            state_back = await session.get_page_state()
            page2_id = next(
                el["id"] for el in state_back["elements"] if el.get("label") == "Go to Page 2"
            )
            nav2 = await session.click(page2_id)
            assert "/page2" in nav2["url"], nav2

            back_res = await session.go_back()
            assert back_res["status"] == "success" and not back_res["url"].endswith("/page2"), back_res

            fwd_res = await session.go_forward()
            assert fwd_res["status"] == "success" and fwd_res["url"].endswith("/page2"), fwd_res

            # Verify agent tool dispatcher on browser_get_page_state
            agent = BrowserAgent(browser=session, headless=True)
            agent_obs = await agent._execute_tool("browser_get_page_state", {})
            assert "Second Page Reached" in agent_obs

            # Verify full multi-step BrowserAgent.run_task loop with deterministic mock LLM responses
            class _FakeFunc:
                def __init__(self, name, arguments):
                    self.name = name
                    self.arguments = arguments

            class _FakeToolCall:
                def __init__(self, call_id, name, arguments):
                    self.id = call_id
                    self.function = _FakeFunc(name, arguments)

            class _FakeMsg:
                def __init__(self, content="", tool_calls=None):
                    self.content = content
                    self.tool_calls = tool_calls

            class _FakeChoice:
                def __init__(self, message):
                    self.message = message

            class _FakeResp:
                def __init__(self, message):
                    self.choices = [_FakeChoice(message)]

            class _FakeCompletions:
                def __init__(self, test_base_url, browser_session):
                    self.step = 0
                    self.base_url = test_base_url
                    self.browser = browser_session

                async def create(self, **kwargs):
                    self.step += 1
                    if self.step == 1:
                        return _FakeResp(_FakeMsg(tool_calls=[
                            _FakeToolCall("c1", "browser_navigate", json.dumps({"url": self.base_url}))
                        ]))
                    if self.step == 2:
                        st = await self.browser.get_page_state()
                        in_id = next(el["id"] for el in st["elements"] if el["tag"] == "input")
                        return _FakeResp(_FakeMsg(tool_calls=[
                            _FakeToolCall("c2", "browser_type", json.dumps({"element_id": in_id, "text": "Grace Hopper"}))
                        ]))
                    if self.step == 3:
                        st = await self.browser.get_page_state()
                        btn_id = next(el["id"] for el in st["elements"] if el["tag"] == "button")
                        return _FakeResp(_FakeMsg(tool_calls=[
                            _FakeToolCall("c3", "browser_click", json.dumps({"element_id": btn_id}))
                        ]))
                    last_tool_msg = kwargs["messages"][-1]["content"]
                    assert "Submitted: Grace Hopper | eng" in last_tool_msg, last_tool_msg
                    return _FakeResp(_FakeMsg(content="Filled and submitted the form for Grace Hopper."))

            agent.client = type("FakeClient", (), {
                "chat": type("FakeChat", (), {"completions": _FakeCompletions(base_url, session)})()
            })()
            loop_res = await agent.run_task("Go to home page, fill Grace Hopper, and submit")
            assert loop_res["status"] == "success", loop_res
            assert "Grace Hopper" in loop_res["summary"], loop_res
            assert loop_res["steps_used"] == 4, loop_res

            print("ALL PLAYWRIGHT AUTOMATION TESTS PASSED!")
        finally:
            await session.close()
            server.shutdown()


if __name__ == "__main__":
    asyncio.run(run_tests())
