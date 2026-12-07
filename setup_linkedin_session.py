import asyncio
import os
from playwright.async_api import async_playwright

USER_DATA_DIR = os.path.abspath("./linkedin_profile")


async def setup_session():
    print("=" * 60)
    print(">>> LINKEDIN PERSISTENT SESSION SETUP <<<")
    print(f"Profile directory: {USER_DATA_DIR}")
    print("=" * 60)
    print("\n1. A visible browser window is opening...")
    print("2. In the browser, log into your LinkedIn account.")
    print("3. Once you see your LinkedIn feed / home page, return here and press ENTER.\n")

    async with async_playwright() as p:
        context = await p.chromium.launch_persistent_context(
            user_data_dir=USER_DATA_DIR,
            headless=False,
            viewport={"width": 1280, "height": 800},
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
            ],
        )

        page = context.pages[0] if context.pages else await context.new_page()
        await page.goto("https://www.linkedin.com/login")

        # Wait for user confirmation in terminal
        await asyncio.to_thread(
            input,
            ">>> Log in now in the browser. When done, press [ENTER] here to save session: "
        )

        # Check if login succeeded
        title = await page.title()
        url = page.url
        print(f"\nFinal URL: {url}")
        print(f"Page Title: {title}")

        if "feed" in url or "linkedin.com/in" in url or "mynetwork" in url or "check" in url:
            print("\n[SUCCESS] Your LinkedIn session is saved!")
            print(f"Future runs will automatically use cookies from: {USER_DATA_DIR}")
        else:
            print("\n[NOTE] Browser closed. Session state has been written to disk.")

        await context.close()


if __name__ == "__main__":
    asyncio.run(setup_session())
