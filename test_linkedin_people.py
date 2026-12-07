import asyncio
import os
from playwright.async_api import async_playwright

USER_DATA_DIR = os.path.abspath("./linkedin_profile")


async def main():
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

        # Let's test with DwellFi or Flexiple
        test_url = "https://www.linkedin.com/company/dwellfi/people/?keywords=recruiter"
        print(f"Navigating to {test_url}...")
        await page.goto(test_url, wait_until="domcontentloaded")

        # Give it a few seconds to settle
        await page.wait_for_timeout(4000)

        current_url = page.url
        title = await page.title()
        print(f"Loaded URL: {current_url}")
        print(f"Page Title: {title}")

        # Check if we were redirected to login
        if "login" in current_url or "checkpoint" in current_url:
            print("[WARNING] Redirected to login! Cookies may need to be refreshed.")
        else:
            print("[SUCCESS] Successfully loaded in authenticated state!")

            # Look for profile links on the page
            profile_links = await page.locator('a[href*="/in/"]').all()
            print(f"Found {len(profile_links)} profile links on page.")

            seen = set()
            for link in profile_links:
                href = await link.get_attribute("href")
                if not href:
                    continue
                clean_href = href.split("?")[0]
                text = (await link.inner_text()).strip()
                if clean_href not in seen and text and len(text.splitlines()) > 0:
                    seen.add(clean_href)
                    first_line = text.splitlines()[0].strip()
                    print(f" - Found: {first_line} -> {clean_href}")

        await page.wait_for_timeout(3000)
        await context.close()


if __name__ == "__main__":
    asyncio.run(main())
