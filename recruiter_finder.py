import os
import re
import asyncio
from typing import List, Dict, Any, Optional
from playwright.async_api import async_playwright, BrowserContext, Page
from loguru import logger
import sheet_sync

USER_DATA_DIR = os.path.abspath("./linkedin_profile")

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_REGEX = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")

RECRUITER_PATTERN = re.compile(
    r"\b(recruiter|talent|hr\b|acquisition|human resources|people ops|talent partner|staffing)\b",
    re.IGNORECASE,
)
ENGINEER_PATTERN = re.compile(
    r"\b(ai|artificial intelligence|machine learning|ml|full.?stack|backend|frontend|software engineer|developer|engineer|tech lead)\b",
    re.IGNORECASE,
)


def clean_company_url(raw_url: str) -> str:
    """Extracts root company URL: https://www.linkedin.com/company/<slug>"""
    m = re.match(r"(https?://(?:www\.)?linkedin\.com/company/[^/?#]+)", raw_url.strip())
    if m:
        return m.group(1)
    return raw_url.rstrip("/")


class RecruiterFinder:
    def __init__(self, user_data_dir: str = USER_DATA_DIR, headless: bool = False):
        self.user_data_dir = user_data_dir
        self.headless = headless
        self._playwright = None
        self._context: BrowserContext = None

    def _cleanup_stale_locks(self):
        """Removes stale Chromium lock files if previous process crashed or closed abruptly."""
        for lock_name in ["SingletonLock", "SingletonCookie", "SingletonSocket"]:
            lock_path = os.path.join(self.user_data_dir, lock_name)
            if os.path.exists(lock_path) or os.path.islink(lock_path):
                try:
                    os.remove(lock_path)
                    logger.debug(f"Removed stale Chromium lock: {lock_name}")
                except Exception as e:
                    logger.warning(f"Could not remove lock {lock_name}: {e}")

    async def start(self):
        """Starts the persistent browser context."""
        if self._context:
            return

        self._cleanup_stale_locks()
        logger.info(f"Launching persistent browser (headless={self.headless})...")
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

    async def close(self):
        """Closes the browser context."""
        if self._context:
            try:
                await self._context.close()
            except Exception:
                pass
            self._context = None
        if self._playwright:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None

    async def extract_contact_info_from_profile(self, page: Page, profile_url: str) -> Dict[str, str]:
        """Visits profile, checks for email and phone in Contact Info modal or About section."""
        email = "Not Found"
        phone = "Not Found"

        try:
            await page.goto(profile_url, wait_until="domcontentloaded", timeout=15000)
            await page.wait_for_timeout(2000)

            # Try to open the Contact info modal
            contact_btn = page.locator('#top-card-text-details-contact-info, a:has-text("Contact info")').first
            if await contact_btn.count() > 0:
                await contact_btn.click()
                await page.wait_for_timeout(1200)

                # Check modal content
                modal = page.locator('div[role="dialog"], .artdeco-modal').first
                if await modal.count() > 0:
                    modal_text = await modal.inner_text()
                    emails_in_modal = EMAIL_REGEX.findall(modal_text)
                    if emails_in_modal:
                        email = emails_in_modal[0]

                    phones_in_modal = PHONE_REGEX.findall(modal_text)
                    if phones_in_modal:
                        phone = phones_in_modal[0]

                    # Close modal
                    close_btn = modal.locator('button[aria-label="Dismiss"], button[aria-label="Close"]').first
                    if await close_btn.count() > 0:
                        await close_btn.click()

            # If still not found, check the page body (bio / about)
            if email == "Not Found" or phone == "Not Found":
                body_text = await page.locator("main").inner_text()
                if email == "Not Found":
                    emails = EMAIL_REGEX.findall(body_text)
                    if emails:
                        filtered = [
                            e for e in emails
                            if not any(x in e.lower() for x in ["linkedin.com", "example.com", "sentry.io"])
                        ]
                        if filtered:
                            email = filtered[0]

                if phone == "Not Found":
                    phones = PHONE_REGEX.findall(body_text)
                    if phones:
                        phone = phones[0]

        except Exception as e:
            logger.warning(f"Could not extract contact info for {profile_url}: {e}")

        return {"email": email, "phone": phone}

    async def _scrape_cards_for_url(
        self,
        page: Page,
        url: str,
        existing_names: List[str],
        seen_urls: set,
        role_filter_pattern: Optional[re.Pattern] = None,
    ) -> List[Dict[str, str]]:
        """Navigates to a LinkedIn people URL and extracts candidate profile cards."""
        logger.info(f"Navigating to: {url}")
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=20000)
            await page.wait_for_timeout(2500)

            # Scroll once to trigger lazy-load of profile cards
            await page.evaluate("window.scrollBy(0, 600)")
            await page.wait_for_timeout(1000)

            cards = await page.locator("li.org-people-profile-card__profile-card-spacing").all()
            logger.info(f"Found {len(cards)} employee cards on page")

            candidates = []
            for card in cards:
                link_elem = card.locator('a[href*="/in/"]').first
                if await link_elem.count() == 0:
                    continue
                raw_href = await link_elem.get_attribute("href")
                if not raw_href:
                    continue
                profile_url = raw_href.split("?")[0]

                if profile_url in seen_urls:
                    continue

                title_elem = card.locator(
                    ".artdeco-entity-lockup__title, .org-people-profile-card__profile-title"
                ).first
                name = (await title_elem.inner_text()).strip() if await title_elem.count() > 0 else ""

                subtitle_elem = card.locator(".artdeco-entity-lockup__subtitle").first
                role = (await subtitle_elem.inner_text()).strip() if await subtitle_elem.count() > 0 else ""

                if not name or "LinkedIn Member" in name:
                    continue

                if name.lower() in existing_names:
                    logger.debug(f"Skipping already recorded person: {name}")
                    continue

                # Filter by role pattern if specified
                if role_filter_pattern and not role_filter_pattern.search(role):
                    logger.debug(f"Skipping {name} - role '{role}' does not match target pattern")
                    continue

                seen_urls.add(profile_url)
                candidates.append({
                    "name": name,
                    "role": role,
                    "profile_url": profile_url,
                })

            return candidates

        except Exception as e:
            logger.warning(f"Error scraping {url}: {e}")
            return []

    async def find_recruiters(
        self,
        company_name: str,
        company_linkedin: str,
        max_to_add: int = 2,
        auto_sync_sheet: bool = True,
    ) -> List[Dict[str, str]]:
        """
        Fast 2-tier search on LinkedIn:
        Tier 1: Combines recruiter OR talent OR HR in one search query.
        Tier 2 (Fallback): Combines AI OR engineer OR developer if recruiters are unavailable.
        Syncs newly found candidates to Google Sheet.
        """
        await self.start()
        page = self._context.pages[0] if self._context.pages else await self._context.new_page()

        clean_url = clean_company_url(company_linkedin)
        existing_people = await sheet_sync.get_existing_people_for_company(company_name)
        logger.info(f"Existing people already in sheet for {company_name}: {existing_people}")

        seen_urls = set()
        candidates: List[Dict[str, str]] = []
        found_category = "Recruiter"

        # --- Phase 1: Combined Recruiter & Talent Search (Single Fast Navigation) ---
        search_url = f"{clean_url}/people/?keywords=recruiter%20OR%20talent%20OR%20HR"
        candidates = await self._scrape_cards_for_url(
            page, search_url, existing_people, seen_urls, role_filter_pattern=RECRUITER_PATTERN
        )
        for c in candidates:
            c["category"] = "Recruiter"

        # --- Phase 2: Fallback to AI Engineers & Software Engineers (Single Fast Navigation) ---
        if not candidates:
            logger.info(f"No recruiters found for {company_name}. Falling back to AI, Full Stack & Backend Engineers...")
            found_category = "Engineer"
            search_url = f"{clean_url}/people/?keywords=AI%20OR%20engineer%20OR%20developer"
            candidates = await self._scrape_cards_for_url(
                page, search_url, existing_people, seen_urls, role_filter_pattern=ENGINEER_PATTERN
            )
            for c in candidates:
                c["category"] = "Engineer"

        # --- Phase 3: General Directory Fallback ---
        if not candidates:
            logger.info(f"Checking general directory: {clean_url}/people/")
            found_category = "Team Member"
            candidates = await self._scrape_cards_for_url(
                page, f"{clean_url}/people/", existing_people, seen_urls
            )
            for c in candidates:
                c["category"] = "Team Member"

        logger.info(f"Total candidates selected for {company_name} ({found_category}): {len(candidates)}")

        newly_added = []
        for cand in candidates[:max_to_add]:
            name = cand["name"]
            role = cand["role"]
            url = cand["profile_url"]
            category = cand.get("category", "Contact")

            logger.info(f"Checking contact info for: {name} ({role}) [{category}]")
            contact = await self.extract_contact_info_from_profile(page, url)

            recruiter_data = {
                "company_name": company_name,
                "company_linkedin": company_linkedin,
                "people": name,
                "role": role,
                "category": category,
                "linkedin_url": url,
                "email": contact["email"],
                "phone": contact["phone"],
            }

            if auto_sync_sheet:
                logger.info(f"Syncing {name} to Google Sheet...")
                success = await sheet_sync.append_recruiter(
                    company_name=company_name,
                    company_linkedin=company_linkedin,
                    people=name,
                    role=role,
                    linkedin_url=url,
                    email=contact["email"],
                    phone=contact["phone"],
                )
                recruiter_data["synced"] = success

            newly_added.append(recruiter_data)
            await asyncio.sleep(1.0)

        return newly_added


if __name__ == "__main__":
    async def demo():
        finder = RecruiterFinder(headless=False)
        try:
            # Test with Fuse Energy to verify clean URL handling
            results = await finder.find_recruiters(
                company_name="Fuse Energy",
                company_linkedin="https://www.linkedin.com/company/fuseenergyhq/jobs/",
                max_to_add=1,
            )
            print("\nDemo Results:")
            for r in results:
                print(r)
        finally:
            await finder.close()

    asyncio.run(demo())
