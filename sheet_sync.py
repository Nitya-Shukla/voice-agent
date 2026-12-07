import os
import httpx
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

WEBHOOK_URL = os.getenv("GOOGLE_SHEET_WEBHOOK_URL")


async def get_sheet_rows() -> List[List[str]]:
    """Fetches all rows from the Google Sheet via Apps Script."""
    if not WEBHOOK_URL:
        raise ValueError("GOOGLE_SHEET_WEBHOOK_URL is not set in .env")

    async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as client:
        resp = await client.get(WEBHOOK_URL)
        resp.raise_for_status()
        data = resp.json()
        return data.get("data", [])


async def get_companies() -> List[Dict[str, str]]:
    """Extracts unique companies from the sheet that have LinkedIn URLs."""
    rows = await get_sheet_rows()
    if not rows or len(rows) < 2:
        return []

    # Header is rows[0]:
    # ['Company Name', 'Company LinkedIn URL', 'People', 'Role', 'LinkedIn URL', 'Email', 'Phone Number']
    companies = []
    seen = set()

    for r in rows[1:]:
        if not r:
            continue
        company_name = r[0].strip() if len(r) > 0 and r[0] else ""
        company_linkedin = r[1].strip() if len(r) > 1 and r[1] else ""

        if company_name and company_linkedin and company_name not in seen:
            seen.add(company_name)
            companies.append({
                "name": company_name,
                "linkedin": company_linkedin,
            })

    return companies


async def get_existing_people_for_company(company_name: str) -> List[str]:
    """Returns list of already recorded people names for a company to prevent duplicates."""
    rows = await get_sheet_rows()
    if not rows or len(rows) < 2:
        return []

    people = []
    current_company = ""

    for r in rows[1:]:
        if not r:
            continue
        c_name = r[0].strip() if len(r) > 0 and r[0] else ""
        if c_name:
            current_company = c_name

        if current_company.lower() == company_name.lower():
            person_name = r[2].strip() if len(r) > 2 and r[2] else ""
            if person_name:
                people.append(person_name.lower())

    return people


async def get_contacts_missing_emails() -> List[Dict[str, Any]]:
    """Returns contacts from the Google Sheet whose Email is empty or 'Not Found'."""
    rows = await get_sheet_rows()
    if not rows or len(rows) < 2:
        return []

    missing = []
    current_company = ""
    current_linkedin = ""

    for idx, r in enumerate(rows[1:], start=2):
        if not r:
            continue
        c_name = str(r[0]).strip() if len(r) > 0 and r[0] else ""
        c_link = str(r[1]).strip() if len(r) > 1 and r[1] else ""
        if c_name:
            current_company = c_name
        if c_link:
            current_linkedin = c_link

        person_name = str(r[2]).strip() if len(r) > 2 and r[2] else ""
        role = str(r[3]).strip() if len(r) > 3 and r[3] else ""
        linkedin_url = str(r[4]).strip() if len(r) > 4 and r[4] else ""
        email = str(r[5]).strip() if len(r) > 5 and r[5] else ""
        phone = str(r[6]).strip() if len(r) > 6 and r[6] else ""

        if person_name and person_name.lower() != "people" and (not email or email.lower() == "not found"):
            missing.append({
                "row_number": idx,
                "company_name": current_company,
                "company_linkedin": current_linkedin,
                "people": person_name,
                "role": role,
                "linkedin_url": linkedin_url,
                "email": email,
                "phone": phone,
            })

    return missing


async def update_email(people: str, email: str, phone: Optional[str] = None) -> bool:
    """Updates the Email and optional Phone for an existing person in the Google Sheet."""
    if not WEBHOOK_URL:
        raise ValueError("GOOGLE_SHEET_WEBHOOK_URL is not set in .env")

    payload = {
        "action": "update_email",
        "people": people,
        "email": email,
        "phone": phone or "Not Found",
    }

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as client:
            resp = await client.post(WEBHOOK_URL, json=payload)
            resp.raise_for_status()
            res_data = resp.json()
            logger.info(f"Updated {people} email -> {email}: {res_data}")
            return res_data.get("status") == "success"
    except Exception as e:
        logger.error(f"Failed to update email in Google Sheet: {e}")
        return False


async def append_recruiter(
    company_name: str,
    company_linkedin: str,
    people: str,
    role: str,
    linkedin_url: str,
    email: str = "Not Found",
    phone: str = "Not Found",
) -> bool:
    """Appends a newly found recruiter to the live Google Sheet."""
    if not WEBHOOK_URL:
        raise ValueError("GOOGLE_SHEET_WEBHOOK_URL is not set in .env")

    payload = {
        "action": "append_recruiter",
        "company_name": company_name,
        "company_linkedin": company_linkedin,
        "people": people,
        "role": role,
        "linkedin_url": linkedin_url,
        "email": email or "Not Found",
        "phone": phone or "Not Found",
    }

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as client:
            resp = await client.post(WEBHOOK_URL, json=payload)
            resp.raise_for_status()
            res_data = resp.json()
            logger.info(f"Appended {people} ({role}) to Google Sheet: {res_data}")
            return res_data.get("status") == "success"
    except Exception as e:
        logger.error(f"Failed to append row to Google Sheet: {e}")
        return False


if __name__ == "__main__":
    import asyncio

    async def test():
        print("Testing Google Sheet Sync...")
        comps = await get_companies()
        print(f"Found {len(comps)} companies with LinkedIn URLs:")
        for c in comps:
            print(f" - {c['name']}: {c['linkedin']}")

    asyncio.run(test())
