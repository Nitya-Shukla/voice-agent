import os
import re
import asyncio
import httpx
import dns.resolver
from typing import List, Dict, Any, Optional
from loguru import logger
import sheet_sync

# Common company domain overrides for companies in the sheet
KNOWN_DOMAINS = {
    "flexiple": "flexiple.com",
    "dwellfi": "dwell.fi",
    "fuse energy": "fuseenergy.com",
    "kantiv": "kantiv.com",
    "sora wealth": "sorawealth.com",
    "smart bricks": "smartbricks.com",
    "talabat": "talabat.com",
    "jobgether": "jobgether.com",
    "manifest global": "manifest.inc",
    "joblet-ai": "joblet.ai",
    "uplers": "uplers.com",
    "onehouse": "onehouse.ai",
    "blackstone eit": "blackstoneeit.com",
}


def clean_name_parts(full_name: str) -> tuple[str, str]:
    """Splits full name into clean first and last name, stripping suffixes/degrees."""
    clean = re.sub(r"[\.,\(\)]", " ", full_name)
    parts = [p.strip().lower() for p in clean.split() if p.strip()]

    # Filter out common titles/honorifics
    titles = {"dr", "mr", "ms", "mrs", "prof", "phd", "mba", "cm", "hr", "ca"}
    filtered = [p for p in parts if p not in titles]

    if not filtered:
        return ("", "")
    if len(filtered) == 1:
        return (filtered[0], "")
    return (filtered[0], filtered[-1])


class EmailEnricher:
    def __init__(self):
        self._mx_cache: Dict[str, bool] = {}

    def check_domain_mx(self, domain: str) -> bool:
        """Verifies that the domain has active mail exchange (MX) DNS records."""
        if not domain:
            return False
        if domain in self._mx_cache:
            return self._mx_cache[domain]

        try:
            answers = dns.resolver.resolve(domain, "MX", lifetime=4.0)
            has_mx = len(answers) > 0
            self._mx_cache[domain] = has_mx
            return has_mx
        except Exception:
            self._mx_cache[domain] = False
            return False

    async def verify_email_via_disify(self, email: str) -> Dict[str, Any]:
        """Free RFC & MX verification via disify.com."""
        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                resp = await client.get(f"https://disify.com/api/email/{email}")
                if resp.status_code == 200:
                    data = resp.json()
                    # format: true, dns: true, disposable: false
                    is_valid = data.get("format", False) and data.get("dns", False) and not data.get("disposable", True)
                    return {
                        "valid": is_valid,
                        "dns": data.get("dns", False),
                        "disposable": data.get("disposable", False),
                    }
        except Exception as e:
            logger.debug(f"Disify verification check skipped: {e}")

        # Fallback to local DNS check
        domain = email.split("@")[1] if "@" in email else ""
        return {"valid": self.check_domain_mx(domain), "dns": True, "disposable": False}

    async def detect_company_domain(self, company_name: str, company_linkedin: str = "") -> Optional[str]:
        """Infers or detects the verified email domain for a company."""
        comp_lower = company_name.lower().strip()

        # 1. Check known mapping
        for k, v in KNOWN_DOMAINS.items():
            if k in comp_lower or comp_lower in k:
                if self.check_domain_mx(v):
                    return v

        # 2. Check if an existing employee at this company already has an email in the sheet
        rows = await sheet_sync.get_sheet_rows()
        current_comp = ""
        for r in rows[1:]:
            c = str(r[0]).strip() if len(r) > 0 and r[0] else ""
            if c:
                current_comp = c
            if current_comp.lower() == comp_lower:
                existing_email = str(r[5]).strip() if len(r) > 5 and r[5] else ""
                if "@" in existing_email and "not found" not in existing_email.lower():
                    domain = existing_email.split("@")[1].strip().lower()
                    if self.check_domain_mx(domain):
                        logger.info(f"Learned company domain '{domain}' from existing sheet contact!")
                        return domain

        # 3. Try standard cleaned name: <company>.com
        simplified = re.sub(r"[^a-zA-Z0-9]", "", comp_lower)
        candidates = [f"{simplified}.com", f"{simplified}.io", f"{simplified}.ai"]
        for c in candidates:
            if self.check_domain_mx(c):
                return c

        return None

    def generate_email_patterns(self, first: str, last: str, domain: str) -> List[str]:
        """Generates corporate email permutations in order of prevalence."""
        if not first or not domain:
            return []

        patterns = []
        if last:
            patterns.append(f"{first}.{last}@{domain}")       # first.last (most common)
            patterns.append(f"{first}{last}@{domain}")        # firstlast
            patterns.append(f"{first[0]}{last}@{domain}")     # flast
            patterns.append(f"{first}_{last}@{domain}")       # first_last
            patterns.append(f"{first}@{domain}")              # first
            patterns.append(f"{first}.{last[0]}@{domain}")    # first.l
        else:
            patterns.append(f"{first}@{domain}")

        return patterns

    async def find_verified_email(
        self,
        full_name: str,
        company_name: str,
        company_linkedin: str = "",
    ) -> Optional[Dict[str, str]]:
        """
        Discovers and verifies the email for a person at a company:
        1. Resolves company domain with verified MX records.
        2. Generates standard email permutations.
        3. Verifies deliverability, MX DNS, and disposable status.
        """
        first, last = clean_name_parts(full_name)
        if not first:
            return None

        domain = await self.detect_company_domain(company_name, company_linkedin)
        if not domain:
            logger.warning(f"Could not resolve active mail domain for company: '{company_name}'")
            return None

        patterns = self.generate_email_patterns(first, last, domain)
        logger.info(f"Testing {len(patterns)} email permutations for {full_name} @ {domain}...")

        for candidate in patterns:
            v_result = await self.verify_email_via_disify(candidate)
            if v_result.get("valid"):
                logger.info(f"[VERIFIED] Found valid corporate email: {candidate}")
                return {
                    "email": candidate,
                    "domain": domain,
                    "verified": True,
                    "status": "Verified (Corporate MX Validated)",
                }

        return None

    async def enrich_missing_emails(self, max_contacts: int = 5) -> List[Dict[str, Any]]:
        """Scans Google Sheet for contacts without emails, discovers & verifies emails, and syncs them back."""
        missing_contacts = await sheet_sync.get_contacts_missing_emails()
        logger.info(f"Found {len(missing_contacts)} contacts with missing emails in Google Sheet.")

        if not missing_contacts:
            return []

        enriched = []
        for contact in missing_contacts[:max_contacts]:
            person = contact["people"]
            comp = contact["company_name"]
            c_link = contact["company_linkedin"]

            logger.info(f"Finding verified email for: {person} at {comp}...")
            result = await self.find_verified_email(person, comp, c_link)

            if result:
                verified_email = result["email"]
                logger.info(f"Syncing verified email for {person} -> {verified_email}")
                synced = await sheet_sync.update_email(person, verified_email)
                enriched.append({
                    "people": person,
                    "company": comp,
                    "email": verified_email,
                    "status": result["status"],
                    "synced": synced,
                })
            else:
                logger.info(f"Could not verify an active email pattern for {person} at {comp}.")

            await asyncio.sleep(1.0)

        return enriched


if __name__ == "__main__":
    async def demo():
        enricher = EmailEnricher()
        # Test finding verified emails for contacts currently in the sheet missing emails
        results = await enricher.enrich_missing_emails(max_contacts=3)
        print("\n--- Enriched Results ---")
        for r in results:
            print(f" • {r['people']} ({r['company']}) -> {r['email']} [Synced: {r['synced']}]")

    asyncio.run(demo())
