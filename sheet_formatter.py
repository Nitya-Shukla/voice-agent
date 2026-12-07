import os
import asyncio
import httpx
from collections import OrderedDict
from typing import List, Dict, Any
from loguru import logger
from dotenv import load_dotenv
import sheet_sync

load_dotenv()

WEBHOOK_URL = os.getenv("GOOGLE_SHEET_WEBHOOK_URL")


def build_formatted_table(raw_data: List[List[Any]]) -> List[List[Any]]:
    """
    Transforms spreadsheet rows into the user's desired clean layout:
    - Groups all employees under their parent company.
    - First row of a company: [Company Name, Company LinkedIn, Person 1, Role, ...]
    - All subsequent rows of that company: ["", "", Person 2, Role, ...]
    - Companies without people yet: [Company Name, Company LinkedIn, "", "", ...]
    - Preserves all 9 columns and eliminates duplicate people records.
    """
    if not raw_data or len(raw_data) < 2:
        return raw_data

    header = [str(x) if x is not None else "" for x in raw_data[0]]
    num_cols = len(header)

    companies = OrderedDict()
    current_comp = ""
    current_link = ""

    for r in raw_data[1:]:
        row = [str(x) if x is not None else "" for x in r]
        while len(row) < num_cols:
            row.append("")

        c_name = row[0].strip()
        c_link = row[1].strip()
        person = row[2].strip()

        if c_name:
            current_comp = c_name
            current_link = c_link
            if current_comp not in companies:
                companies[current_comp] = {"linkedin": current_link, "people": []}
            elif current_link and not companies[current_comp]["linkedin"]:
                companies[current_comp]["linkedin"] = current_link

        if person and person.lower() != "people":
            if not current_comp:
                continue
            existing_names = [p[0].lower() for p in companies[current_comp]["people"]]
            if person.lower() not in existing_names:
                companies[current_comp]["people"].append(row[2:])

    # Construct formatted table
    formatted_table = [header]
    for comp, data in companies.items():
        link = data["linkedin"]
        people = data["people"]

        if not people:
            formatted_table.append([comp, link] + [""] * (num_cols - 2))
        else:
            for idx, p in enumerate(people):
                if idx == 0:
                    formatted_table.append([comp, link] + p)
                else:
                    formatted_table.append(["", ""] + p)

    return formatted_table


async def format_google_sheet() -> Dict[str, Any]:
    """Fetches sheet data, formats it into clean grouped layout, and updates Google Sheets."""
    logger.info("Fetching raw sheet data for formatting...")
    raw_rows = await sheet_sync.get_sheet_rows()

    if not raw_rows or len(raw_rows) < 2:
        return {"status": "error", "message": "Sheet contains no data."}

    formatted_rows = build_formatted_table(raw_rows)
    logger.info(f"Reconstructed {len(raw_rows)} rows into {len(formatted_rows)} formatted rows.")

    payload = {
        "action": "replace_all_rows",
        "rows": formatted_rows,
    }

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
            resp = await client.post(WEBHOOK_URL, json=payload)
            resp.raise_for_status()
            res_data = resp.json()
            logger.info(f"Formatting response from Google Sheet: {res_data}")

            if res_data.get("status") == "success":
                return {
                    "status": "success",
                    "total_rows": len(formatted_rows) - 1,
                    "message": f"Successfully formatted your sheet into clean grouped company sections ({len(formatted_rows) - 1} rows).",
                }
            else:
                return {
                    "status": "error",
                    "message": f"Webhook returned: {res_data}",
                }
    except Exception as e:
        logger.error(f"Error formatting Google Sheet: {e}")
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    async def demo():
        res = await format_google_sheet()
        print(f"\nResult: {res}")

    asyncio.run(demo())
