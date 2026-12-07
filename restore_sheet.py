import os
import asyncio
import httpx
from dotenv import load_dotenv

load_dotenv()

WEBHOOK_URL = os.getenv("GOOGLE_SHEET_WEBHOOK_URL")

# The exact original 44 rows preserved before the broken format ran:
ORIGINAL_ROWS = [
    ["Company Name", "Company LinkedIn URL", "People", "Role", "LinkedIn URL", "Email", "Phone Number", "Email sent", "Email reached"],
    ["Flexiple", "https://www.linkedin.com/company/flexipletech/about/", "Christina Benny", "HR Operations", "https://www.linkedin.com/in/christina-benny-517a5a224/", "christina.benny@flexiple.com", "Not Found", "yes", "delivered"],
    ["", "", "Taresh Kurup", "Operations Manager (L2)", "https://www.linkedin.com/in/tareshkurup/", "taresh.kurup@flexiple.com", "Not Found", "Yes", "mail policy"],
    ["", "", "Ashmita Chatterjee", "Operations Manager (L2)", "https://www.linkedin.com/in/ashmita-chatterjee-8044a8198/", "ashmita.chatterjee@flexiple.com", "Not Found", "yes", "delivered"],
    ["", "", "Shakshi Kumari", "Human Resources Executive", "https://www.linkedin.com/in/hrshakshikumari/", "shakshi.kumari@flexiple.com", "Not Found", "Yes", "mail policy"],
    ["", "", "Swapnil Wankhede", "Recruiter and Talent Partner", "https://www.linkedin.com/in/wankhede-swapnil/", "swapnil.wankhede@flexiple.com", "Not Found", "Yes", "mail policy"],
    ["", "", "Sarthak Pannu", "AI Product Intern", "https://www.linkedin.com/in/sarthak-pannu-2400072b0/", "sarthak.pannu@flexiple.com", "Not Found", "Yes", "mail policy"],
    ["DwellFi", "https://www.linkedin.com/company/dwellfi/", "Neeraj Singh", "Software Engineer", "https://www.linkedin.com/in/neeraj-singh0/", "neeraj.singh@dwell.fi", "", "yes", "delivered"],
    ["", "", "Vinay Melavanki", "Software Engineer", "https://www.linkedin.com/in/vinay-melavanki-634bb2168/", "vinay.melavanki@dwell.fi", "", "yes", "doesn't exist"],
    ["", "", "Anoop Madhavan", "GRC, Technology Operations", "https://www.linkedin.com/in/madhavananoop/", "anoop.madhavan@dwell.fi", "", "yes", "delivered"],
    ["", "", "Lalit Adhikari", "Software Engineer", "https://www.linkedin.com/in/lalit-adhikari-39349a24b/", "lalit.adhikari@dwell.fi", "", "yes", "delivered"],
    ["", "", "Pragadishwaran K", "AI Engineer", "https://www.linkedin.com/in/pragadishwaran-k-0a25b9220/", "pragadishwaran.k@dwell.fi", "", "yes", "doesn't exist"],
    ["Flexiple", "https://www.linkedin.com/company/flexipletech/about/", "Reshmabanu A Timmapur", "MBA (HR & Operations) | Ex-Automation Engineer | HR Professional | Talent Acquisition | Recruitment | Talent Partner | HR Operations | People Management", "https://www.linkedin.com/in/reshma-timmapur", "reshmabanu.timmapur@flexiple.com", "Not Found", "Yes", "mail policy"],
    ["Kantiv", "https://www.linkedin.com/company/kantiv/", "", "", "", "", "", "", ""],
    ["Joblet-AI", "https://www.linkedin.com/company/joblet-ai/", "", "", "", "", "", "", ""],
    ["Kantiv", "https://www.linkedin.com/company/kantiv/", "Aishwarya E D'Souza", "All things People | Kantiv", "https://www.linkedin.com/in/aishwarya-e-d-souza", "aishwarya.d'souza@kantiv.com", "Not Found", "", ""],
    ["Kantiv", "https://www.linkedin.com/company/kantiv/", "Danielle Mathis", "People and Talent Leader & Advisor | Architect of Teams & Leaders That Win | Leadership That Delivers", "https://www.linkedin.com/in/mathisdanielle", "danielle.mathis@kantiv.com", "Not Found", "", ""],
    ["Sora Wealth", "https://www.linkedin.com/company/sorawealth/", "", "", "", "", "", "", ""],
    ["Fuse Energy", "https://www.linkedin.com/company/fuseenergyhq/jobs/", "", "", "", "", "", "", ""],
    ["Smart Bricks", "https://www.linkedin.com/company/smart-bricks/", "", "", "", "", "", "", ""],
    ["Sora Wealth", "https://www.linkedin.com/company/sorawealth/", "David Harte", "Co-Founder & COO at Sora Wealth", "https://www.linkedin.com/in/davidharte01", "david.harte@sorawealth.com", "Not Found", "", ""],
    ["talabat", "https://www.linkedin.com/company/talabat-com/", "", "", "", "", "", "", ""],
    ["jobgether", "https://www.linkedin.com/company/jobgether/", "", "", "", "", "", "", ""],
    ["BlackStone eIT", "https://www.linkedin.com/company/blackstoneeit/", "", "", "", "", "", "", ""],
    ["DwellFi", "https://www.linkedin.com/company/dwellfi/", "Zaheer A.", "UI/UX Designer | AI-Assisted Design-to-Code: Figma AI · Google Stitch · Lovable · Claude | 11+ Yrs Building Web & Mobile Products | Design Systems | SaaS | ADA/WCAG 2.2 AA Expert. | Open to Full-Time Roles #OpenToWork", "https://www.linkedin.com/in/zaheer-ui-ux-designer", "zaheer.a@dwell.fi", "Not Found", "", ""],
    ["DwellFi", "https://www.linkedin.com/company/dwellfi/", "Akanksha Loria", "AI/ML Engineer | Agentic AI | Generative AI | NLP | Data Science | Machine Learning | Deep Learning | Computer Vision | Microsoft Power Platforms | SQL | Python | R Programming | Tableau | PowerBI", "https://www.linkedin.com/in/akanksha-loria-734335242", "akanksha.loria@dwell.fi", "Not Found", "", ""],
    ["Fuse Energy", "https://www.linkedin.com/company/fuseenergyhq/jobs/", "Megan Wood", "Senior Technical Recruiter - Talent at Fuse Energy", "https://www.linkedin.com/in/megan1wood", "megan.wood@fuseenergy.com", "Not Found", "", ""],
    ["Smart Bricks", "https://www.linkedin.com/company/smart-bricks/", "Sarthak Gill", "AI/ML & Data Analysts | GenAI, Python, Ruby on Rails | NLP, LLM", "https://www.linkedin.com/in/sarthak-gill-35b39522a", "Not Found", "Not Found", "", ""],
    ["Smart Bricks", "https://www.linkedin.com/company/smart-bricks/", "Ahmed Ghazy", "Product Engineer | Full-Stack & AI Developer | I take over web apps that are stuck and ship the next release | MVPs and AI features", "https://www.linkedin.com/in/ahmedhg94", "Not Found", "Not Found", "", ""],
    ["talabat", "https://www.linkedin.com/company/talabat-com/", "Lavina M.", "Talent Acquisition & HR Operations | Strategic Hiring | Stakeholder Management | Recruitment Excellence & AI-Driven Sourcing", "https://www.linkedin.com/in/lavina-m-801548198", "interns@jackmorton.com", "Not Found", "", ""],
    ["talabat", "https://www.linkedin.com/company/talabat-com/", "Ahmed Al Lamki", "| Emirati Talent Acquisition | Mentorship & Development | Employee Experience & Retention", "https://www.linkedin.com/in/ahmed-al-lamki-b5984b1b1", "ahmed.lamki@talabat.com", "Not Found", "", ""],
    ["Uplers", "https://www.linkedin.com/company/weareuplers/", "", "", "", "", "", "", ""],
    ["Onehouse", "https://www.linkedin.com/company/onehousehq/", "", "", "", "", "", "", ""],
    ["Manifest Global", "https://www.linkedin.com/company/manifestglobal/", "", "", "", "", "", "", ""],
    ["Manifest Global", "https://www.linkedin.com/company/manifestglobal/", "Prashant Pradhan", "HR Business Partnering I People & Culture I Change Management", "https://www.linkedin.com/in/prashant-pradhan-hr", "prashant.pradhan@manifest.inc", "Not Found", "", ""],
    ["Manifest Global", "https://www.linkedin.com/company/manifestglobal/", "Anurag Dubey", "GCC & AI Talent Management Expert || 0-1 -300 for 4 startups || Scaled 1B$+ in valuation || Ex EY+Pratilipi +Pinelabs + Eloelo+Quiet Platforms || Helped 7 startups to grow from scratch || Metaview ||", "https://www.linkedin.com/in/anurag-dubey-008020a9", "anurag.dubey@manifest.inc", 7311159999, "yes", "delivered"],
    ["Manifest Global", "https://www.linkedin.com/company/manifestglobal/", "Shreya Agrawal", "HR By Work, Reader By Heart || HR Executive at EduGo Abroad || Recruitment | Payroll Management | Employee Relations | Performance Management | HR Documentation", "https://www.linkedin.com/in/shreya-agrawal-0aa644237", "hr@edugoabroad.com", 7600828322, "yes", "delivered"],
    ["Flexiple", "https://www.linkedin.com/company/flexipletech/about/", "Aachal Shah", "Senior Human Resources Associate", "https://www.linkedin.com/in/contactaachal", "meghna.motwani@flexiple.com", "Not Found", "", ""],
    ["Flexiple", "https://www.linkedin.com/company/flexipletech/about/", "Muskan Priya", "People and Culture | HR Operations | Employee lifecycle | HRMS | Ex - Onboarding Executive | Ex- HR Analyst | HR shared services | MBA HR", "https://www.linkedin.com/in/muskan-priya-772378207", "Priya.muskan2017@gmail.com", "Not Found", "", ""],
    ["DwellFi", "https://www.linkedin.com/company/dwellfi/", "Aniket Patil", "Backend Engineer | Node.js • TypeScript • AWS | Building AI-Powered Products", "https://www.linkedin.com/in/aniketpadmakar", "aniket.patil@dwell.fi", "Not Found", "", ""],
    ["DwellFi", "https://www.linkedin.com/company/dwellfi/", "Zuber Riyazahmed", "Software Engineer | AI Engineer | Building Agentic OS for Private Markets", "https://www.linkedin.com/in/zuber-riyazahmed", "zuber.riyazahmed@dwell.fi", "Not Found", "", ""],
    ["Pragmatikee", "https://www.linkedin.com/company/pragmatikee/", "", "", "", "", "", "", ""],
    ["Grey Chain AI", "https://www.linkedin.com/company/grey-chain/", "", "", "", "", "", "", ""],
    ["Portcast", "https://www.linkedin.com/company/portcast/", "", "", "", "", "", "", ""]
]


async def restore():
    print(f"Restoring sheet to exact original structure with {len(ORIGINAL_ROWS)} rows...")
    async with httpx.AsyncClient(follow_redirects=True, timeout=20.0) as client:
        resp = await client.post(WEBHOOK_URL, json={
            "action": "replace_all_rows",
            "rows": ORIGINAL_ROWS,
        })
        print("Response:", resp.json())

if __name__ == "__main__":
    asyncio.run(restore())
