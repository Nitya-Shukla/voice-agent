import os
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

tools = [
    {
        "type": "function",
        "function": {
            "name": "list_companies",
            "description": "Returns the names of all companies tracked in the user's Google Sheet.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_recruiters",
            "description": "Searches LinkedIn for recruiters at a specific company and adds them to the Google Sheet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "company_name": {
                        "type": "string",
                        "description": "Name of the company, e.g. Flexiple, DwellFi",
                    }
                },
                "required": ["company_name"],
            },
        },
    },
]


async def test_llm_tools():
    print("Testing OmniRoute tool-calling capability...")
    response = await client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "combo/smart-fallback"),
        messages=[
            {"role": "system", "content": "You are a voice bot that controls tools."},
            {"role": "user", "content": "Can you check what companies are in my sheet?"},
        ],
        tools=tools,
        tool_choice="auto",
    )

    msg = response.choices[0].message
    print(f"LLM Response Role: {msg.role}")
    print(f"Content: {msg.content}")
    print(f"Tool Calls: {msg.tool_calls}")


if __name__ == "__main__":
    asyncio.run(test_llm_tools())
