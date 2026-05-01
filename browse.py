from langchain.tools import tool
from playwright.async_api import async_playwright
from langchain.agents import create_agent

import asyncio
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://100.101.102.103:11434")

llm = ChatOllama(
    model="gpt-oss:20b",
    base_url=OLLAMA_HOST,
)

@tool
async def fetch_page_text(url: str) -> str:
    """Fetch visible text from a public webpage URL. Do not use for logged-in or sensitive pages."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.goto(url, wait_until="domcontentloaded")
        text = await page.locator("body").inner_text()
        await browser.close()
        return text[:8000]
    

agent = create_agent(
    model=llm,
    tools=[fetch_page_text],
    system_prompt="Use tools only for public web pages. Summarize clearly."
)


async def main() -> None:
    result = await agent.ainvoke({
        "messages": [
            {
                "role": "user",
                "content": "Read https://github.com/nat-leo and list nat-leo's best projects!"
            }
        ]
    })
    print(result["messages"][-1].content)



if __name__ == "__main__":
    asyncio.run(main())
