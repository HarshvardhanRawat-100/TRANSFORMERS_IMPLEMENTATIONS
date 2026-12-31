import os
import asyncio
from dotenv import load_dotenv
from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

load_dotenv()


load_dotenv()

async def main():
    client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY_4")
    )

    llm = llm_factory(
    "gemini-3.5-flash",
    provider="google",
    client=client
    )

    # Initialize Context Recall scorer
    scorer = Faithfulness(llm=llm)

    
