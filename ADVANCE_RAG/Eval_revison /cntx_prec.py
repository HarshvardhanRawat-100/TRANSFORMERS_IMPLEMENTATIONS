import os
import asyncio
from dotenv import load_dotenv
from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision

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
    scorer = ContextPrecision(llm=llm)

    # Example 1 : Relevant context is first but two irrelevant chunks follow
    result = await scorer.ascore(
    user_input="What is photosynthesis?",
    reference="Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce glucose and oxygen.",
    retrieved_contexts=[
        "Photosynthesis is the biological process through which plants convert sunlight and carbon dioxide into glucose and oxygen.",
        "Plants require water and minerals from the soil for growth.",
        "The Amazon rainforest is home to thousands of plant species."
    ]
    )
    print(f"Context Precision Score: {result.value}")


asyncio.run(main())
