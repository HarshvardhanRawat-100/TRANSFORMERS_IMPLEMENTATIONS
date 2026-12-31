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
    

    # Example 1: Response is mostly grounded but adds one unsupported claim
# 'has been proven to prevent all forms of cancer' is not in the context
    result = await scorer.ascore(
    user_input="What are the health benefits of green tea?",
    response="Green tea contains antioxidants that help reduce inflammation. It also boosts metabolism and has been proven to prevent all forms of cancer.",
    retrieved_contexts=[
        "Green tea is rich in antioxidants, particularly catechins, which help reduce inflammation and oxidative stress.",
        "Studies suggest green tea may modestly boost metabolic rate."
    ]
    )
    print(f"Faithfulness Score: {result.value}")
asyncio.run(main())
