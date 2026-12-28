import os
import asyncio
from dotenv import load_dotenv
from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall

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
    scorer = ContextRecall(llm=llm)

    # Evaluate context recall
    result = await scorer.ascore(
        user_input="What are the symptoms and causes of Type 2 diabetes?",

        retrieved_contexts=[
            "Type 2 diabetes symptoms include frequent urination and excessive thirst.",
            "People with Type 2 diabetes often experience fatigue and blurred vision."
        ],

        reference="Type 2 diabetes is caused by insulin resistance, often linked to obesity and a sedentary lifestyle. Its symptoms include frequent urination, excessive thirst, fatigue, blurred vision, and slow-healing sores."
    )

    print(f"Context Recall Score: {result.value}")


asyncio.run(main())