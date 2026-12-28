import os
import asyncio

from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall


async def main():

    # Gemini API key
    client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY_4")
    )

    # Initialize Gemini LLM
    llm = llm_factory(
        "gemini-3.5-flash",
        client=client
    )

    # Initialize Context Recall scorer
    scorer = ContextRecall(llm=llm)

    # Evaluate context recall
    result = await scorer.ascore(
        user_input="What are the symptoms and causes of Type 2 diabetes?",

        retrieved_context=[
            "Type 2 diabetes symptoms include frequent urination and excessive thirst.",
            "People with Type 2 diabetes often experience fatigue and blurred vision."
        ],

        reference="Type 2 diabetes is caused by insulin resistance, often linked to obesity and a sedentary lifestyle. Its symptoms include frequent urination, excessive thirst, fatigue, blurred vision, and slow-healing sores."
    )

    print(f"Context Recall Score: {result.value}")


asyncio.run(main())