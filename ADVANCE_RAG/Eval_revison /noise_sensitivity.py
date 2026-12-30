import os
import asyncio
from dotenv import load_dotenv
from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import NoiseSensitivity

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
    scorer = noise_sensitivity(llm=llm)

    # Example 2 : Response stays grounded in the reference despite noisy contexts
# The Louvre and French culture contexts are completely ignored by the response
    result = await scorer.ascore(
    user_input="Where is the Eiffel Tower located?",
    response="The Eiffel Tower is located in Paris, France.",
    reference="The Eiffel Tower is located in Paris, France.",
    retrieved_contexts=[
        "The Eiffel Tower is a landmark located in Paris, France.",
        "Paris is also home to the Louvre Museum, which contains thousands of artworks including the Mona Lisa.",
        "France is known for its cuisine, wine, and fashion industry."
    ]
    )
    print(f"Noise Sensitivity Score: {result.value}")

asyncio.run(main())