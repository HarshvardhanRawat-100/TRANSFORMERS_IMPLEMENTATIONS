import os
import asyncio
from dotenv import load_dotenv
from google import genai
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import AnswerRelevancy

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

    embeddings = embedding_factory("google", model="gemini-embedding-2-preview", client=client)

    scorer = AnswerRelevancy(llm=llm, embeddings=embeddings)

    # Example 1 : Response answers the question but drifts into tangential information
    # Mentioning the compromise between Sydney and Melbourne dilutes relevancy
    result = await scorer.ascore(
    user_input="What is the capital of Australia?",
    response="Australia is a large country in the Southern Hemisphere. It has many major cities including Sydney, Melbourne, and Brisbane. Canberra is the capital city, chosen as a compromise between Sydney and Melbourne. Australia also has a diverse economy driven by mining and agriculture."
    )
    print(f"Response Relevancy Score: {result.value}")

asyncio.run(main())