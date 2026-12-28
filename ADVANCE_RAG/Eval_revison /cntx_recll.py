import os
from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall

# Gemini API key
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY_4"))

# Initialize Gemini LLM
llm = llm_factory("gemini-3.5-flash", client=client)

# Initialize Context Recall scorer
scorer = ContextRecall(llm=llm)