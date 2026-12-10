from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision

client = AsyncOpenAI()
llm = llm_factory("gpt-5-mini", client=client)

scorer = ContextPrecision(llm=llm)