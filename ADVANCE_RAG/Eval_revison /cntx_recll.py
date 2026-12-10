from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall

client = AsyncOpenAI()
llm = llm_factory("gpt-5-mini", client=client)

scorer = ContextRecall(llm=llm)
# Example 1: Contexts cover symptoms but miss the cause (insulin resistance / obesity)
result = await scorer.ascore(
    user_input="What are the symptoms and causes of Type 2 diabetes?",
    retrieved_contexts=[
        "Type 2 diabetes symptoms include frequent urination and excessive thirst.",
        "People with Type 2 diabetes often experience fatigue and blurred vision."
    ],
    reference="Type 2 diabetes is caused by insulin resistance, often linked to obesity and a sedentary lifestyle. Its symptoms include frequent urination, excessive thirst, fatigue, blurred vision, and slow-healing sores."
)
print(f"Context Recall Score: {result.value}")