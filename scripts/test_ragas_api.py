"""Quick test to understand RAGAS 0.4 result API."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from datasets import Dataset

llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

ds = Dataset.from_dict({
    "question": ["What is machine learning?"],
    "answer": ["Machine learning is a subset of AI that learns from data."],
    "contexts": [["Machine learning is a branch of artificial intelligence that uses data and algorithms to learn and improve."]],
    "ground_truth": ["Machine learning is a type of AI that learns from data patterns."],
})

result = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall], llm=llm, embeddings=emb)
print("Type:", type(result))
print("Dir (non-private):", [x for x in dir(result) if not x.startswith("_")])
print()

for k in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
    try:
        v = result[k]
        print(f'result["{k}"] = {v}')
    except Exception as e:
        print(f'result["{k}"] ERROR: {e}')

print()
df = result.to_pandas()
print("DataFrame columns:", list(df.columns))
print(df.to_string())
