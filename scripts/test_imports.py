import sys
import os
from pathlib import Path
from types import ModuleType

# Add project root to sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load project environment variables from .env
from src.common.env import load_project_env
load_project_env()

# Monkey patch VertexAI modules
mock_chat_vertex = ModuleType("langchain_community.chat_models.vertexai")
mock_chat_vertex.ChatVertexAI = object
sys.modules["langchain_community.chat_models.vertexai"] = mock_chat_vertex

mock_llm_vertex = ModuleType("langchain_community.llms.vertexai")
mock_llm_vertex.VertexAI = object
sys.modules["langchain_community.llms.vertexai"] = mock_llm_vertex

from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from datasets import Dataset

print("Testing legacy/classic imports and initialization...")
try:
    llm_model = 'gpt-4o-mini'
    emb_model = 'text-embedding-3-small'
    
    llm = ChatOpenAI(model=llm_model, api_key=os.getenv("OPENAI_API_KEY"))
    embeddings = OpenAIEmbeddings(model=emb_model, api_key=os.getenv("OPENAI_API_KEY"))
    
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    
    print("Types of imported metrics:")
    print("faithfulness:", type(faithfulness))
    print("answer_relevancy:", type(answer_relevancy))
    
    # Try running a tiny evaluation to ensure everything binds and evaluates properly
    data = {
        "question": ["What is 1+1?"],
        "contexts": [["1+1 is equal to 2."]],
        "answer": ["1+1 is 2."],
        "ground_truth": ["1+1 is 2."]
    }
    dataset = Dataset.from_dict(data)
    
    print("Running evaluate()...")
    result = evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings)
    print("Evaluate ran successfully!")
    print("Result:", result)
except Exception as e:
    print(f"Failed: {e}")
