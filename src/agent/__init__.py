from openai import OpenAI
from rag import RAG


class Agent:
    _client = OpenAI(base_url="http://localhost:1234/v1", api_key="")

    def __init__(self, rag: RAG):
        self._rag = rag

    def query(self, prompt: str):
        context = self._rag.query_context(text=prompt, results_number=8)
        return self._client.chat.completions.create(
            model="openai/gpt-oss-20b", messages=[{"role": "user", "content": f"контекст:\n{context}\nвопрос:\n{prompt}"}], stream=True)


__all__ = ["Agent"]
