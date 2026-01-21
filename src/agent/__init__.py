from openai import OpenAI


class Agent:
    client = OpenAI(base_url="http://localhost:1234/v1", api_key="")

    def query(self, prompt: str):
        return self.client.chat.completions.create(
            model="openai/gpt-oss-20b", messages=[{"role": "user", "content": prompt}], stream=True)


__all__ = ["Agent"]
