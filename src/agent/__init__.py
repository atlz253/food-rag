import json
from openai import OpenAI
from rag import RAG
from typing import Iterable, List
from openai.types.chat import (ChatCompletionToolUnionParam, ChatCompletionMessageParam, ChatCompletionMessageToolCallUnionParam,
                               ChatCompletionUserMessageParam, ChatCompletionAssistantMessageParam, ChatCompletionToolMessageParam, ChatCompletionSystemMessageParam)
from pydantic import BaseModel, Field

SYSTEM_PROMPT = """
Твоя роль - консультант по питанию.
* Указывай только точную калорийность продукта из функции calories_count
* Если функция calories_count не вернула калорийность, то упомяни об этом в ответе
* Используй функцию rag_query когда тебя спрашивают о рецептах, там хранятся актуальные рецепты
"""


class CaloriesCount(BaseModel):
    name: str = Field(description="Название продукта в именительном падеже")


def get_calories_count(name: str):
    products = {
        "творог": 100,
        "банан": 90,
        "сахар": 387,
        "клубника": 35,
        "круассан": 400
    }
    return products[name] if name in products else -1


class SearchRAG(BaseModel):
    query: str = Field(description="Запрос для поиска контекста")
    results_number: int = Field(
        description="Количество релевантных ответов", default=8)


class Agent:
    _client = OpenAI(base_url="http://localhost:1234/v1", api_key="")

    def __init__(self, rag: RAG):
        self._rag = rag

    def query(self, prompt: str):
        messages: List[ChatCompletionMessageParam] = [
            ChatCompletionSystemMessageParam(
                role="system", content=SYSTEM_PROMPT),
            ChatCompletionUserMessageParam(role="user", content=prompt)
        ]
        response = self._client.chat.completions.create(
            model="openai/gpt-oss-20b", messages=messages, tools=self._get_tools(), tool_choice="auto", stream=False, temperature=0.3)

        assistant_message = response.choices[0].message.model_dump()
        tool_calls: List[ChatCompletionMessageToolCallUnionParam] = assistant_message.get(
            "tool_calls", [])
        messages.append(ChatCompletionAssistantMessageParam(role="assistant", content=assistant_message.get(
            "content"), tool_calls=tool_calls))

        while tool_calls:
            for tool_call in tool_calls:
                self._handle_function_calling(
                    tool_call=tool_call, messages=messages)

            response = self._client.chat.completions.create(
                model="openai/gpt-oss-20b", messages=messages, tools=self._get_tools(), tool_choice="auto", stream=False, temperature=0.3)

            assistant_message = response.choices[0].message.model_dump()
            tool_calls = assistant_message.get("tool_calls", [])
            messages.append(ChatCompletionAssistantMessageParam(role="assistant", content=assistant_message.get(
                "content"), tool_calls=tool_calls))

        return self._client.chat.completions.create(model="openai/gpt-oss-20b", messages=messages, stream=True, temperature=0.3)

    def _get_tools(self) -> Iterable[ChatCompletionToolUnionParam]:
        return [{
            "type": "function",
            "function": {
                "name": "rag_query",
                "description": "Вызывай для получения дополнительного контекста для обработки вопроса",
                "parameters": SearchRAG.model_json_schema()
            }
        }, {
            "type": "function",
            "function": {
                "name": "calories_count",
                "description": "Вызывай для получения точного количества калорий на 100 грамм продукта (если информация отсутствует, то вернется -1)",
                "parameters": CaloriesCount.model_json_schema()
            }
        }]

    def _handle_function_calling(self, tool_call: ChatCompletionMessageToolCallUnionParam, messages: List[ChatCompletionMessageParam]):
        if not isinstance(tool_call, dict) or tool_call.get("type") != "function" or "function" not in tool_call:
            return
        args = json.loads(tool_call["function"]["arguments"])
        if tool_call["function"]["name"] == "rag_query":
            context = self._rag.query_context(
                text=args["query"], results_number=8)
            messages.append(ChatCompletionToolMessageParam(
                role="tool", content=context, tool_call_id=tool_call["id"]))
        elif tool_call["function"]["name"] == "calories_count":
            messages.append(ChatCompletionToolMessageParam(
                role="tool", content=str(get_calories_count(args["name"])), tool_call_id=tool_call["id"]))


__all__ = ["Agent"]
