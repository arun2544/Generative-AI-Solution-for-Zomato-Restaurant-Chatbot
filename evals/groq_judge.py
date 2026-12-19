import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from deepeval.models.base_model import DeepEvalBaseLLM


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

MODEL_NAME = "openai/gpt-oss-20b"


class GroqJudge(DeepEvalBaseLLM):

    def __init__(self, model=MODEL_NAME):
        self.name = model
        self.client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

        if not os.getenv("GROQ_API_KEY"):
            raise ValueError(
                "GROQ_API_KEY was not found in the project .env file."
            )

        super().__init__(model=model)

    def load_model(self, *args, **kwargs):
        return self.client

    def generate(self, prompt, schema=None, *args, **kwargs):

        if isinstance(prompt, str):
            prompt_text = prompt
        else:
            prompt_text = json.dumps(
                prompt,
                ensure_ascii=False,
                default=str
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a careful evaluation judge. "
                    "Follow the user's evaluation instructions exactly."
                )
            },
            {
                "role": "user",
                "content": prompt_text
            }
        ]

        request_args = {
            "model": self.name,
            "messages": messages,
            "temperature": 0
        }

        if schema is not None:
            schema_definition = schema.model_json_schema()

            messages[1]["content"] += (
                "\n\nReturn valid JSON matching this exact schema:\n"
                + json.dumps(schema_definition, ensure_ascii=False)
            )

            request_args["response_format"] = {
                "type": "json_object"
            }

        response = self.client.chat.completions.create(
            **request_args
        )

        output = response.choices[0].message.content

        if not output:
            raise ValueError("Groq judge returned an empty response.")

        if schema is not None:
            # Models sometimes wrap JSON in Markdown code fences.
            cleaned = output.strip()

            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3].strip()

            try:
                parsed = json.loads(cleaned)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Groq judge returned invalid JSON: {exc}. "
                    f"Output: {cleaned[:500]}"
                ) from exc

            try:
                return schema.model_validate(parsed)
            except Exception as exc:
                raise ValueError(
                    f"Groq judge output did not match the required schema: {exc}"
                ) from exc

        return output.strip()

    async def a_generate(self, prompt, schema=None, *args, **kwargs):
        return await asyncio.to_thread(
            self.generate,
            prompt,
            schema=schema
        )

    def get_model_name(self, *args, **kwargs):
        return self.name
