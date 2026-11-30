from __future__ import annotations

import getpass
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Sequence

from openai import OpenAI


@dataclass
class AnswerResult:
    answers: list[str]
    raw_content: str
    model: str
    usage: dict


def get_api_key(config: dict, prompt: bool) -> str:
    variable = str(config["api_key_env"])
    key = os.getenv(variable, "").strip()
    if not key and prompt:
        key = getpass.getpass(f"{variable} (hidden, not saved): ").strip()
    if not key:
        raise RuntimeError(f"Set {variable} or rerun with --prompt-api-key")
    return key


def _usage_dict(response) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def parse_answers(content: str) -> list[str]:
    text = content.strip()
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    candidates = [fenced]
    match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            answers = data.get("answers", []) if isinstance(data, dict) else data
            if isinstance(answers, str):
                answers = [answers]
            if isinstance(answers, list):
                return [str(answer).strip() for answer in answers if str(answer).strip()]
        except (json.JSONDecodeError, AttributeError):
            continue
    line = text.splitlines()[-1] if text else ""
    line = re.sub(r"^(answer|answers)\s*:\s*", "", line, flags=re.IGNORECASE)
    return [part.strip(" \t\"'") for part in re.split(r"[,;|]", line) if part.strip(" \t\"'")]


class OpenRouterAnswerer:
    def __init__(self, config: dict, api_key: str):
        self.config = config
        self.client = OpenAI(
            base_url=str(config["base_url"]),
            api_key=api_key,
            timeout=float(config.get("timeout_seconds", 120)),
        )

    def _call(self, messages: list[dict]):
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                return self.client.chat.completions.create(
                    model=str(self.config["model"]),
                    messages=messages,
                    max_tokens=int(self.config["max_tokens"]),
                    extra_body={"reasoning": {"effort": str(self.config["reasoning_effort"])}},
                )
            except Exception as exc:  # transient provider/network failures
                last_error = exc
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError(str(last_error))

    def answer(self, question: str, evidence: Sequence[str]) -> AnswerResult:
        evidence_text = "\n".join(f"- {item}" for item in evidence) or "- No graph evidence retrieved."
        prompt = (
            "Answer only from the supplied knowledge-graph triples. "
            "Return valid JSON with one field named answers containing a list of short entity names. "
            "Return an empty list if the triples do not support an answer.\n\n"
            f"Question: {question}\nKnowledge graph triples:\n{evidence_text}"
        )
        messages: list[dict] = [{"role": "user", "content": prompt}]
        response = self._call(messages)
        reply = response.choices[0].message
        content = reply.content or ""
        total_usage = _usage_dict(response)
        if bool(self.config.get("self_check", False)):
            assistant_message = {"role": "assistant", "content": content}
            reasoning_details = getattr(reply, "reasoning_details", None)
            if reasoning_details is not None:
                assistant_message["reasoning_details"] = reasoning_details
            messages.extend(
                [
                    assistant_message,
                    {
                        "role": "user",
                        "content": "Verify every proposed answer against the triples. Return the corrected JSON only.",
                    },
                ]
            )
            response = self._call(messages)
            content = response.choices[0].message.content or ""
            second_usage = _usage_dict(response)
            for key, value in second_usage.items():
                if isinstance(value, int):
                    total_usage[key] = int(total_usage.get(key) or 0) + value
        return AnswerResult(parse_answers(content), content, str(self.config["model"]), total_usage)
