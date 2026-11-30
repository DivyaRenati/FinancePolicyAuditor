"""Unified LLM client for Azure OpenAI and Anthropic with graceful fallback."""
from __future__ import annotations

import json
import logging

import httpx

from .config import Settings

log = logging.getLogger(__name__)


class FinanceLLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def is_configured(self) -> bool:
        return self.settings.is_llm_configured

    @property
    def active_label(self) -> str:
        if not self.is_configured:
            return "rule_based_fallback"
        if self.settings.llm_provider == "azure_openai":
            return f"azure_openai ({self.settings.azure_deployment})"
        return f"anthropic ({self.settings.anthropic_model})"

    def chat_json(self, system_prompt: str, user_prompt: str) -> dict | None:
        if not self.is_configured:
            return None
        try:
            if self.settings.llm_provider == "azure_openai":
                return self._call_azure_openai(system_prompt, user_prompt)
            if self.settings.llm_provider == "anthropic":
                return self._call_anthropic(system_prompt, user_prompt)
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            log.warning("LLM call failed (%s); falling back to deterministic auditor.", exc)
        return None

    def chat_text(self, system_prompt: str, user_prompt: str) -> str | None:
        if not self.is_configured:
            return None
        try:
            if self.settings.llm_provider == "azure_openai":
                url = (
                    f"{self.settings.azure_endpoint}/openai/deployments/{self.settings.azure_deployment}"
                    f"/chat/completions?api-version={self.settings.azure_api_version}"
                )
                headers = {"api-key": self.settings.azure_api_key, "Content-Type": "application/json"}
                body = {
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                resp = httpx.post(url, headers=headers, json=body, timeout=self.settings.llm_timeout_s)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()

            if self.settings.llm_provider == "anthropic":
                url = "https://api.anthropic.com/v1/messages"
                headers = {
                    "x-api-key": self.settings.anthropic_api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                body = {
                    "model": self.settings.anthropic_model,
                    "max_tokens": 500,
                    "temperature": 0.1,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
                resp = httpx.post(url, headers=headers, json=body, timeout=self.settings.llm_timeout_s)
                resp.raise_for_status()
                return resp.json()["content"][0]["text"].strip()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            log.warning("LLM text call failed (%s); returning retrieved policy summary.", exc)
        return None

    def _call_azure_openai(self, system_prompt: str, user_prompt: str) -> dict:
        url = (
            f"{self.settings.azure_endpoint}/openai/deployments/{self.settings.azure_deployment}"
            f"/chat/completions?api-version={self.settings.azure_api_version}"
        )
        headers = {"api-key": self.settings.azure_api_key, "Content-Type": "application/json"}
        body = {
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = httpx.post(url, headers=headers, json=body, timeout=self.settings.llm_timeout_s)
        resp.raise_for_status()
        return json.loads(resp.json()["choices"][0]["message"]["content"])

    def _call_anthropic(self, system_prompt: str, user_prompt: str) -> dict:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": self.settings.anthropic_model,
            "max_tokens": 700,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = httpx.post(url, headers=headers, json=body, timeout=self.settings.llm_timeout_s)
        resp.raise_for_status()
        text = resp.json()["content"][0]["text"].strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        return json.loads(text)
