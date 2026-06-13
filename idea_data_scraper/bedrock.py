from __future__ import annotations

import os
import sys
from urllib.parse import quote

import httpx
import numpy as np
from dotenv import load_dotenv


load_dotenv()

DEFAULT_REGION = "us-east-1"
DEFAULT_CLAUDE_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
DEFAULT_EMBED_MODEL = "amazon.titan-embed-text-v2:0"
BEARER_TOKEN_KEY = "AWS_BEARER_TOKEN_BEDROCK"
EMBED_DIMENSIONS = 1024


def get_bearer_token() -> str:
    token = os.environ.get(BEARER_TOKEN_KEY)
    if not token:
        sys.exit(f"Missing env var {BEARER_TOKEN_KEY}")
    return token


def get_region() -> str:
    return os.environ.get("BEDROCK_REGION", DEFAULT_REGION)


def get_claude_model() -> str:
    return os.environ.get("BEDROCK_MODEL_ID", DEFAULT_CLAUDE_MODEL)


def get_screen_model() -> str:
    return os.environ.get("BEDROCK_SCREEN_MODEL_ID", get_claude_model())


def call_claude(
    prompt: str,
    *,
    max_tokens: int = 4000,
    timeout: float = 180.0,
    model_id: str | None = None,
) -> str:
    token = get_bearer_token()
    encoded_model = quote(model_id or get_claude_model(), safe="")
    url = f"https://bedrock-runtime.{get_region()}.amazonaws.com/model/{encoded_model}/invoke"
    payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    response = httpx.post(url, headers=headers, json=payload, timeout=timeout)
    if response.status_code != 200:
        raise RuntimeError(f"Bedrock {response.status_code}: {response.text[:500]}")
    data = response.json()
    return data["content"][0]["text"]


def embed_text(text: str, *, timeout: float = 60.0) -> np.ndarray:
    token = get_bearer_token()
    encoded_model = quote(DEFAULT_EMBED_MODEL, safe="")
    url = f"https://bedrock-runtime.{get_region()}.amazonaws.com/model/{encoded_model}/invoke"
    payload = {
        "inputText": text,
        "dimensions": EMBED_DIMENSIONS,
        "normalize": True,
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    response = httpx.post(url, headers=headers, json=payload, timeout=timeout)
    if response.status_code != 200:
        raise RuntimeError(f"Titan {response.status_code}: {response.text[:300]}")
    return np.array(response.json()["embedding"], dtype=np.float32)
