"""Minimal OpenAI-compatible client for SSI's LiteLLM gateway (stdlib only).

The key is read from the environment (LITELLM_API_KEY); it is never stored in code.
"""
import json
import os
import urllib.error
import urllib.request

BASE_URL = os.environ.get("LITELLM_BASE_URL",
                          "https://apissidevbuddy-qa.ssidecisions.com/litellm/v1").rstrip("/")
SONNET = os.environ.get("MODEL_REASONING", "claude-sonnet-5-5")
HAIKU = os.environ.get("MODEL_FAST", "claude-haiku")


class LLMError(RuntimeError):
    pass


def chat(model, messages, tools=None, max_tokens=1500, temperature=0.2):
    key = os.environ.get("LITELLM_API_KEY")
    if not key:
        raise LLMError("LITELLM_API_KEY is not set on the server.")
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise LLMError(f"LLM gateway HTTP {e.code}: {e.read()[:300].decode(errors='ignore')}")
    except urllib.error.URLError as e:
        raise LLMError(f"LLM gateway unreachable: {e.reason}")
    return data["choices"][0]["message"]


def parse_json(text):
    """Extract the first JSON object from a model reply."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1:] if "\n" in text else text
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])
