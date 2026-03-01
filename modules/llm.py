"""
modules/llm.py - Komunikacja z LM Studio przez OpenAI-compatible API
"""

import time
import logging
import requests
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "http://127.0.0.1:1234/v1"
REQUEST_TIMEOUT = 120


def _base_url(endpoint_url: str) -> str:
    url = endpoint_url.strip().rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def fetch_models(endpoint_url: str) -> List[Dict]:
    """
    Pobiera listę modeli z endpointu LM Studio.

    Returns:
        Lista słowników z kluczem 'id' lub pusta lista przy błędzie.
    """
    try:
        url = _base_url(endpoint_url) + "/models"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return response.json().get("data", [])
    except requests.exceptions.Timeout:
        logger.warning(f"Timeout podczas pobierania modeli z {endpoint_url}")
        return []
    except requests.exceptions.ConnectionError:
        logger.warning(f"Brak połączenia z {endpoint_url}")
        return []
    except Exception as e:
        logger.error(f"Błąd pobierania modeli: {e}")
        return []


def test_connection(endpoint_url: str) -> Dict:
    """
    Sprawdza dostępność endpointu.

    Returns:
        {'ok': bool, 'error': str|None, 'latency_ms': float}
    """
    result = {"ok": False, "error": None, "latency_ms": 0}
    try:
        start = time.time()
        url = _base_url(endpoint_url) + "/models"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        result["ok"] = True
        result["latency_ms"] = round((time.time() - start) * 1000, 1)
    except requests.exceptions.Timeout:
        result["error"] = "Timeout połączenia"
    except requests.exceptions.ConnectionError:
        result["error"] = "Brak połączenia z serwerem"
    except Exception as e:
        result["error"] = str(e)
    return result


def call_llm(
    endpoint_url: str,
    model_name: str,
    prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 1500,
) -> Optional[Dict]:
    """
    Wywołuje LLM przez OpenAI-compatible API.

    Returns:
        Dict z kluczami: output, tokens_input, tokens_output, processing_time_sec
        lub None przy błędzie.
    """
    try:
        url = _base_url(endpoint_url) + "/chat/completions"
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": "Jesteś pomocnym asystentem."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        start = time.time()
        response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        return {
            "output": data["choices"][0]["message"]["content"],
            "tokens_input": usage.get("prompt_tokens"),
            "tokens_output": usage.get("completion_tokens"),
            "processing_time_sec": time.time() - start,
        }
    except requests.exceptions.Timeout:
        logger.error("Timeout podczas generowania odpowiedzi LLM")
        return None
    except Exception as e:
        logger.error(f"Błąd wywołania LLM: {e}")
        return None
