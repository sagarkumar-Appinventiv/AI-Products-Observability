"""LLM client with Groq primary and OpenRouter fallback.

Call order:
1. Groq  (llama-3.3-70b-versatile) — up to 3 attempts with back-off.
2. OpenRouter (openai/gpt-oss-120b:free) — up to 3 attempts, only if
   OPENROUTER_API_KEY is set and Groq has exhausted all retries.

Raises GroqAnalysisError only when *both* providers fail.
"""

import asyncio
import json
import logging

from groq import AsyncGroq
from config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_GROQ_MODEL = "llama-3.3-70b-versatile"
_OPENROUTER_MODEL = "openai/gpt-oss-120b:free"
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class GroqAnalysisError(Exception):
    """Raised when all LLM providers fail after retries."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _parse_response(response: object) -> dict:
    if isinstance(response, dict):
        return response
    if isinstance(response, str):
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            raise GroqAnalysisError("LLM returned non-JSON response")
    raise GroqAnalysisError("Unexpected LLM response format")


def _clean_json(raw: str) -> str:
    """Strip markdown fences and extract the first {...} block."""
    raw = raw.strip()
    # Remove ```json ... ``` or ``` ... ``` wrappers
    if raw.startswith("```"):
        lines = raw.splitlines()
        lines = lines[1:] if lines else lines          # drop opening fence
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]                         # drop closing fence
        raw = "\n".join(lines).strip()
    # Extract the outermost JSON object
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        return raw[start: end + 1]
    return raw


def _is_auth_error(exc_str: str) -> bool:
    return "401" in exc_str or "invalid_api_key" in exc_str or "Unauthorized" in exc_str


def _is_rate_limit(exc_str: str) -> bool:
    return "429" in exc_str or "Too Many Requests" in exc_str or "rate_limit" in exc_str


def _is_daily_limit(exc_str: str) -> bool:
    return "TPD" in exc_str or "tokens per day" in exc_str.lower()


# ---------------------------------------------------------------------------
# Single-provider call (3 retries with back-off)
# ---------------------------------------------------------------------------
async def _call_provider(
    client: AsyncGroq,
    model: str,
    system_prompt: str,
    user_content: str,
    temperature: float,
    max_tokens: int,
    use_json_mode: bool,
    provider_name: str,
) -> dict:
    """Try one provider up to 3 times. Raises the last exception on failure."""
    for attempt in range(3):
        try:
            kwargs: dict = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt.strip()},
                    {"role": "user", "content": user_content.strip()},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = await client.chat.completions.create(**kwargs)
            raw = response.choices[0].message.content
            cleaned = _clean_json(raw)
            return json.loads(cleaned)

        except Exception as exc:
            exc_str = str(exc)
            if "json_validate_failed" in exc_str or "400" in exc_str:
                logger.error(
                    "[%s] JSON validation failed | prompt: %r | user: %r",
                    provider_name, system_prompt[:120], user_content[:120],
                )
            logger.warning(
                "[%s] attempt %s/3 failed: %s", provider_name, attempt + 1, exc
            )
            # Auth errors are permanent — no point retrying the same key
            if _is_auth_error(exc_str):
                raise
            if attempt < 2:
                # Longer sleep on rate-limit, shorter otherwise
                await asyncio.sleep(8 if _is_rate_limit(exc_str) else 1)
                # On json_validate error retry without json_object mode
                if "json_validate_failed" in exc_str and use_json_mode:
                    use_json_mode = False
                continue
            raise  # re-raise on final attempt so caller can decide to fallback


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
async def call_groq(
    system_prompt: str,
    user_content: str,
    temperature: float = 0.1,
    max_tokens: int = 1000,
) -> dict:
    """Call Groq; fall back to OpenRouter if Groq fails.

    The function tries Groq first (llama-3.3-70b-versatile with json_object
    mode).  If Groq raises any exception (rate-limit, TPD exhausted, etc.)
    **and** OPENROUTER_API_KEY is configured, it transparently retries on
    OpenRouter (openai/gpt-oss-120b:free).  OpenRouter free models may not
    support json_object mode so we rely on prompt + JSON cleaning instead.

    Raises:
        GroqAnalysisError: when all providers are exhausted.
    """
    # ── 1. Try Groq ──────────────────────────────────────────────────────────
    groq_exc: Exception | None = None
    if settings.groq_api_key:
        groq_client = AsyncGroq(api_key=settings.groq_api_key)
        try:
            result = await _call_provider(
                client=groq_client,
                model=_GROQ_MODEL,
                system_prompt=system_prompt,
                user_content=user_content,
                temperature=temperature,
                max_tokens=max_tokens,
                use_json_mode=True,
                provider_name="Groq",
            )
            logger.debug("Groq responded successfully.")
            return result
        except Exception as exc:
            groq_exc = exc
            exc_str = str(exc)
            if _is_auth_error(exc_str):
                logger.warning(
                    "Groq API key is invalid or unauthorised (401) — switching to OpenRouter."
                )
            elif _is_daily_limit(exc_str):
                logger.warning(
                    "Groq daily token limit (TPD) reached — switching to OpenRouter."
                )
            else:
                logger.warning(
                    "Groq failed after retries (%s) — switching to OpenRouter.", exc
                )

    # ── 2. Fallback: OpenRouter ───────────────────────────────────────────────
    openrouter_key = settings.openrouter_api_key
    if not openrouter_key:
        raise GroqAnalysisError(
            "Groq failed and no OPENROUTER_API_KEY is configured."
        ) from groq_exc

    logger.info("Using OpenRouter fallback with model %s.", _OPENROUTER_MODEL)
    or_client = AsyncGroq(api_key=openrouter_key, base_url=_OPENROUTER_BASE_URL)
    try:
        result = await _call_provider(
            client=or_client,
            model=_OPENROUTER_MODEL,
            system_prompt=system_prompt,
            user_content=user_content,
            temperature=temperature,
            max_tokens=max_tokens,
            # Free models on OpenRouter often don't support json_object mode
            use_json_mode=False,
            provider_name="OpenRouter",
        )
        logger.info("OpenRouter responded successfully.")
        return result
    except Exception as exc:
        raise GroqAnalysisError(
            "Both Groq and OpenRouter failed."
        ) from exc