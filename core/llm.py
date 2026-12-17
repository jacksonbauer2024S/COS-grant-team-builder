"""Single validated entry point for every LLM call.

Every call is forced through ``call_llm`` so the same contract applies across
the whole pipeline: temperature 0, a fixed seed, JSON-object output, Pydantic
validation, at most two validation retries, a hard per-run call ceiling, and a
JSONL audit log. Callers never receive unvalidated model text.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from team_builder_submission_copy.core.config import Settings, get_settings
from team_builder_submission_copy.core.models import LLMSanityCheck


class LLMError(RuntimeError):
    """Base class for clear, user-facing LLM failures."""


class LLMCallCapExceeded(LLMError):
    """Raised when a run tries to exceed its configured LLM call ceiling."""


class LLMValidationError(LLMError):
    """Raised after all validation retries are exhausted."""


# A module-level counter models the "per run" cap: the team pipeline resets it
# with the build cap, and the chat layer resets it with the per-turn cap. The
# lock keeps the counter and the JSONL append safe if Streamlit runs threads.
_COUNTER_LOCK = threading.Lock()
_calls_used = 0
_call_cap: int | None = None


def reset_call_counter(cap: int | None = None) -> None:
    """Start a new run and set its hard LLM call ceiling.

    If ``cap`` is None, calls fall back to ``max_llm_calls_per_build`` from
    config.yaml. Chat turns should pass ``max_llm_calls_per_chat_turn``.
    """
    global _calls_used, _call_cap
    if cap is not None and cap < 1:
        raise ValueError("LLM call cap must be at least 1")
    with _COUNTER_LOCK:
        _calls_used = 0
        _call_cap = cap


def calls_used() -> int:
    """Return the number of API attempts made in the current run."""
    with _COUNTER_LOCK:
        return _calls_used


def _effective_cap(settings: Settings) -> int:
    """Resolve the cap for this run, defaulting to the build ceiling."""
    return _call_cap if _call_cap is not None else settings.max_llm_calls_per_build


def _reserve_call(settings: Settings, purpose: str) -> int:
    """Reserve the next call slot or fail loudly when the cap is exhausted."""
    global _calls_used
    cap = _effective_cap(settings)
    with _COUNTER_LOCK:
        if _calls_used >= cap:
            raise LLMCallCapExceeded(
                f"LLM call cap reached for purpose={purpose!r}: "
                f"{_calls_used} of {cap} calls already used this run"
            )
        _calls_used += 1
        return _calls_used


def _build_client(settings: Settings) -> OpenAI:
    """Build the VT ARC client, failing early with an actionable message."""
    if not settings.vt_arc_api_key:
        raise LLMError(
            "No LLM API key configured. Set VT_ARC_API_KEY (or OPEN_AI_API_KEY) "
            "in .env; see .env.example for the expected keys."
        )
    return OpenAI(
        base_url=settings.vt_arc_base_url,
        api_key=settings.vt_arc_api_key,
        timeout=settings.llm_timeout_seconds,
    )


def _system_prompt(schema: type[BaseModel], system: str) -> str:
    """Combine the caller's instructions with the schema's JSON contract."""
    schema_text = json.dumps(
        schema.model_json_schema(), indent=2, sort_keys=True, ensure_ascii=False
    )
    return (
        "You are a precise JSON-generation service. Return exactly one JSON "
        "object and nothing else. The object must validate against the JSON "
        "Schema below. Do not wrap it in markdown fences and do not add "
        "commentary.\n\n"
        f"JSON Schema:\n{schema_text}\n\n"
        f"Task instructions:\n{system}"
    )


def _extract_json_object(text: str) -> str:
    """Recover the JSON object from common model response wrappers.

    Models occasionally ignore the JSON-only instruction and add markdown
    fences or a sentence before the object. We only strip those wrappers; the
    result still has to pass Pydantic validation before it is used.
    """
    cleaned = (text or "").strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    return cleaned


def _write_log(entry: dict[str, Any], settings: Settings) -> None:
    """Append one JSON line per API attempt to logs/llm_calls.jsonl."""
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = settings.logs_dir / "llm_calls.jsonl"
    line = json.dumps(entry, ensure_ascii=False, default=str)
    with _COUNTER_LOCK:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def call_llm(
    prompt: str,
    system: str,
    schema: type[BaseModel],
    purpose: str,
) -> BaseModel:
    """Make one validated LLM call and return the parsed Pydantic object.

    Validation failures are retried at most ``llm_max_validation_retries``
    times (default 2) with the failed response and the validation error fed
    back to the model. Network/API errors are not retried; they are logged and
    raised immediately so the caller can show a clear failure.
    """
    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise TypeError("schema must be a Pydantic BaseModel subclass")

    settings = get_settings()
    client = _build_client(settings)

    # The initial conversation. On validation retries we append the failed
    # assistant text plus a correction message so the next attempt has context.
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _system_prompt(schema, system)},
        {"role": "user", "content": prompt},
    ]

    max_attempts = settings.llm_max_validation_retries + 1
    last_validation_error: ValidationError | None = None

    for attempt in range(1, max_attempts + 1):
        used = _reserve_call(settings, purpose)
        started = time.perf_counter()
        raw_text = ""
        resolved_model: str | None = None

        try:
            response = client.chat.completions.create(
                model=settings.vt_arc_model,
                messages=messages,
                temperature=settings.llm_temperature,
                seed=settings.llm_seed,
                response_format={"type": "json_object"},
            )
            resolved_model = getattr(response, "model", None)
            raw_text = response.choices[0].message.content or ""

            # Parse and validate before any text leaves this function.
            json_text = _extract_json_object(raw_text)
            validated = schema.model_validate_json(json_text)

        except ValidationError as exc:
            last_validation_error = exc
            _write_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "purpose": purpose,
                    "schema": schema.__name__,
                    "model": settings.vt_arc_model,
                    "resolved_model": resolved_model,
                    "attempt": attempt,
                    "temperature": settings.llm_temperature,
                    "seed": settings.llm_seed,
                    "system": messages[0]["content"],
                    "prompt": prompt,
                    "messages": messages,
                    "response": raw_text,
                    "success": False,
                    "error": f"ValidationError: {exc}",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    "calls_used": used,
                },
                settings,
            )

            if attempt < max_attempts:
                # Give the retry the exact failure so it can correct the shape
                # rather than repeating the same invalid output.
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "The previous response failed Pydantic validation: "
                            f"{exc}. Return only a corrected JSON object that "
                            "matches the schema."
                        ),
                    }
                )
            continue

        except Exception as exc:
            # API, network, timeout, or authentication failure: log what we
            # know, then raise a single clear error for the UI layer.
            _write_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "purpose": purpose,
                    "schema": schema.__name__,
                    "model": settings.vt_arc_model,
                    "resolved_model": resolved_model,
                    "attempt": attempt,
                    "temperature": settings.llm_temperature,
                    "seed": settings.llm_seed,
                    "system": messages[0]["content"],
                    "prompt": prompt,
                    "messages": messages,
                    "response": raw_text,
                    "success": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    "calls_used": used,
                },
                settings,
            )
            raise LLMError(
                f"LLM call failed for purpose={purpose!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        _write_log(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "purpose": purpose,
                "schema": schema.__name__,
                "model": settings.vt_arc_model,
                "resolved_model": resolved_model,
                "attempt": attempt,
                "temperature": settings.llm_temperature,
                "seed": settings.llm_seed,
                "system": messages[0]["content"],
                "prompt": prompt,
                "messages": messages,
                "response": raw_text,
                "success": True,
                "error": None,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "calls_used": used,
            },
            settings,
        )
        return validated

    raise LLMValidationError(
        f"LLM output for purpose={purpose!r} failed validation after "
        f"{max_attempts} attempts: {last_validation_error}"
    )


def _main() -> None:
    """Phase 0 done check: send one real prompt and print the validated object."""
    settings = get_settings()
    reset_call_counter(settings.max_llm_calls_per_build)

    result = call_llm(
        prompt=(
            'Return a JSON object with "message" set to "sanity check passed" '
            'and "confident" set to true.'
        ),
        system="You are responding to a connectivity test. Return only the requested JSON.",
        schema=LLMSanityCheck,
        purpose="phase0_sanity_check",
    )

    print("Validated LLM response:")
    print(result.model_dump_json(indent=2))
    print(
        f"LLM calls used: {calls_used()}/{settings.max_llm_calls_per_build}"
    )
    print(f"Audit log: {settings.logs_dir / 'llm_calls.jsonl'}")


if __name__ == "__main__":
    _main()
