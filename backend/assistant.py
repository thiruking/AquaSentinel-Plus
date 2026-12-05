"""Grounded pond assistant for AquaSentinel+.

The dashboard can ask questions about the latest reading of a pond. Two answer
paths share the same grounded context:

* ``llm`` - an OpenAI-compatible chat-completions provider. Groq, OpenRouter,
  Together and a local Ollama server all speak this shape. The key is read from
  the environment only (``AQUASENTINEL_LLM_API_KEY``); it is never written to a
  response, a log line or the repository.
* ``rules`` - a deterministic answer built from the same classification result
  and recommendations the dashboard already shows. It is used when no key is
  configured or when the provider call fails, so the chat panel is never a dead
  end during a demo.

Both paths obey the same safety rules: no invented readings, no medicine,
antibiotic, pesticide or dosage advice, and an explicit "re-measure" line.

Configuration (environment, or a local ``.env.local`` that is git-ignored)::

    AQUASENTINEL_LLM_API_KEY   provider key (required to enable the LLM path)
    AQUASENTINEL_LLM_BASE_URL  default https://api.groq.com/openai/v1
    AQUASENTINEL_LLM_MODEL     default llama-3.3-70b-versatile
    AQUASENTINEL_LLM_TIMEOUT   seconds, default 20
    AQUASENTINEL_LLM_MAX_TOKENS default 420

Run ``python assistant.py --check`` from ``backend/`` to print whether a key is
configured and which models the provider offers. It never prints the key.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from species_config import (
    PARAMETER_UNITS,
    PARAMETERS,
    SPECIES_PROFILES,
)

logger = logging.getLogger("aquasentinel.assistant")

DISCLAIMER = (
    "Advisory only. Re-measure before acting, and follow local aquaculture "
    "extension guidance for any treatment or dosage."
)

MAX_MESSAGE_CHARS = 1200
MAX_HISTORY_TURNS = 6
MAX_REPLY_CHARS = 2000

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_TIMEOUT = 20.0
DEFAULT_MAX_TOKENS = 420

PARAMETER_LABELS = {
    "ph": "pH",
    "do": "Dissolved oxygen",
    "ammonia": "Ammonia",
    "nitrate": "Nitrate",
    "turbidity": "Turbidity",
    "temperature": "Temperature",
    "salinity": "Salinity",
}

# Aliases used by the rules path. Bare "do" is deliberately absent: it is far
# more often the verb ("what do I do") than the dissolved-oxygen parameter.
_PARAMETER_PATTERNS = (
    ("ammonia", r"\bammonia\b|\bnh3\b|\bnh₃\b"),
    ("nitrate", r"\bnitrate\b|\bno3\b|\bno₃\b"),
    ("turbidity", r"\bturbidity\b|\bcloudy\b|\bmuddy\b"),
    ("temperature", r"\btemperature\b|\btemp\b|\btoo hot\b|\btoo cold\b"),
    ("salinity", r"\bsalinity\b|\bsalt(y|iness)?\b"),
    ("ph", r"\bph\b|\bacid(ic)?\b|\balkaline\b"),
    ("do", r"\bdissolved oxygen\b|\boxygen\b|\baeration\b|\baerator\b"),
)

SYSTEM_PROMPT = """You are the AquaSentinel+ pond assistant, a water-quality adviser for coastal aquaculture.

Rules you must follow:
- Answer only from the POND CONTEXT below. Never invent readings, safe ranges, model results or thresholds.
- The final verdict is set by the Pollution Index band plus anomaly/trend escalation. Do not contradict it.
- Be concrete and practical. Give at most three actions, in the order they should be done.
- Never prescribe medicines, antibiotics, pesticides or chemical dosages. For treatment plans, point to a local aquaculture extension officer.
- If the context does not answer the question, say so plainly and suggest what to re-measure or which parameter to watch.
- Write for a pond owner: short sentences, no tables, no markdown headings. Keep it under 180 words.
- End with one short safety line asking the owner to re-measure before a major change."""

# The dashboard's mode selector has to reach the model, otherwise switching it
# looks broken: the same paragraph came back in both wordings.
_STYLE_HINTS = {
    "technical": (
        "Wording: technical. The reader is farm staff. Use the parameter names and units, "
        "and you may mention the Pollution Index and safe ranges."
    ),
    "farmer": (
        "Wording: plain language for a pond owner. Avoid jargon and abbreviations, and say "
        "what to do in everyday words."
    ),
}


@dataclass(frozen=True)
class AssistantConfig:
    """Resolved provider settings. ``api_key`` is never serialised."""

    api_key: str | None
    base_url: str
    model: str
    timeout: float
    max_tokens: int

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def provider(self) -> str:
        return urllib.parse.urlparse(self.base_url).hostname or "custom"


_env_file_loaded = False


def load_env_file(path: str | Path | None = None) -> bool:
    """Load ``KEY=VALUE`` pairs from a local ``.env.local`` without overriding env.

    Returns ``True`` when a file was read. ``AQUASENTINEL_SKIP_ENV_FILE=1``
    disables the loader; the test suite sets it so a developer's local key can
    never make a "not configured" test pass or fail by accident.
    """
    if os.environ.get("AQUASENTINEL_SKIP_ENV_FILE") == "1":
        return False

    candidates = [Path(path)] if path else [
        Path.cwd() / ".env.local",
        Path(__file__).resolve().parent.parent / ".env.local",
    ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        for raw in candidate.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        return True
    return False


def get_config() -> AssistantConfig:
    """Read the provider configuration from the environment (lazy, cached load)."""
    global _env_file_loaded
    if not _env_file_loaded:
        load_env_file()
        _env_file_loaded = True

    key = os.environ.get("AQUASENTINEL_LLM_API_KEY", "").strip() or None
    return AssistantConfig(
        api_key=key,
        base_url=os.environ.get("AQUASENTINEL_LLM_BASE_URL", DEFAULT_BASE_URL).strip(),
        model=os.environ.get("AQUASENTINEL_LLM_MODEL", DEFAULT_MODEL).strip(),
        timeout=_float_env("AQUASENTINEL_LLM_TIMEOUT", DEFAULT_TIMEOUT),
        max_tokens=_int_env("AQUASENTINEL_LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS),
    )


def _float_env(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, ""))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


# --------------------------------------------------------------- grounding


def _top_contributors(result: dict, limit: int = 3) -> list[tuple[str, dict]]:
    contributions = result.get("contributions") or {}
    ranked = sorted(
        (
            (parameter, item)
            for parameter, item in contributions.items()
            if float(item.get("deviation_pct", 0.0)) > 0.0
        ),
        key=lambda pair: float(pair[1].get("contribution_share_pct", 0.0)),
        reverse=True,
    )
    return ranked[:limit]


def build_context(
    pond: dict,
    reading: dict | None,
    result: dict,
    recommendations: list[dict],
    recent_indices: list[float] | None = None,
) -> str:
    """Render the verified state of one pond as plain text for the model."""
    species = pond["species"]
    label = SPECIES_PROFILES[species]["label"]
    lines = [
        f"Pond: {pond.get('name', pond['id'])} ({pond['id']}), species: {label}.",
        (
            f"Final verdict: {result['final_classification']} "
            f"(Pollution Index {result['pollution_index']}/100; "
            f"index band {result['pollution_index_band']})."
        ),
        f"Verdict explanation: {result['explanation']}",
    ]

    if reading:
        values = ", ".join(
            f"{parameter}={reading[parameter]} {PARAMETER_UNITS[parameter]}"
            for parameter in PARAMETERS
            if parameter in reading
        )
        lines.append(f"Latest reading: {values}.")

    contributors = _top_contributors(result)
    if contributors:
        lines.append("Parameters outside their safe range (largest share first):")
        for parameter, item in contributors:
            low, high = item["safe_range"]
            lines.append(
                f"- {PARAMETER_LABELS.get(parameter, parameter)}: {item['value']} "
                f"(safe {low}-{high} {PARAMETER_UNITS.get(parameter, '')}); "
                f"deviation {item['deviation_pct']}%, share {item['contribution_share_pct']}%."
            )
    else:
        lines.append("Every parameter is inside its safe range for this species.")

    ml_label = result.get("ml_prediction")
    if ml_label and ml_label != "unknown":
        confidence = result.get("ml_confidence")
        suffix = f" ({confidence}% confidence)" if confidence is not None else ""
        lines.append(f"ML advisory label: {ml_label}{suffix}. It does not override the verdict.")
    if result.get("consistency_note"):
        lines.append(f"Consistency note: {result['consistency_note']}")

    anomaly = result.get("anomaly") or {}
    lines.append(
        "Anomaly check: flagged as atypical." if anomaly.get("is_anomaly") else "Anomaly check: normal."
    )
    warnings = result.get("trend_warnings") or []
    lines.append(
        "Trend warnings: " + " ".join(str(warning) for warning in warnings)
        if warnings
        else "Trend warnings: none."
    )

    if recommendations:
        lines.append("Recommended actions already selected by the rule engine:")
        for item in recommendations[:3]:
            lines.append(f"- {item['message']}")

    if recent_indices:
        values = ", ".join(str(value) for value in recent_indices)
        lines.append(f"Recent Pollution Index values, oldest first: {values}.")

    return "\n".join(lines)


# ------------------------------------------------------------------- rules


def _parameter_in_question(question: str) -> str | None:
    text = question.lower()
    for parameter, pattern in _PARAMETER_PATTERNS:
        if re.search(pattern, text):
            return parameter
    return None


def _action_for(parameter: str, recommendations: list[dict]) -> str | None:
    for item in recommendations:
        if item.get("parameter") == parameter:
            return item["message"]
    return None


def _numbered(messages: list[str]) -> str:
    if not messages:
        return ""
    return "\n".join(f"{index}. {message}" for index, message in enumerate(messages, start=1))


def _closing_line(mode: str) -> str:
    """The last instruction before the disclaimer; the mode selector picks the wording."""
    if mode == "technical":
        return (
            "Re-measure after the change and compare the Pollution Index with the previous "
            "reading; if it keeps rising, escalate to your local extension officer."
        )
    return (
        "Take a fresh reading after the change and watch the same parameters; "
        "if the index keeps rising, escalate to your local extension officer."
    )


def rules_answer(
    question: str,
    pond: dict,
    result: dict,
    recommendations: list[dict],
    mode: str = "farmer",
) -> str:
    """A deterministic answer derived only from the classification result.

    This is the path used when no provider key is configured, and the safety
    net when the provider errors. It cannot hallucinate a reading because every
    number comes from ``result``.
    """
    species = pond["species"]
    label = SPECIES_PROFILES[species]["label"]
    verdict = result["final_classification"]
    index = result["pollution_index"]
    parameter = _parameter_in_question(question)
    text = question.lower()

    if parameter:
        item = result["contributions"][parameter]
        low, high = item["safe_range"]
        name = PARAMETER_LABELS.get(parameter, parameter)
        unit = PARAMETER_UNITS.get(parameter, "")
        reading = f"{item['value']} {unit}".strip()
        if float(item["deviation_pct"]) <= 0.0:
            answer = (
                f"{name} is {reading}, inside the safe range of {low}-{high} {unit} for {label}. "
                f"It is not contributing to the current Pollution Index of {index}/100."
            )
        else:
            answer = (
                f"{name} is {reading}, outside the safe range of {low}-{high} {unit} for {label}. "
                f"It accounts for {item['contribution_share_pct']}% of the current Pollution Index "
                f"of {index}/100, and the pond is {verdict}."
            )
            action = _action_for(parameter, recommendations)
            if action:
                answer += f"\n\nWhat to do: {action}"
        return answer + f"\n\n{DISCLAIMER}"

    if re.search(r"\bwhy\b|\breason\b|\bexplain\b|\bcontribut", text):
        contributors = _top_contributors(result)
        if contributors:
            drivers = "; ".join(
                f"{PARAMETER_LABELS.get(name, name)} {item['value']} "
                f"(share {item['contribution_share_pct']}%)"
                for name, item in contributors
            )
            answer = f"The pond is {verdict} at Pollution Index {index}/100. Main drivers: {drivers}."
        else:
            answer = (
                f"The pond is {verdict} at Pollution Index {index}/100 even though every parameter "
                "is inside its safe range, so the anomaly or drift check raised the verdict."
            )
        if result.get("trend_warnings"):
            answer += " Drift warnings: " + " ".join(result["trend_warnings"])
        return answer + f"\n\n{DISCLAIMER}"

    if re.search(r"\bsafe\b|\bstatus\b|\bhow is\b|\bhow are\b|\bproblem\b|\brisk\b", text):
        actions = [item["message"] for item in recommendations[:3]]
        answer = f"{pond.get('name', pond['id'])} — {label} — is {verdict}, Pollution Index {index}/100."
        if result.get("trend_warnings"):
            answer += " The drift check also flagged: " + " ".join(result["trend_warnings"])
        if verdict != "Safe" and actions:
            answer += "\n\n" + _numbered(actions)
        return answer + "\n\n" + _closing_line(mode) + f"\n\n{DISCLAIMER}"

    # Default: what can I do?
    heading = (
        f"Right now {pond.get('name', pond['id'])} — {label} — is {verdict} "
        f"at Pollution Index {index}/100."
    )
    if verdict == "Safe" and not _top_contributors(result):
        return (
            heading
            + " No parameter is outside its safe range, so there is nothing to correct today. "
            "Keep the routine checks going and watch for sudden changes after rain or heavy feeding."
            + f"\n\n{DISCLAIMER}"
        )

    actions = [item["message"] for item in recommendations[:3]]
    if actions:
        answer = heading + "\n\nDo these first:\n" + _numbered(actions)
    else:
        answer = heading + " No parameter is outside its safe range, so keep routine monitoring."
    answer += "\n\n" + _closing_line(mode)
    return answer + f"\n\n{DISCLAIMER}"


# --------------------------------------------------------------------- llm


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    """POST JSON and decode the response. Kept separate so tests can stub it."""
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _clean_history(history: list[dict] | None) -> list[dict]:
    cleaned = []
    for item in (history or [])[-MAX_HISTORY_TURNS:]:
        role = item.get("role")
        content = str(item.get("content", ""))[:MAX_MESSAGE_CHARS].strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def _ask_llm(
    config: AssistantConfig,
    context: str,
    question: str,
    history: list[dict] | None = None,
    mode: str = "farmer",
) -> str | None:
    """Call the provider and return the reply, or ``None`` on any failure.

    Failures are logged by status code only. The API key lives in a request
    header, so it must never reach a log line, an exception message or a reply.
    """
    style = _STYLE_HINTS.get(mode, _STYLE_HINTS["farmer"])
    system = SYSTEM_PROMPT + "\n\n" + style + "\n\nPOND CONTEXT\n" + context
    messages = [{"role": "system", "content": system}]
    messages.extend(_clean_history(history))
    messages.append({"role": "user", "content": question})

    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": config.max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    url = config.base_url.rstrip("/") + "/chat/completions"
    try:
        data = _post_json(url, payload, headers, config.timeout)
        reply = data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        logger.warning("Assistant provider returned HTTP %s", exc.code)
        return None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("Assistant provider unreachable: %s", type(exc).__name__)
        return None
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Assistant provider sent an unusable response: %s", type(exc).__name__)
        return None

    if not isinstance(reply, str) or not reply.strip():
        return None
    return reply.strip()[:MAX_REPLY_CHARS]


def list_models(config: AssistantConfig | None = None) -> list[str]:
    """Return the model ids the provider advertises (empty when unconfigured)."""
    config = config or get_config()
    if not config.configured:
        return []
    request = urllib.request.Request(
        config.base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {config.api_key}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=config.timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return [item["id"] for item in data.get("data", []) if item.get("id")]


# ------------------------------------------------------------------ public


def answer(
    *,
    pond: dict,
    reading: dict | None,
    result: dict,
    recommendations: list[dict],
    question: str,
    mode: str = "farmer",
    history: list[dict] | None = None,
    recent_indices: list[float] | None = None,
) -> dict:
    """Answer one question about one pond.

    Returns a dict with ``reply``, ``source`` (``llm``, ``rules`` or
    ``rules-fallback``), the model name when the LLM answered, the pond id and
    the verdict the answer is grounded in, plus the safety disclaimer.
    """
    question = (question or "").strip()[:MAX_MESSAGE_CHARS]
    if not question:
        raise ValueError("question must not be empty")

    config = get_config()
    source = "rules"
    reply = None

    if config.configured:
        context = build_context(pond, reading, result, recommendations, recent_indices)
        reply = _ask_llm(config, context, question, history, mode)
        if reply:
            source = "llm"
        else:
            source = "rules-fallback"

    if reply is None:
        reply = rules_answer(question, pond, result, recommendations, mode)

    return {
        "reply": reply,
        "source": source,
        "model": config.model if source == "llm" else None,
        "pond_id": pond["id"],
        "classification": result["final_classification"],
        "pollution_index": result["pollution_index"],
        "disclaimer": DISCLAIMER,
    }


def _main() -> None:  # pragma: no cover - manual setup helper
    config = get_config()
    print(f"configured: {config.configured}")
    print(f"provider:   {config.provider if config.configured else '-'}")
    print(f"model:      {config.model if config.configured else '-'}")
    print(f"base_url:   {config.base_url}")
    if not config.configured:
        print("Set AQUASENTINEL_LLM_API_KEY in the environment or in .env.local.")
        return
    try:
        models = list_models(config)
    except Exception as exc:  # noqa: BLE001 - setup helper prints the reason
        print(f"could not list models: {type(exc).__name__}")
        return
    print(f"models ({len(models)}):")
    for model_id in models[:40]:
        print(f"  {model_id}")


if __name__ == "__main__":  # pragma: no cover
    _main()
