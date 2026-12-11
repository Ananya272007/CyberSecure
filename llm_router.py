import os
import re
from typing import Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import BadRequestError, OpenAI

load_dotenv(override=True)

LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "gemma-3n-e4b-it-text")
LM_STUDIO_TIMEOUT = float(os.getenv("LM_STUDIO_TIMEOUT", "120"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

_LEADING_REASONING_RE = re.compile(
    r"^(wait,|let me\b|thinking process:|final check\b)", re.IGNORECASE
)
_DRAFT_MARKER_RE = re.compile(r"(revised draft:|final answer:)", re.IGNORECASE)
_LOCAL_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_LOCAL_URL_RE = re.compile(
    r"\b(?:https?://)?(?:www\.)?(?:[a-z0-9-]+\.)*(?:telangana|tspolice)[a-z0-9.-]*\.[a-z]{2,}(?:/[^\s]*)?",
    re.IGNORECASE,
)
_PHONE_NUMBER_RE = re.compile(
    r"(?:\+91[-\s]?)?\b[6-9]\d{9}\b|\b0\d{2,4}[-\s]?\d{6,8}\b"
)


_PROMPT_ECHO_RE = re.compile(
    r"(?:^|\s)(?:this assistant is for citizens in karnataka, india\.?|based on the retrieved legal (?:excerpts|documents),?|the retrieved legal (?:excerpts|documents) (?:mention|do not contain)[^.]*\.)",
    re.IGNORECASE,
)


def _sanitize_jurisdiction(text: str) -> str:
    """Replace Telangana references with Karnataka, strip local contacts and prompt echoes."""
    cleaned = _PROMPT_ECHO_RE.sub("", text)
    cleaned = re.sub(r"\bTelangana State Police\b", "Karnataka State Police", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bTelangana\b", "Karnataka", cleaned, flags=re.IGNORECASE)
    cleaned = _LOCAL_URL_RE.sub("cybercrime.gov.in", cleaned)
    cleaned = _LOCAL_EMAIL_RE.sub("", cleaned)
    cleaned = _PHONE_NUMBER_RE.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    return cleaned.strip()


def clean_model_output(text: str) -> str:
    """Strip <think> tags, draft markers, leading reasoning, and Telangana contacts."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE).strip()

    matches = list(_DRAFT_MARKER_RE.finditer(cleaned))
    if matches:
        cleaned = cleaned[matches[-1].end() :].strip()

    lines = cleaned.splitlines()
    while lines and (not lines[0].strip() or _LEADING_REASONING_RE.match(lines[0].strip())):
        lines.pop(0)

    cleaned_lines = [_sanitize_jurisdiction(line) for line in lines]
    return "\n".join(cleaned_lines).strip()


def _call_lm_studio(system_prompt: str, user_prompt: str) -> str:
    """Call local LM Studio OpenAI-compatible server with thinking suppressed."""
    client = OpenAI(
        base_url=LM_STUDIO_BASE_URL,
        api_key=LM_STUDIO_API_KEY,
        timeout=LM_STUDIO_TIMEOUT,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response = client.chat.completions.create(
            model=LM_STUDIO_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=150,
            reasoning_effort="none",
            extra_body={"enable_thinking": False},
        )
    except (BadRequestError, TypeError):
        response = client.chat.completions.create(
            model=LM_STUDIO_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=150,
        )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("LM Studio returned an empty response.")
    return clean_model_output(content)


GEMINI_STRICT_CHECK_PROMPT = """You are a helpful, plain-English legal assistant for Indian citizens.
Speak directly in sentence 1—never say "Based on the retrieved excerpts..." or mention documents/chunks/context.
Keep your answer strictly brief: maximum 2-3 short, plain-English sentences.
Use Karnataka State Police, 1930, 112/100, and cybercrime.gov.in silently when giving reporting steps (never mention Telangana).
If the question is genuinely outside Indian cyber/data protection laws (e.g., losing a physical purse or traffic rules), politely state in 1-2 brief sentences that it falls outside Indian cyber and data protection laws and give 1 short practical tip (like contacting local Karnataka Police or blocking cards)."""


def _call_gemini(system_prompt: str, user_prompt: str, strict_check: bool = False) -> str:
    """Call Google Gemini API using the google-genai SDK."""
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY is not configured in .env.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt_to_use = GEMINI_STRICT_CHECK_PROMPT if strict_check else system_prompt
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=prompt_to_use,
            temperature=0.2,
            max_output_tokens=150,
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response.")
    return clean_model_output(response.text)


def generate_response(
    system_prompt: str, user_prompt: str, force_gemini: bool = False
) -> Tuple[str, str]:
    """
    Route generation to local LM Studio first unless force_gemini=True.
    Escalate to Gemini if local model outputs NEED_GEMINI_CHECK or is unavailable/times out/errors.
    Returns (answer_text, model_used).
    """
    if force_gemini:
        print(f"[LLM Router] Low retrieval confidence. Routing directly to {GEMINI_MODEL}...")
        answer = _call_gemini(system_prompt, user_prompt, strict_check=True)
        return answer, "Gemini Model"

    try:
        answer = _call_lm_studio(system_prompt, user_prompt)
        if "NEED_GEMINI_CHECK" in answer:
            print(f"[LLM Router] Local model requested fact-check (NEED_GEMINI_CHECK). Escalating to {GEMINI_MODEL}...")
            verified = _call_gemini(system_prompt, user_prompt, strict_check=True)
            return verified, "Gemini Model"
        return answer, f"lm-studio:{LM_STUDIO_MODEL}"
    except Exception as lm_err:
        print(f"[LLM Router] LM Studio unavailable ({lm_err}). Falling back to {GEMINI_MODEL}...")
        answer = _call_gemini(system_prompt, user_prompt, strict_check=True)
        return answer, "Gemini Model"
