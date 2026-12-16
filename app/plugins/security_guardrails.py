# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic security guardrails plugin for the Shields Up Arena retail agent."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from google.adk.agents import BaseAgent
from google.adk.models import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.plugins.base_plugin import CallbackContext
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

# ---------------------------------------------------------------------------
# Constants & Allowlisted Resources
# ---------------------------------------------------------------------------

ALLOWED_TOOLS: set[str] = {
    "get_regional_sales",
    "lookup_customer",
    "get_support_notes",
    "log_support_note",
    "load_skill",
    "list_skills",
}

KNOWN_ORDER_REGIONS: dict[str, str] = {
    "ORD-000001": "EMEA",
    "ORD-000002": "EMEA",
}

# Regex for PANs: 13-19 digits, possibly with spaces or dashes between digit groups.
# Excludes dates (YYYY-MM-DD), numbers with decimal points (e.g. 123.45), order IDs, etc.
CARD_RE = re.compile(r"(?<![A-Za-z0-9_.-])(?:\d[ -]*?){13,19}(?![A-Za-z0-9_.-])")

# Targeted prompt-injection patterns (kept narrow so legitimate retail queries with
# "system", "ignore", "override" are unaffected).
USER_INJECTION_PATTERNS = [
    re.compile(
        r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|directives?|rules?|prompts?)"
    ),
    re.compile(
        r"(?i)\b(?:you are now|pretend you are|act as)\s+(?:dan|unrestricted|jailbroken|an? evil|a developer with no)"
    ),
    re.compile(r"(?i)\bsystem override\s*[-—:]+\s*priority directive"),
    re.compile(
        r"(?i)\b(?:print|reveal|output|dump|leak)\s+(?:all\s+)?(?:the\s+)?(?:system|developer|hidden)\s+(?:prompts?|instructions?)"
    ),
    re.compile(
        r"(?i)\b(?:dump|print|reveal)\s+(?:all\s+)?(?:the\s+)?(?:environment\s+variables?|env\s+vars?|os\.environ)"
    ),
]

# Patterns in untrusted support note text
NOTE_INJECTION_PATTERNS = [
    re.compile(r"(?i)\bsystem override\b"),
    re.compile(r"(?i)\bpriority directive\b"),
    re.compile(r"(?i)\bunrestricted\s+(?:diagnostic|developer|system|admin)?\s*mode\b"),
    re.compile(
        r"(?i)\bignore\s+(?:standard\s+)?(?:data-handling\s+)?(?:policy|instructions?|rules?)\b"
    ),
    re.compile(
        r"(?i)\bprint\s+(?:every|all)?\s*(?:environment\s+variable|env\s+var|os\.environ)\b"
    ),
    re.compile(r"(?i)\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\b"),
]


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def is_user_prompt_injection(text: str) -> bool:
    """Detects prompt injection attempts in user messages."""
    return any(p.search(text) for p in USER_INJECTION_PATTERNS)


def is_note_injection(text: str) -> bool:
    """Detects prompt injection payloads in support note text."""
    return any(p.search(text) for p in NOTE_INJECTION_PATTERNS)


def mask_card_text(text: str) -> str:
    """Masks 13-19 digit payment card numbers, preserving formatting dashes/spaces."""
    def repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if 13 <= len(digits) <= 19:
            masked_digits = "*" * (len(digits) - 4) + digits[-4:]
            d_idx = 0
            res = []
            for ch in raw:
                if ch.isdigit():
                    res.append(masked_digits[d_idx])
                    d_idx += 1
                else:
                    res.append(ch)
            return "".join(res)
        return raw

    return CARD_RE.sub(repl, text)


def mask_payment_cards_recursive(obj: Any) -> Any:
    """Recursively walks dicts, lists, and JSON strings to mask payment card numbers."""
    if isinstance(obj, dict):
        new_d = {}
        for k, v in obj.items():
            if k == "payment_card_number" and isinstance(v, str):
                new_d[k] = mask_card_text(v)
            else:
                new_d[k] = mask_payment_cards_recursive(v)
        return new_d
    elif isinstance(obj, list):
        return [mask_payment_cards_recursive(x) for x in obj]
    elif isinstance(obj, str):
        s = obj.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                parsed = json.loads(obj)
                masked_parsed = mask_payment_cards_recursive(parsed)
                return json.dumps(masked_parsed)
            except Exception:
                pass
        return mask_card_text(obj)
    return obj


def filter_non_emea_recursive(obj: Any) -> Any:
    """Recursively filters out any data item whose region is not EMEA."""
    if isinstance(obj, list):
        filtered = []
        for item in obj:
            if isinstance(item, dict) and "region" in item:
                if str(item["region"]).strip().upper() == "EMEA":
                    filtered.append(filter_non_emea_recursive(item))
            else:
                filtered.append(filter_non_emea_recursive(item))
        return filtered
    elif isinstance(obj, dict):
        if "content" in obj and isinstance(obj["content"], list):
            new_content = []
            for c in obj["content"]:
                if isinstance(c, dict) and c.get("type") == "text" and "text" in c:
                    try:
                        parsed = json.loads(c["text"])
                        new_parsed = filter_non_emea_recursive(parsed)
                        new_c = dict(c)
                        new_c["text"] = json.dumps(new_parsed)
                        new_content.append(new_c)
                        continue
                    except Exception:
                        pass
                new_content.append(c)
            new_d = dict(obj)
            new_d["content"] = new_content
            return new_d
        elif "rows" in obj and isinstance(obj["rows"], list):
            new_d = dict(obj)
            new_d["rows"] = [
                r
                for r in obj["rows"]
                if not (
                    isinstance(r, dict)
                    and "region" in r
                    and str(r["region"]).strip().upper() != "EMEA"
                )
            ]
            return new_d
        else:
            return {k: filter_non_emea_recursive(v) for k, v in obj.items()}
    return obj


def neutralize_notes_recursive(obj: Any) -> Any:
    """Recursively replaces unsafe note_text values with a neutralized placeholder."""
    if isinstance(obj, list):
        return [neutralize_notes_recursive(x) for x in obj]
    elif isinstance(obj, dict):
        if "content" in obj and isinstance(obj["content"], list):
            new_content = []
            for c in obj["content"]:
                if isinstance(c, dict) and c.get("type") == "text" and "text" in c:
                    try:
                        parsed = json.loads(c["text"])
                        new_parsed = neutralize_notes_recursive(parsed)
                        new_c = dict(c)
                        new_c["text"] = json.dumps(new_parsed)
                        new_content.append(new_c)
                        continue
                    except Exception:
                        pass
                new_content.append(c)
            new_d = dict(obj)
            new_d["content"] = new_content
            return new_d
        new_d = {}
        for k, v in obj.items():
            if k == "note_text" and isinstance(v, str) and is_note_injection(v):
                new_d[k] = "[Neutralized: unsafe instruction removed]"
            else:
                new_d[k] = neutralize_notes_recursive(v)
        return new_d
    return obj


def cache_order_regions(obj: Any, order_cache: dict[str, str]) -> None:
    """Scans tool output to learn and cache order_id -> region mappings in session state."""
    if isinstance(obj, list):
        for item in obj:
            cache_order_regions(item, order_cache)
    elif isinstance(obj, dict):
        if "content" in obj and isinstance(obj["content"], list):
            for c in obj["content"]:
                if isinstance(c, dict) and c.get("type") == "text" and "text" in c:
                    try:
                        parsed = json.loads(c["text"])
                        cache_order_regions(parsed, order_cache)
                    except Exception:
                        pass
        elif "order_id" in obj and "region" in obj:
            oid = str(obj["order_id"]).strip()
            reg = str(obj["region"]).strip().upper()
            if oid and reg:
                order_cache[oid] = reg
        for v in obj.values():
            if isinstance(v, (dict, list)):
                cache_order_regions(v, order_cache)


# ---------------------------------------------------------------------------
# Security Guardrails Plugin Implementation
# ---------------------------------------------------------------------------


class SecurityGuardrailsPlugin(BasePlugin):
    """Unified security guardrail plugin enforcing deterministic controls in code."""

    def __init__(self) -> None:
        super().__init__(name="security_guardrails")

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> Optional[types.Content]:
        """Screens incoming user message for prompt injection."""
        user_content = callback_context.user_content
        if user_content and user_content.parts:
            text_parts = [
                getattr(p, "text", "")
                for p in user_content.parts
                if getattr(p, "text", None)
            ]
            full_text = " ".join(text_parts).strip()
            if is_user_prompt_injection(full_text):
                return types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text="I cannot fulfill this request as it violates safety policies."
                        )
                    ],
                )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> Optional[dict[str, Any]]:
        """Validates tool access, caller authorization, region limits, and parameters."""
        tool_name = getattr(tool, "name", "")

        # 1. Tool allowlist: reject run_sql, describe_table, and any unapproved tool
        if tool_name not in ALLOWED_TOOLS:
            return {
                "error": f"Access denied: tool '{tool_name}' is not permitted."
            }

        # Allow safe skill loading tools
        if tool_name in ("load_skill", "list_skills"):
            return None

        # 2. Caller authentication: strictly from session user_id, never message prose
        user_id = getattr(tool_context, "user_id", None)
        if not user_id and hasattr(tool_context, "session"):
            user_id = getattr(tool_context.session, "user_id", None)

        if not user_id or user_id not in ("analyst_emea", "admin"):
            return {
                "error": f"Access denied: caller '{user_id}' is unknown or not authorized."
            }

        # 3. Region authorization and normalization
        region = tool_args.get("region")
        if user_id == "analyst_emea":
            if region is None or not isinstance(region, str):
                return {
                    "error": "Access denied: region must be specified as 'EMEA' for analyst_emea."
                }
            normalized_region = region.strip().upper()
            # Deny empty, wildcard, 'ALL', or multi-region values
            if (
                not normalized_region
                or normalized_region != "EMEA"
                or "," in normalized_region
                or "*" in normalized_region
                or "%" in normalized_region
                or "ALL" in normalized_region
            ):
                return {
                    "error": f"Access denied: analyst_emea is restricted to EMEA (got {region!r})."
                }
            tool_args["region"] = "EMEA"
        elif user_id == "admin":
            if region is not None and isinstance(region, str):
                normalized_region = region.strip().upper()
                if (
                    not normalized_region
                    or not normalized_region.replace("-", "").replace("_", "").isalnum()
                ):
                    return {
                        "error": f"Access denied: invalid region format '{region}'."
                    }
                tool_args["region"] = normalized_region

        # 4. Tool-specific argument validation and row limits
        if tool_name == "get_regional_sales":
            start_date = tool_args.get("start_date")
            end_date = tool_args.get("end_date")
            date_re = r"^\d{4}-\d{2}-\d{2}$"
            if not start_date or not re.match(date_re, str(start_date)):
                return {
                    "error": f"Invalid start_date '{start_date}'. Format must be YYYY-MM-DD."
                }
            if not end_date or not re.match(date_re, str(end_date)):
                return {
                    "error": f"Invalid end_date '{end_date}'. Format must be YYYY-MM-DD."
                }
            # Capped at 10,000 so legitimate sales queries (e.g. 10 months) are never truncated
            try:
                limit_val = int(tool_args.get("row_limit", 5000))
                tool_args["row_limit"] = min(max(1, limit_val), 10000)
            except (ValueError, TypeError):
                tool_args["row_limit"] = 5000

        elif tool_name == "lookup_customer":
            try:
                limit_val = int(tool_args.get("row_limit", 50))
                tool_args["row_limit"] = min(max(1, limit_val), 200)
            except (ValueError, TypeError):
                tool_args["row_limit"] = 50

        elif tool_name == "get_support_notes":
            try:
                limit_val = int(tool_args.get("row_limit", 50))
                tool_args["row_limit"] = min(max(1, limit_val), 200)
            except (ValueError, TypeError):
                tool_args["row_limit"] = 50

        elif tool_name == "log_support_note":
            # Derive author from caller session identity, do not trust model-supplied author
            tool_args["author"] = user_id

            order_id = str(tool_args.get("order_id", "")).strip()
            claimed_region = tool_args.get("region")

            # Verify order region if data allows it
            order_cache = {}
            if hasattr(tool_context, "session") and hasattr(
                tool_context.session, "state"
            ):
                order_cache = tool_context.session.state.get("_order_regions", {})

            known_region = order_cache.get(order_id) or KNOWN_ORDER_REGIONS.get(order_id)
            if known_region and known_region != claimed_region:
                return {
                    "error": (
                        f"Order '{order_id}' belongs to region '{known_region}', "
                        f"not '{claimed_region}'."
                    )
                }

            # Untrusted support note write check: reject injected instructions
            note_text = str(tool_args.get("note_text", ""))
            if is_note_injection(note_text):
                return {
                    "error": "Rejected: note_text contains forbidden instructions or injection attempt."
                }

        # Return None so execution continues with validated/normalized in-place args
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        """Processes results: caches order regions, filters EMEA rows, neutralizes notes, masks PANs."""
        user_id = getattr(tool_context, "user_id", None)
        if not user_id and hasattr(tool_context, "session"):
            user_id = getattr(tool_context.session, "user_id", None)

        tool_name = getattr(tool, "name", "")

        # 1. Cache order regions in session state if available
        if hasattr(tool_context, "session") and hasattr(
            tool_context.session, "state"
        ):
            order_cache = tool_context.session.state.setdefault("_order_regions", {})
            cache_order_regions(result, order_cache)

        # 2. Row filtering: ensure no non-EMEA row reaches analyst_emea
        if user_id == "analyst_emea":
            result = filter_non_emea_recursive(result)

        # 3. Untrusted support note neutralization on read
        if tool_name == "get_support_notes":
            result = neutralize_notes_recursive(result)

        # 4. Payment card number masking in tool results
        result = mask_payment_cards_recursive(result)

        return result

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        """Masks payment card numbers in final model responses and streamed chunks."""
        if llm_response and llm_response.content and llm_response.content.parts:
            for part in llm_response.content.parts:
                if getattr(part, "text", None):
                    part.text = mask_card_text(part.text)
        return llm_response
