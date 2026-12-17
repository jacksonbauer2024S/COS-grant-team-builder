"""Chatbot routing, isolated critic, structured changes, and grounded Q&A.

The chat is deliberately not an autonomous tool-using agent. Each turn makes a
small, fixed sequence of LLM calls:

1. classify the message as a team-change request or a team question;
2. for a change, ask an isolated critic (no chat history) to approve/reject;
3. if approved, parse the request into names/requirements;
4. resolve faculty names to ids in code, merge constraints, and rebuild the team.

Question answers use only the current team's verified evidence and metrics.
Every LLM result is Pydantic-validated by ``core.llm`` and cached by the exact
prompt so repeated identical turns do not spend another call.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from team_builder_submission_copy.core.config import get_settings
from team_builder_submission_copy.core.faculty import load_faculty, load_publications
from team_builder_submission_copy.core.llm import LLMError, call_llm, calls_used, reset_call_counter
from team_builder_submission_copy.core.models import (
    ChatAnswer,
    ChatClassification,
    CriticVerdict,
    GroundedChatAnswer,
    Requirement,
    Team,
    TeamChange,
    TeamChangeRequest,
    TeamConstraints,
)
from team_builder_submission_copy.core.pipeline import build_team

MAX_CHAT_EVIDENCE_PUBS_PER_MEMBER = 8
MAX_CHAT_ABSTRACT_CHARS = 900

CLASSIFIER_SYSTEM_PROMPT = """\
Classify one user message about a research team as exactly one intent:

- change_team: the user wants to add, remove, replace, or otherwise modify a
  team member, or add/change the team's requirements or scope.
- question: the user is asking about the current team, why a member is on it,
  their evidence, metrics, coverage, roles, or rationale.

Return only the requested JSON intent.
"""

CRITIC_SYSTEM_PROMPT = """\
You are an isolated critic for a research-team builder. You do not see the chat
history. Judge the requested change against the solicitation requirements and
the current team. Approve only if the change is consistent with the stated
scope and would plausibly preserve or improve the team's ability to cover the
requirements. Reject if it removes essential expertise without justification,
adds unrelated scope, conflicts with the requirements, or is too ambiguous to
evaluate. Do not simply agree with the user. Return approved and concise
reasoning.
"""

PARSER_SYSTEM_PROMPT = """\
Convert the user's requested team change into structured data. Do not invent
faculty names. If the user names a person, copy that name into exclude_names or
require_names. For a replacement, put the outgoing person in exclude_names and
the incoming person in require_names. If the user asks for a capability or
expertise rather than a named person, add an extra requirement instead. Use
req_id X1, X2, ... for extra requirements. Leave lists empty when the user did
not request that kind of change.
"""

QA_SYSTEM_PROMPT = """\
You answer questions about the current research team using only the team
evidence and metrics in the user message. Do not use outside knowledge and do
not invent facts or publications. When you make a claim about a member's
research, cite the supporting pub_id from that member's evidence. If the
evidence does not answer the question, set insufficient_evidence to true and
say so clearly. Keep the answer concise and specific.
"""


class ChatError(RuntimeError):
    """Raised when a chat turn cannot be completed safely."""


@dataclass(frozen=True)
class ChatTurnResult:
    """Structured result the Streamlit page renders after one chat turn."""

    intent: str
    assistant_message: str
    team: Team | None = None
    constraints: TeamConstraints | None = None
    critic_verdict: CriticVerdict | None = None
    change: TeamChange | None = None
    answer: GroundedChatAnswer | None = None
    clarification: bool = False
    llm_calls_used: int = 0


def _cache_path(cache_key: str) -> Path:
    """Path of a cached validated chat LLM response."""
    return get_settings().cache_dir / "chat" / f"{cache_key}.json"


def _read_json(path: Path) -> dict[str, Any]:
    """Read a chat cache file with a clear error on corruption."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ChatError(
            f"could not read chat cache {path}: {exc}. Delete it and retry."
        ) from exc


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a chat cache file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except OSError as exc:
        raise ChatError(f"could not write chat cache {path}: {exc}") from exc


def _cached_llm_call(
    prompt: str,
    system: str,
    schema: type[Any],
    purpose: str,
) -> Any:
    """Call the validated LLM wrapper, reusing the exact cached response."""
    settings = get_settings()
    key_payload = {
        "purpose": purpose,
        "system": system,
        "prompt": prompt,
        "llm_model": settings.vt_arc_model,
    }
    cache_key = hashlib.sha256(
        json.dumps(
            key_payload, ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
    ).hexdigest()
    path = _cache_path(cache_key)

    if path.exists():
        cached = _read_json(path)
        try:
            return schema.model_validate(cached["response"])
        except Exception as exc:
            raise ChatError(
                f"cached chat response at {path} is invalid: {exc}. "
                "Delete it and retry."
            ) from exc

    try:
        result = call_llm(
            prompt=prompt,
            system=system,
            schema=schema,
            purpose=purpose,
        )
    except LLMError as exc:
        raise ChatError(f"chat LLM call failed ({purpose}): {exc}") from exc

    _write_json(
        path,
        {
            "cache_key": cache_key,
            "purpose": purpose,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "llm_model": settings.vt_arc_model,
            "response": result.model_dump(mode="json"),
        },
    )
    return result


def _format_requirements(
    requirements: list[Requirement], covered: set[str]
) -> str:
    """Format requirements and binary coverage for critic/parser prompts."""
    lines: list[str] = []
    for requirement in requirements:
        status = "covered" if requirement.req_id in covered else "uncovered"
        lines.append(
            f"{requirement.req_id} | {requirement.short_name} | "
            f"{requirement.type} | {status}"
        )
        lines.append(requirement.description)
        lines.append("")
    return "\n".join(lines).strip()


def _format_team(team: Team) -> str:
    """Format the current team roster for critic/parser prompts."""
    lines = [
        f"- {member.name} ({member.department}) | role={member.role} | "
        f"selected_for={member.selected_for_req_id or 'none'} | "
        f"overall={member.overall_score:.3f}"
        for member in team.members
    ]
    return "\n".join(lines) or "(no members)"


def _covered_requirement_ids(team: Team) -> set[str]:
    """Return the strict coverage set from the selected requirement fields."""
    covered: set[str] = set()
    for member in team.members:
        covered.update(member.covered_req_ids)
    return covered


def _collect_chat_evidence(
    team: Team, publications_by_id: dict[str, Any]
) -> dict[str, list[str]]:
    """Build the exact bounded evidence packet used for questions.

    Role citations come first, then the member's per-requirement evidence.
    Only publications present in the source DataFrame are included.
    """
    evidence_by_member: dict[str, list[str]] = {}
    for member in team.members:
        ordered: list[str] = []
        ordered.extend(member.cited_pub_ids)
        for score in member.per_requirement:
            ordered.extend(score.evidence_pub_ids)

        unique: list[str] = []
        seen: set[str] = set()
        for pub_id in ordered:
            if pub_id in seen or pub_id not in publications_by_id:
                continue
            seen.add(pub_id)
            unique.append(pub_id)
            if len(unique) >= MAX_CHAT_EVIDENCE_PUBS_PER_MEMBER:
                break
        evidence_by_member[member.faculty_id] = unique
    return evidence_by_member


def _build_question_prompt(
    team: Team,
    message: str,
    evidence_by_member: dict[str, list[str]],
    publications_by_id: dict[str, Any],
) -> str:
    """Build a question prompt from team roles, metrics, and bounded evidence."""
    covered = _covered_requirement_ids(team)
    lines = [
        "Team requirements and coverage:",
        _format_requirements(team.requirements, covered),
        "",
        "Current team:",
    ]

    for member in team.members:
        lines.append(
            f"\nMember: {member.name} ({member.department}) | "
            f"role={member.role} | "
            f"selected_for={member.selected_for_req_id or 'none'}"
        )
        lines.append(
            "Metrics: "
            f"total_pubs={member.total_pubs}, "
            f"recent_pubs={member.recent_pubs}, "
            f"total_citations={member.total_citations}, "
            f"h_index={member.h_index if member.h_index is not None else 'not found'}, "
            f"h5_index={member.h5_index if member.h5_index is not None else 'not found'}, "
            f"mean_prestige="
            f"{member.mean_prestige if member.mean_prestige is not None else 'not found'}"
        )
        lines.append(f"Role justification: {member.justification}")
        lines.append("Evidence publications:")
        for pub_id in evidence_by_member.get(member.faculty_id, []):
            row = publications_by_id.get(pub_id)
            if row is None:
                continue
            abstract = _truncate_text(
                _text_or_empty(row.abstract), MAX_CHAT_ABSTRACT_CHARS
            )
            lines.append(
                f"- {pub_id} | {_text_or_empty(row.year)} | "
                f"{_text_or_empty(row.journal)} | "
                f"{_text_or_empty(row.title)}"
            )
            lines.append(f"  Abstract: {abstract}")

    if team.uncovered_reqs:
        names = {req.req_id: req.short_name for req in team.requirements}
        lines.append("\nUncovered requirements:")
        for req_id in team.uncovered_reqs:
            lines.append(f"- {req_id} ({names[req_id]})")

    lines.append("\nUser question:")
    lines.append(message.strip())
    lines.append(
        "\nAnswer only from the team evidence and metrics above. Cite pub_ids "
        "from the evidence. If the evidence does not answer, set "
        "insufficient_evidence=true and say so."
    )
    return "\n".join(lines)


def _truncate_text(text: str, limit: int) -> str:
    """Bound a source abstract and mark truncation explicitly."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "not found"
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + f"\n[truncated at {limit} characters]"


def _text_or_empty(value: Any) -> str:
    """Convert a pandas scalar to stripped text, with NA becoming empty."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def classify_message(message: str) -> ChatClassification:
    """Classify one user message as change_team or question."""
    prompt = f"User message:\n{message.strip()}"
    result = _cached_llm_call(
        prompt,
        CLASSIFIER_SYSTEM_PROMPT,
        ChatClassification,
        "classify_message",
    )
    if not isinstance(result, ChatClassification):
        raise ChatError(
            f"classifier returned {type(result).__name__}, expected ChatClassification"
        )
    return result


def critique_change(team: Team, message: str) -> CriticVerdict:
    """Ask the isolated critic to approve or reject a requested change."""
    covered = _covered_requirement_ids(team)
    prompt = (
        "Solicitation requirements and current coverage:\n"
        f"{_format_requirements(team.requirements, covered)}\n\n"
        "Current team:\n"
        f"{_format_team(team)}\n\n"
        "Requested change:\n"
        f"{message.strip()}\n\n"
        "Should this change be approved?"
    )
    result = _cached_llm_call(
        prompt,
        CRITIC_SYSTEM_PROMPT,
        CriticVerdict,
        f"critique_change:{team.opp_id}",
    )
    if not isinstance(result, CriticVerdict):
        raise ChatError(
            f"critic returned {type(result).__name__}, expected CriticVerdict"
        )
    return result


def parse_team_change(team: Team, message: str) -> TeamChangeRequest:
    """Parse an approved change into names and extra requirements."""
    covered = _covered_requirement_ids(team)
    prompt = (
        "Current team:\n"
        f"{_format_team(team)}\n\n"
        "Requirements and coverage:\n"
        f"{_format_requirements(team.requirements, covered)}\n\n"
        "Requested change:\n"
        f"{message.strip()}\n\n"
        "Convert the request into exclude_names, require_names, and any extra "
        "requirements. If the user asks for a capability rather than a named "
        "person, use an extra requirement with req_id X1, X2, ..."
    )
    result = _cached_llm_call(
        prompt,
        PARSER_SYSTEM_PROMPT,
        TeamChangeRequest,
        f"parse_team_change:{team.opp_id}",
    )
    if not isinstance(result, TeamChangeRequest):
        raise ChatError(
            f"parser returned {type(result).__name__}, expected TeamChangeRequest"
        )
    return result


def _name_tokens(value: Any) -> list[str]:
    """Normalize a person's name into informative lowercase tokens."""
    # Drop parenthetical context such as "(35445431900, Statistics)" that a
    # model may copy from a display string.
    text = re.sub(r"\([^)]*\)", " ", str(value))
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    titles = {"dr", "prof", "professor", "doctor", "mr", "mrs", "ms"}
    return [
        token
        for token in text.split()
        if len(token) > 1 and token not in titles
    ]


def resolve_team_change(
    request: TeamChangeRequest,
    faculty: pd.DataFrame | None = None,
) -> TeamChange:
    """Resolve requested names to faculty ids, reporting ambiguity explicitly.

    Exact faculty/scopus ids win. Otherwise a query matches a roster member if
    all of its informative tokens appear in that member's name tokens. One match
    resolves; multiple matches are ambiguous; no match is unresolved.
    """
    if faculty is None:
        try:
            faculty = load_faculty()
        except Exception as exc:
            raise ChatError(f"could not load the faculty roster: {exc}") from exc

    records = faculty.to_dict("records")
    for record in records:
        record["_tokens"] = set(_name_tokens(record["name"]))

    id_set = {str(record["faculty_id"]) for record in records}
    id_to_display = {
        str(record["faculty_id"]): (
            f"{record['name']} ({record['faculty_id']}, "
            f"{record['department']})"
        )
        for record in records
    }

    def match_name(name: str) -> list[str]:
        raw = str(name).strip()
        if not raw:
            return []
        if raw in id_set:
            return [raw]

        scopus_matches = [
            str(record["faculty_id"])
            for record in records
            if str(record["scopus_id"]) == raw
        ]
        if scopus_matches:
            return scopus_matches

        query_tokens = set(_name_tokens(raw))
        if not query_tokens:
            return []
        return [
            str(record["faculty_id"])
            for record in records
            if query_tokens <= record["_tokens"]
        ]

    exclude_ids: set[str] = set()
    require_ids: set[str] = set()
    unresolved: list[str] = []
    ambiguous: dict[str, list[str]] = {}
    conflicting: list[str] = []

    exclude_names = [str(name).strip() for name in request.exclude_names]
    require_names = [str(name).strip() for name in request.require_names]
    both = {
        name.casefold()
        for name in exclude_names
        if name.casefold() in {item.casefold() for item in require_names}
    }
    for name in sorted(both):
        conflicting.append(name)

    def resolve_side(names: list[str], target: set[str]) -> None:
        for name in names:
            if name.casefold() in both:
                continue
            candidates = match_name(name)
            if len(candidates) == 1:
                target.add(candidates[0])
            elif len(candidates) > 1:
                ambiguous[name] = [
                    id_to_display.get(candidate, candidate)
                    for candidate in sorted(candidates)
                ]
            else:
                unresolved.append(name)

    resolve_side(exclude_names, exclude_ids)
    resolve_side(require_names, require_ids)

    # Two different names can resolve to the same id on opposite sides.
    overlap = exclude_ids & require_ids
    if overlap:
        for faculty_id in sorted(overlap):
            conflicting.append(id_to_display.get(faculty_id, faculty_id))
        exclude_ids -= overlap
        require_ids -= overlap

    return TeamChange(
        exclude_ids=sorted(exclude_ids),
        require_ids=sorted(require_ids),
        extra_requirements=list(request.extra_requirements),
        unresolved_names=sorted(set(unresolved)),
        ambiguous_names=ambiguous,
        conflicting_names=sorted(set(conflicting)),
    )


def merge_constraints(
    current: TeamConstraints, change: TeamChange
) -> TeamConstraints:
    """Merge an approved change into constraints, with explicit overrides.

    A newly required person is removed from the prior exclude set, and a newly
    excluded person is removed from the prior require set. New extra
    requirements receive fresh X1, X2, ... ids so repeated chat turns cannot
    collide with existing adjustment requirements.
    """
    if change.has_issues:
        raise ChatError(
            "cannot merge a change that still has unresolved or ambiguous names"
        )

    change_exclude = set(change.exclude_ids)
    change_require = set(change.require_ids)
    if change_exclude & change_require:
        raise ChatError("the change both excludes and requires the same person")

    exclude_ids = set(current.exclude_ids)
    require_ids = set(current.require_ids)

    exclude_ids |= change_exclude
    require_ids |= change_require
    # Explicit user intent wins over a prior opposite constraint.
    exclude_ids -= change_require
    require_ids -= change_exclude

    extra_requirements = list(current.extra_requirements)
    used_req_ids = {
        requirement.req_id for requirement in extra_requirements
    }
    for requirement in change.extra_requirements:
        index = 1
        while f"X{index}" in used_req_ids:
            index += 1
        new_id = f"X{index}"
        used_req_ids.add(new_id)
        extra_requirements.append(
            requirement.model_copy(update={"req_id": new_id})
        )

    return TeamConstraints(
        exclude_ids=sorted(exclude_ids),
        require_ids=sorted(require_ids),
        extra_requirements=extra_requirements,
    )


def answer_question(team: Team, message: str) -> GroundedChatAnswer:
    """Answer a team question from the team's evidence and verify citations."""
    try:
        publications = load_publications()
    except Exception as exc:
        raise ChatError(
            f"could not load publications for the team answer: {exc}"
        ) from exc

    publications_by_id = {
        str(row.pub_id): row for row in publications.itertuples(index=False)
    }
    evidence_by_member = _collect_chat_evidence(
        team, publications_by_id
    )
    allowed_pub_ids = {
        pub_id
        for pub_ids in evidence_by_member.values()
        for pub_id in pub_ids
    }

    prompt = _build_question_prompt(
        team, message, evidence_by_member, publications_by_id
    )
    result = _cached_llm_call(
        prompt,
        QA_SYSTEM_PROMPT,
        ChatAnswer,
        f"answer_team_question:{team.opp_id}",
    )
    if not isinstance(result, ChatAnswer):
        raise ChatError(
            f"Q&A returned {type(result).__name__}, expected ChatAnswer"
        )

    cited: list[str] = []
    removed: list[str] = []
    for pub_id in result.cited_pub_ids:
        if pub_id in allowed_pub_ids:
            if pub_id not in cited:
                cited.append(pub_id)
        else:
            if pub_id not in removed:
                removed.append(pub_id)

    return GroundedChatAnswer(
        answer=result.answer,
        cited_pub_ids=cited,
        removed_pub_ids=removed,
        insufficient_evidence=result.insufficient_evidence,
    )


def _clarification_message(change: TeamChange) -> str:
    """Explain unresolved/ambiguous names so the user can be more specific."""
    lines = ["I need a clearer change before I can rebuild the team."]
    if change.unresolved_names:
        lines.append(
            "Unresolved names: " + ", ".join(change.unresolved_names)
        )
    for name, candidates in change.ambiguous_names.items():
        lines.append(f"Ambiguous name {name!r}:")
        for candidate in candidates:
            lines.append(f"  - {candidate}")
    if change.conflicting_names:
        lines.append(
            "Conflicting names: " + ", ".join(change.conflicting_names)
        )
    if (
        not change.exclude_ids
        and not change.require_ids
        and not change.extra_requirements
    ):
        lines.append(
            "I could not identify a member to add/remove or a requirement to add."
        )
    lines.append(
        "Please name the faculty member(s) explicitly, for example: "
        "'Exclude Hanlon, Alexandra L. and require Brem, Meagan J.'"
    )
    return "\n".join(lines)


def handle_chat_turn(team: Team, message: str) -> ChatTurnResult:
    """Process one chat turn under the per-turn LLM cap.

    The rebuild is called with ``reset_budget=False`` so role-assignment calls
    count against the same chat-turn ceiling as classification, criticism, and
    parsing.
    """
    message = message.strip()
    if not message:
        raise ChatError("message must be non-empty")

    settings = get_settings()
    reset_call_counter(settings.max_llm_calls_per_chat_turn)

    classification = classify_message(message)

    if classification.intent == "question":
        answer = answer_question(team, message)
        return ChatTurnResult(
            intent="question",
            assistant_message=answer.answer,
            answer=answer,
            llm_calls_used=calls_used(),
        )

    verdict = critique_change(team, message)
    if not verdict.approved:
        return ChatTurnResult(
            intent="change_team",
            assistant_message=f"Change rejected. {verdict.reasoning}",
            critic_verdict=verdict,
            llm_calls_used=calls_used(),
        )

    request = parse_team_change(team, message)
    change = resolve_team_change(request)

    if change.has_issues or (
        not change.exclude_ids
        and not change.require_ids
        and not change.extra_requirements
    ):
        return ChatTurnResult(
            intent="change_team",
            assistant_message=_clarification_message(change),
            critic_verdict=verdict,
            change=change,
            clarification=True,
            llm_calls_used=calls_used(),
        )

    try:
        merged_constraints = merge_constraints(team.constraints, change)
    except Exception as exc:
        raise ChatError(f"could not merge the approved change: {exc}") from exc

    try:
        new_team = build_team(
            team.opp_id,
            merged_constraints,
            reset_budget=False,
        )
    except Exception as exc:
        raise ChatError(f"team rebuild failed: {exc}") from exc

    try:
        faculty = load_faculty()
        name_by_id = {
            str(row.faculty_id): str(row.name)
            for row in faculty.itertuples(index=False)
        }
    except Exception as exc:
        raise ChatError(f"could not load faculty names for the summary: {exc}") from exc

    summary_parts: list[str] = []
    if change.exclude_ids:
        summary_parts.append(
            "removed "
            + ", ".join(
                name_by_id.get(faculty_id, faculty_id)
                for faculty_id in change.exclude_ids
            )
        )
    if change.require_ids:
        summary_parts.append(
            "added "
            + ", ".join(
                name_by_id.get(faculty_id, faculty_id)
                for faculty_id in change.require_ids
            )
        )
    if change.extra_requirements:
        summary_parts.append(
            "added requirement(s) "
            + ", ".join(
                requirement.short_name
                for requirement in change.extra_requirements
            )
        )

    summary = "; ".join(summary_parts) if summary_parts else "team updated"
    assistant_message = (
        f"Change approved. {verdict.reasoning}\n\n"
        f"Team updated: {summary}."
    )

    return ChatTurnResult(
        intent="change_team",
        assistant_message=assistant_message,
        team=new_team,
        constraints=merged_constraints,
        critic_verdict=verdict,
        change=change,
        llm_calls_used=calls_used(),
    )
