"""Phase 8 chat routing and name-resolution tests.

LLM calls are monkeypatched so these tests verify the fixed workflow, code-side
name resolution, constraint merging, and short-circuiting without spending API
calls. The Team fixture uses the cached final team.
"""

from __future__ import annotations

import pytest

import team_builder_submission_copy.core.chat as chat_module
from team_builder_submission_copy.core.models import (
    ChatClassification,
    CriticVerdict,
    GroundedChatAnswer,
    Requirement,
    TeamChangeRequest,
    TeamConstraints,
)
from team_builder_submission_copy.core.pipeline import (
    _team_cache_key,
    _team_cache_path,
    build_team,
    build_team_draft,
)

OPP_ID = "357305"
HANLON_ID = "35445431900"
BREM_ID = "56671185100"


def _team_cache_ready() -> bool:
    """Return True when the final-team cache for the test inputs exists."""
    try:
        draft = build_team_draft(OPP_ID)
        cache_key = _team_cache_key(draft, draft.requirements)
        return _team_cache_path(cache_key).exists()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _team_cache_ready(),
    reason=(
        "cached final team for opportunity "
        f"{OPP_ID} is required (run the full pipeline first)"
    ),
)


@pytest.fixture(scope="module")
def team():
    """The cached final Team used by routing tests."""
    return build_team(OPP_ID)


def test_resolve_names_and_merge_constraints() -> None:
    """Names resolve in code and new extra requirements get X ids."""
    request = TeamChangeRequest(
        exclude_names=["Hanlon, Alexandra L."],
        require_names=["Brem, Meagan J."],
        extra_requirements=[
            Requirement(
                req_id="X1",
                short_name="Mind-body fidelity",
                description="Fidelity monitoring for mind-body delivery",
                type="methodology",
            )
        ],
    )
    change = chat_module.resolve_team_change(request)

    assert change.exclude_ids == [HANLON_ID]
    assert change.require_ids == [BREM_ID]
    assert not change.has_issues

    merged = chat_module.merge_constraints(
        TeamConstraints(), change
    )
    assert merged.exclude_ids == [HANLON_ID]
    assert merged.require_ids == [BREM_ID]
    assert merged.extra_requirements[0].req_id == "X1"


def test_ambiguous_surname_needs_clarification() -> None:
    """A surname shared by several faculty members is not guessed."""
    change = chat_module.resolve_team_change(
        TeamChangeRequest(require_names=["Cheng"])
    )

    assert change.ambiguous_names
    assert not change.require_ids


def test_approved_change_routes_to_rebuild(
    team, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An approved change resolves names and rebuilds under the chat cap."""
    monkeypatch.setattr(
        chat_module,
        "classify_message",
        lambda message: ChatClassification(intent="change_team"),
    )
    monkeypatch.setattr(
        chat_module,
        "critique_change",
        lambda current_team, message: CriticVerdict(
            approved=True, reasoning="Relevant replacement."
        ),
    )
    monkeypatch.setattr(
        chat_module,
        "parse_team_change",
        lambda current_team, message: TeamChangeRequest(
            exclude_names=["Hanlon, Alexandra L."],
            require_names=["Brem, Meagan J."],
        ),
    )

    captured: dict[str, object] = {}

    def fake_build(opp_id, constraints, force=False, reset_budget=True):
        captured["opp_id"] = opp_id
        captured["constraints"] = constraints
        captured["reset_budget"] = reset_budget
        return team

    monkeypatch.setattr(chat_module, "build_team", fake_build)

    result = chat_module.handle_chat_turn(
        team, "Replace Hanlon with Brem"
    )

    assert result.team is team
    assert result.change is not None
    assert result.change.exclude_ids == [HANLON_ID]
    assert result.change.require_ids == [BREM_ID]
    assert captured["reset_budget"] is False
    merged = captured["constraints"]
    assert merged.exclude_ids == [HANLON_ID]
    assert merged.require_ids == [BREM_ID]
    assert "Change approved" in result.assistant_message


def test_question_routes_to_answer(
    team, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question goes straight to the grounded answer path."""
    monkeypatch.setattr(
        chat_module,
        "classify_message",
        lambda message: ChatClassification(intent="question"),
    )
    answer = GroundedChatAnswer(
        answer="Hanlon is the PI.",
        cited_pub_ids=["2-s2.0-85048337943"],
        removed_pub_ids=[],
        insufficient_evidence=False,
    )
    monkeypatch.setattr(
        chat_module, "answer_question", lambda current_team, message: answer
    )

    result = chat_module.handle_chat_turn(
        team, "Why is Hanlon on the team?"
    )

    assert result.intent == "question"
    assert result.answer == answer
    assert result.team is None


def test_critic_rejection_short_circuits(
    team, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected change never reaches parsing or rebuilding."""
    monkeypatch.setattr(
        chat_module,
        "classify_message",
        lambda message: ChatClassification(intent="change_team"),
    )
    monkeypatch.setattr(
        chat_module,
        "critique_change",
        lambda current_team, message: CriticVerdict(
            approved=False, reasoning="Out of scope."
        ),
    )

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("rejected change must not be parsed or built")

    monkeypatch.setattr(chat_module, "parse_team_change", fail)
    monkeypatch.setattr(chat_module, "build_team", fail)

    result = chat_module.handle_chat_turn(
        team, "Replace everyone with chemists"
    )

    assert result.team is None
    assert "rejected" in result.assistant_message.lower()


def test_ambiguous_name_requests_clarification(
    team, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ambiguous resolved name produces candidates, not a rebuild."""
    monkeypatch.setattr(
        chat_module,
        "classify_message",
        lambda message: ChatClassification(intent="change_team"),
    )
    monkeypatch.setattr(
        chat_module,
        "critique_change",
        lambda current_team, message: CriticVerdict(
            approved=True, reasoning="Potential relevant addition."
        ),
    )
    monkeypatch.setattr(
        chat_module,
        "parse_team_change",
        lambda current_team, message: TeamChangeRequest(
            require_names=["Cheng"]
        ),
    )

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("ambiguous change must not rebuild")

    monkeypatch.setattr(chat_module, "build_team", fail)

    result = chat_module.handle_chat_turn(team, "Add Cheng")

    assert result.clarification is True
    assert result.change is not None
    assert result.change.ambiguous_names
    assert "Ambiguous" in result.assistant_message
