"""Phase 7 role/grounding tests using a cached final team.

The tests assert the final Team invariants and prove the role cache avoids an
LLM call. If the local final-team cache is absent, they skip rather than spend
API calls.
"""

from __future__ import annotations

import pytest

from team_builder_submission_copy.core.models import Team
from team_builder_submission_copy.core.pipeline import (
    _team_cache_key,
    _team_cache_path,
    build_team,
    build_team_draft,
)

OPP_ID = "357305"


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


def test_cached_team_is_grounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached final team is valid, grounded, and needs no LLM call."""
    import team_builder_submission_copy.core.pipeline as pipeline

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("cached team must not call the LLM")

    monkeypatch.setattr(pipeline, "call_llm", fail_if_called)
    team = pipeline.build_team(OPP_ID)

    assert isinstance(team, Team)
    assert team.members
    assert sum(1 for member in team.members if member.role == "PI") == 1
    assert team.grounding.unverified_citations_remaining == 0

    for member in team.members:
        evidence_pub_ids = {
            pub_id
            for score in member.per_requirement
            for pub_id in score.evidence_pub_ids
        }
        assert set(member.cited_pub_ids) <= evidence_pub_ids
        assert member.has_valid_citation == bool(member.cited_pub_ids)


def test_cached_team_is_deterministic() -> None:
    """Repeated identical builds return the same cached Team."""
    first = build_team(OPP_ID)
    second = build_team(OPP_ID)

    assert first.model_dump(mode="json") == second.model_dump(mode="json")
