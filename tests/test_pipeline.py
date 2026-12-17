"""Phase 6 integration tests.

These tests use the real Phase 4 Chroma index and the cached Phase 5
requirements/queries for one opportunity. They are deliberately LLM-free: if
the local artifacts are absent the tests skip rather than spend API calls.
"""

from __future__ import annotations

import pytest

from team_builder_submission_copy.core.config import get_settings
from team_builder_submission_copy.core.faculty import faculty_metrics
from team_builder_submission_copy.core.models import TeamConstraints
from team_builder_submission_copy.core.pipeline import build_team_draft

OPP_ID = "357305"


def _fixtures_ready() -> bool:
    """Return True when the cached language artifacts and index exist."""
    settings = get_settings()
    return (
        (settings.cache_dir / "requirements" / f"{OPP_ID}.json").exists()
        and (settings.cache_dir / "queries" / f"{OPP_ID}.json").exists()
        and (settings.chroma_dir / "chroma.sqlite3").exists()
    )


pytestmark = pytest.mark.skipif(
    not _fixtures_ready(),
    reason=(
        "Phase 4 index and Phase 5 caches for opportunity "
        f"{OPP_ID} are required"
    ),
)


def test_build_team_draft_is_deterministic() -> None:
    """The same opportunity and constraints must produce the same draft."""
    first = build_team_draft(OPP_ID)
    second = build_team_draft(OPP_ID)

    assert first.members
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_excluded_ids_never_appear() -> None:
    """A faculty id in exclude_ids must never be selected."""
    baseline = build_team_draft(OPP_ID)
    assert baseline.members

    excluded = baseline.members[0].faculty_id
    draft = build_team_draft(
        OPP_ID, TeamConstraints(exclude_ids=[excluded])
    )

    assert excluded not in {
        member.faculty_id for member in draft.members
    }


def test_required_ids_always_appear() -> None:
    """A valid faculty id in require_ids must always be selected."""
    baseline = build_team_draft(OPP_ID)
    baseline_ids = {member.faculty_id for member in baseline.members}

    metrics = faculty_metrics()
    candidates = [
        str(faculty_id)
        for faculty_id in metrics["faculty_id"]
        if str(faculty_id) not in baseline_ids
    ]
    assert candidates
    required = candidates[0]

    draft = build_team_draft(
        OPP_ID, TeamConstraints(require_ids=[required])
    )

    assert required in {member.faculty_id for member in draft.members}


def test_each_member_covers_only_selected_requirement() -> None:
    """Strict coverage: one selected requirement counts per member."""
    draft = build_team_draft(OPP_ID)

    for member in draft.members:
        if member.selected_for_req_id is None:
            assert member.covered_req_ids == []
        else:
            assert member.covered_req_ids == [member.selected_for_req_id]


def test_build_team_draft_makes_no_llm_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 6 must never reach the LLM wrapper."""
    import team_builder_submission_copy.core.pipeline as pipeline

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("Phase 6 must not call the LLM")

    monkeypatch.setattr(pipeline, "call_llm", fail_if_called)
    draft = pipeline.build_team_draft(OPP_ID)

    assert draft.members
