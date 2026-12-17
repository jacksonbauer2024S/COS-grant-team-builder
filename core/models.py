"""Pydantic schemas shared by the application.

Phase 1 defines the Grants.gov models from the fields observed in real
``search2`` and ``fetchOpportunity`` responses. Later phases add faculty,
requirement, and team schemas here.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


def _validate_justification_text(value: str) -> str:
    """Check the role justification is a short, multi-sentence explanation.

    A simple sentence-boundary count is deliberate: it is deterministic and
    catches one-line or runaway outputs without trying to do NLP. The LLM is
    instructed to write 2-4 sentences; a violation triggers a bounded retry.
    """
    text = value.strip()
    if not text:
        raise ValueError("justification must be non-empty")
    sentence_count = len(re.findall(r"[.!?](?:\s|$)", text))
    if sentence_count < 2 or sentence_count > 4:
        raise ValueError(
            "justification must contain 2 to 4 sentences, "
            f"got {sentence_count}"
        )
    return text


class LLMSanityCheck(BaseModel):
    """Minimal schema for the Phase 0 LLM connectivity test."""

    # Reject extra keys so the check also exercises strict validation.
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, description="Short confirmation text.")
    confident: bool = Field(description="Whether the model is confident it followed the format.")


class SolicitationSummary(BaseModel):
    """One open opportunity as returned by grants.gov ``search2``.

    ``search2`` hits contain only summary fields. Award amounts and the full
    description require a separate ``fetchOpportunity`` call.
    """

    model_config = ConfigDict(extra="forbid")

    opp_id: str = Field(min_length=1, description="Numeric opportunity id as a string.")
    number: str = Field(min_length=1, description="Agency opportunity number.")
    title: str = Field(min_length=1)
    agency_code: str = Field(min_length=1)
    agency: str = Field(min_length=1)
    open_date: date | None = None
    close_date: date | None = None
    status: str = Field(min_length=1, description="``forecasted`` or ``posted``.")
    doc_type: str = Field(min_length=1, description="``forecast`` or ``synopsis``.")
    cfda_list: list[str] = Field(default_factory=list)

    @property
    def detail_link(self) -> str:
        """Human-readable grants.gov detail page for this opportunity."""
        return f"https://www.grants.gov/search-results-detail/{self.opp_id}"


class ArchivedSolicitation(SolicitationSummary):
    """A previously open opportunity that is no longer in the open set."""

    archived_at: datetime


class SolicitationStore(BaseModel):
    """Contents of ``data/solicitations.json``."""

    model_config = ConfigDict(extra="forbid")

    refreshed_at: datetime
    opp_statuses: str = Field(min_length=1)
    count: int = Field(ge=0)
    solicitations: list[SolicitationSummary]

    @model_validator(mode="after")
    def _count_matches_list(self) -> "SolicitationStore":
        # The stored count is a convenience for the UI; reject files where it
        # has drifted from the actual list instead of silently trusting it.
        if self.count != len(self.solicitations):
            raise ValueError(
                f"count ({self.count}) does not match the number of "
                f"solicitations ({len(self.solicitations)})"
            )
        return self


class ArchiveStore(BaseModel):
    """Contents of ``data/archive.json``. Records are never removed."""

    model_config = ConfigDict(extra="forbid")

    archived: list[ArchivedSolicitation] = Field(default_factory=list)


class SolicitationDetail(BaseModel):
    """Normalized ``fetchOpportunity`` detail plus the untouched raw payload.

    The raw payload is retained so later phases can cite or re-parse fields
    without another network call. The normalized fields are derived only from
    keys observed in real forecast and synopsis responses.
    """

    model_config = ConfigDict(extra="forbid")

    opp_id: str = Field(min_length=1)
    number: str = Field(min_length=1)
    title: str = Field(min_length=1)
    agency_code: str = Field(min_length=1)
    agency_name: str = Field(min_length=1)
    top_agency_code: str | None = None
    top_agency_name: str | None = None
    doc_type: str = Field(min_length=1)
    status: str = Field(min_length=1)
    category: str | None = None

    # Dates are normalized to ``date`` for deterministic filtering/sorting.
    posting_date: date | None = None
    response_date: date | None = None
    archive_date: date | None = None

    # Amounts are optional: synopsis records often omit them and some
    # opportunities literally use the string "none".
    award_ceiling: float | None = None
    award_floor: float | None = None
    estimated_funding: float | None = None
    number_of_awards: int | None = None

    description: str = ""
    eligibility_description: str | None = None
    applicant_types: list[str] = Field(default_factory=list)
    funding_instruments: list[str] = Field(default_factory=list)
    funding_categories: list[str] = Field(default_factory=list)
    cfda_numbers: list[str] = Field(default_factory=list)

    contact_name: str | None = None
    contact_email: str | None = None
    contact_phone: str | None = None
    link: str = Field(min_length=1)

    # Kept out of repr() because the payload is large; it is still serialized.
    raw: dict[str, Any] = Field(repr=False)


class RefreshReport(BaseModel):
    """Result of one ``refresh()`` run, printed by the Phase 1 CLI."""

    open_count: int = Field(ge=0)
    new_count: int = Field(ge=0)
    still_open_count: int = Field(ge=0)
    newly_archived: int = Field(ge=0)
    archived_total: int = Field(ge=0)
    refreshed_at: datetime


RequirementType = Literal[
    "scientific_expertise",
    "methodology",
    "domain",
    "other",
]


class Requirement(BaseModel):
    """One requirement the team must cover, as extracted from a solicitation."""

    model_config = ConfigDict(extra="forbid")

    req_id: str = Field(min_length=1)
    short_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    type: RequirementType


class RequirementExtraction(BaseModel):
    """LLM schema for requirement extraction."""

    model_config = ConfigDict(extra="forbid")

    requirements: list[Requirement] = Field(min_length=3, max_length=8)

    @model_validator(mode="after")
    def _req_ids_are_unique(self) -> "RequirementExtraction":
        ids = [requirement.req_id for requirement in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("requirement req_id values must be unique")
        return self


class RequirementQuery(BaseModel):
    """Three search phrasings for one requirement."""

    model_config = ConfigDict(extra="forbid")

    req_id: str = Field(min_length=1)
    queries: list[str] = Field(min_length=3, max_length=3)

    @field_validator("queries")
    @classmethod
    def _queries_are_distinct(cls, value: list[str]) -> list[str]:
        cleaned = [query.strip() for query in value]
        if any(not query for query in cleaned):
            raise ValueError("query phrasings must be non-empty")
        if len({query.casefold() for query in cleaned}) != len(cleaned):
            raise ValueError("query phrasings must be distinct")
        return cleaned


class QueryPhrasings(BaseModel):
    """LLM schema for query expansion."""

    model_config = ConfigDict(extra="forbid")

    queries: list[RequirementQuery] = Field(min_length=3, max_length=8)

    @model_validator(mode="after")
    def _req_ids_are_unique(self) -> "QueryPhrasings":
        ids = [item.req_id for item in self.queries]
        if len(ids) != len(set(ids)):
            raise ValueError("query req_id values must be unique")
        return self


class RequirementCache(BaseModel):
    """Cached, validated requirement extraction for one opportunity."""

    model_config = ConfigDict(extra="forbid")

    opp_id: str = Field(min_length=1)
    extracted_at: datetime
    prompt_version: str = Field(min_length=1)
    llm_model: str = Field(min_length=1)
    source_number: str = Field(min_length=1)
    source_title: str = Field(min_length=1)
    extraction: RequirementExtraction


class QueryCache(BaseModel):
    """Cached, validated query phrasings for one opportunity."""

    model_config = ConfigDict(extra="forbid")

    opp_id: str = Field(min_length=1)
    expanded_at: datetime
    prompt_version: str = Field(min_length=1)
    llm_model: str = Field(min_length=1)
    requirements_hash: str = Field(min_length=1)
    phrasings: QueryPhrasings


class TeamConstraints(BaseModel):
    """Constraints supplied to the deterministic team selector."""

    model_config = ConfigDict(extra="forbid")

    exclude_ids: list[str] = Field(default_factory=list)
    require_ids: list[str] = Field(default_factory=list)
    extra_requirements: list[Requirement] = Field(default_factory=list)

    @field_validator("exclude_ids", "require_ids")
    @classmethod
    def _ids_are_nonempty_and_unique(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("faculty ids must be non-empty")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("faculty ids must be unique")
        return cleaned

    @model_validator(mode="after")
    def _constraints_are_consistent(self) -> "TeamConstraints":
        overlap = set(self.exclude_ids) & set(self.require_ids)
        if overlap:
            raise ValueError(
                "a faculty id cannot be both required and excluded: "
                f"{sorted(overlap)}"
            )
        extra_ids = [item.req_id for item in self.extra_requirements]
        if len(extra_ids) != len(set(extra_ids)):
            raise ValueError("extra requirement ids must be unique")
        return self


class RequirementScore(BaseModel):
    """One member's deterministic score and evidence for one requirement."""

    model_config = ConfigDict(extra="forbid")

    req_id: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)
    semantic_score: float = Field(ge=0.0, le=1.0)
    evidence_pub_ids: list[str] = Field(min_length=1)

    @field_validator("evidence_pub_ids")
    @classmethod
    def _evidence_ids_are_unique(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("evidence pub ids must be non-empty")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("evidence pub ids must be unique")
        return cleaned


class TeamMemberDraft(BaseModel):
    """A selected faculty member with per-requirement scores and evidence."""

    model_config = ConfigDict(extra="forbid")

    faculty_id: str = Field(min_length=1)
    scopus_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    department: str = Field(min_length=1)
    rank: str = ""
    overall_score: float = Field(ge=0.0, le=1.0)
    per_requirement: list[RequirementScore] = Field(default_factory=list)
    selected_for_req_id: str | None = None
    covered_req_ids: list[str] = Field(default_factory=list)

    # Metric fields are optional when the source roster has no value for them.
    h_index: int | None = None
    h5_index: int | None = None
    mean_prestige: float | None = None
    total_pubs: int = Field(ge=0)
    recent_pubs: int = Field(ge=0)
    total_citations: int = Field(ge=0)

    @model_validator(mode="after")
    def _coverage_matches_selection(self) -> "TeamMemberDraft":
        score_ids = [item.req_id for item in self.per_requirement]
        if len(score_ids) != len(set(score_ids)):
            raise ValueError("per_requirement req_ids must be unique")
        if len(self.covered_req_ids) != len(set(self.covered_req_ids)):
            raise ValueError("covered_req_ids must be unique")

        # Coverage is deliberately strict: a member covers only the one
        # requirement for which the greedy selector chose them. Required and
        # score-fill members were not chosen for a requirement and cover none,
        # even if their evidence touches other requirements.
        if self.selected_for_req_id is None:
            if self.covered_req_ids:
                raise ValueError(
                    "covered_req_ids must be empty when selected_for_req_id is None"
                )
        else:
            if self.covered_req_ids != [self.selected_for_req_id]:
                raise ValueError(
                    "covered_req_ids must contain exactly selected_for_req_id"
                )
            if self.selected_for_req_id not in set(score_ids):
                raise ValueError(
                    "selected_for_req_id must be one of the member's "
                    "evidence requirements"
                )
        return self


class TeamDraft(BaseModel):
    """Deterministic Phase 6 output: the selected team before role assignment."""

    model_config = ConfigDict(extra="forbid")

    opp_id: str = Field(min_length=1)
    requirements: list[Requirement] = Field(min_length=1)
    members: list[TeamMemberDraft] = Field(default_factory=list)
    uncovered_reqs: list[str] = Field(default_factory=list)
    constraints: TeamConstraints = Field(default_factory=TeamConstraints)

    @model_validator(mode="after")
    def _draft_is_consistent(self) -> "TeamDraft":
        requirement_ids = [item.req_id for item in self.requirements]
        if len(requirement_ids) != len(set(requirement_ids)):
            raise ValueError("requirement ids must be unique")

        member_ids = [item.faculty_id for item in self.members]
        if len(member_ids) != len(set(member_ids)):
            raise ValueError("team member faculty ids must be unique")

        # Enforce the two hard selection invariants in the model as well as in
        # the selector, so a hand-built or deserialized draft cannot violate
        # them silently.
        member_id_set = set(member_ids)
        excluded = set(self.constraints.exclude_ids)
        if excluded & member_id_set:
            raise ValueError(
                "excluded faculty ids appear in the selected team: "
                f"{sorted(excluded & member_id_set)}"
            )
        required = set(self.constraints.require_ids)
        if not required <= member_id_set:
            raise ValueError(
                "required faculty ids are missing from the selected team: "
                f"{sorted(required - member_id_set)}"
            )

        known = set(requirement_ids)
        covered: set[str] = set()
        for member in self.members:
            if not set(member.covered_req_ids) <= known:
                raise ValueError(
                    f"member {member.faculty_id} covers an unknown requirement"
                )
            covered.update(member.covered_req_ids)

        expected_uncovered = [
            req_id for req_id in requirement_ids if req_id not in covered
        ]
        if self.uncovered_reqs != expected_uncovered:
            raise ValueError(
                "uncovered_reqs must list exactly the uncovered requirements "
                "in requirement order"
            )

        requirement_by_id = {
            item.req_id: item for item in self.requirements
        }
        for extra in self.constraints.extra_requirements:
            if extra.req_id not in requirement_by_id:
                raise ValueError(
                    f"extra requirement {extra.req_id} missing from requirements"
                )
        return self


class RoleAssignment(BaseModel):
    """LLM output for one team member's role and evidence-grounded rationale."""

    model_config = ConfigDict(extra="forbid")

    faculty_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    justification: str = Field(min_length=1)
    cited_pub_ids: list[str] = Field(default_factory=list)
    requirements_addressed: list[str] = Field(default_factory=list)

    @field_validator("role")
    @classmethod
    def _normalize_role(cls, value: str) -> str:
        text = value.strip()
        key = text.casefold()
        if key in {"pi", "principal investigator"}:
            return "PI"
        if key in {
            "co-pi",
            "co pi",
            "co-principal investigator",
            "co principal investigator",
        }:
            return "Co-PI"
        if key in {"senior personnel", "senior investigator"}:
            return "Senior Personnel"
        return text

    @field_validator("justification")
    @classmethod
    def _justification_is_two_to_four_sentences(cls, value: str) -> str:
        return _validate_justification_text(value)

    @field_validator("cited_pub_ids", "requirements_addressed")
    @classmethod
    def _ids_are_nonempty_and_unique(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("ids must be non-empty")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("ids must be unique")
        return cleaned


class RoleAssignments(BaseModel):
    """LLM schema for all role assignments in one team."""

    model_config = ConfigDict(extra="forbid")

    assignments: list[RoleAssignment] = Field(min_length=1, max_length=10)

    @model_validator(mode="after")
    def _one_pi_and_unique_members(self) -> "RoleAssignments":
        faculty_ids = [item.faculty_id for item in self.assignments]
        if len(faculty_ids) != len(set(faculty_ids)):
            raise ValueError("role assignments must have unique faculty ids")
        pi_count = sum(1 for item in self.assignments if item.role == "PI")
        if pi_count != 1:
            raise ValueError(f"exactly one PI is required, got {pi_count}")
        return self


class RemovedCitation(BaseModel):
    """A cited publication id dropped because it was not provided as evidence."""

    model_config = ConfigDict(extra="forbid")

    faculty_id: str = Field(min_length=1)
    pub_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class RemovedRequirement(BaseModel):
    """A requirements_addressed id dropped because it was not grounded."""

    model_config = ConfigDict(extra="forbid")

    faculty_id: str = Field(min_length=1)
    req_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class GroundingReport(BaseModel):
    """Auditable result of code-level citation and requirement verification."""

    model_config = ConfigDict(extra="forbid")

    removed_citations: list[RemovedCitation] = Field(default_factory=list)
    removed_requirements: list[RemovedRequirement] = Field(default_factory=list)
    members_without_citations: list[str] = Field(default_factory=list)
    verified_citations: int = Field(ge=0)
    unverified_citations_remaining: int = Field(ge=0)

    @model_validator(mode="after")
    def _no_unverified_citations_remain(self) -> "GroundingReport":
        if len(self.members_without_citations) != len(
            set(self.members_without_citations)
        ):
            raise ValueError("members_without_citations must be unique")
        # The whole point of verification is that this is zero by the time a
        # report is attached to a final team.
        if self.unverified_citations_remaining != 0:
            raise ValueError(
                "unverified_citations_remaining must be 0 after verification"
            )
        return self


class TeamMember(TeamMemberDraft):
    """A final selected member with a role and verified citations."""

    role: str = Field(min_length=1)
    justification: str = Field(min_length=1)
    cited_pub_ids: list[str] = Field(default_factory=list)
    requirements_addressed: list[str] = Field(default_factory=list)
    grounding_removed_pub_ids: list[str] = Field(default_factory=list)
    has_valid_citation: bool = False

    @field_validator("justification")
    @classmethod
    def _justification_is_two_to_four_sentences(cls, value: str) -> str:
        return _validate_justification_text(value)

    @field_validator(
        "cited_pub_ids",
        "requirements_addressed",
        "grounding_removed_pub_ids",
    )
    @classmethod
    def _ids_are_nonempty_and_unique(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("ids must be non-empty")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("ids must be unique")
        return cleaned

    @model_validator(mode="after")
    def _grounding_is_consistent(self) -> "TeamMember":
        evidence_pub_ids = {
            pub_id
            for score in self.per_requirement
            for pub_id in score.evidence_pub_ids
        }
        if not set(self.cited_pub_ids) <= evidence_pub_ids:
            raise ValueError(
                "cited_pub_ids must be a subset of the member's evidence"
            )

        evidence_req_ids = {
            score.req_id for score in self.per_requirement
        }
        if not set(self.requirements_addressed) <= evidence_req_ids:
            raise ValueError(
                "requirements_addressed must be a subset of the member's "
                "evidence requirements"
            )

        if self.has_valid_citation != bool(self.cited_pub_ids):
            raise ValueError(
                "has_valid_citation must match whether cited_pub_ids is empty"
            )
        if set(self.grounding_removed_pub_ids) & set(self.cited_pub_ids):
            raise ValueError(
                "removed and valid citation ids must be disjoint"
            )
        return self


class Team(TeamDraft):
    """Final validated Phase 7 team with roles and a grounding report."""

    members: list[TeamMember] = Field(default_factory=list)
    grounding: GroundingReport
    llm_model: str = Field(min_length=1)
    created_at: datetime

    @model_validator(mode="after")
    def _team_is_grounded(self) -> "Team":
        # A non-empty team must have exactly one PI. The empty-team case is
        # handled without an LLM call when no eligible faculty exist.
        if self.members and sum(
            1 for member in self.members if member.role == "PI"
        ) != 1:
            raise ValueError("a non-empty final team must have exactly one PI")

        members_without = sorted(
            member.faculty_id
            for member in self.members
            if not member.has_valid_citation
        )
        if sorted(self.grounding.members_without_citations) != members_without:
            raise ValueError(
                "grounding.members_without_citations must match members "
                "without valid citations"
            )

        verified_total = sum(
            len(member.cited_pub_ids) for member in self.members
        )
        if self.grounding.verified_citations != verified_total:
            raise ValueError(
                "grounding.verified_citations must match the members' "
                "verified citation count"
            )

        report_removed = {
            (item.faculty_id, item.pub_id)
            for item in self.grounding.removed_citations
        }
        member_removed = {
            (member.faculty_id, pub_id)
            for member in self.members
            for pub_id in member.grounding_removed_pub_ids
        }
        if report_removed != member_removed:
            raise ValueError(
                "grounding.removed_citations must match the members' "
                "removed citation ids"
            )

        team_req_ids = {item.req_id for item in self.requirements}
        for member in self.members:
            if not set(member.requirements_addressed) <= team_req_ids:
                raise ValueError(
                    f"member {member.faculty_id} addresses an unknown requirement"
                )
        return self


class TeamCache(BaseModel):
    """Cached final team keyed by the deterministic build inputs."""

    model_config = ConfigDict(extra="forbid")

    cache_key: str = Field(min_length=1)
    cached_at: datetime
    llm_model: str = Field(min_length=1)
    team: Team


ChatIntentType = Literal["change_team", "question"]


class ChatClassification(BaseModel):
    """LLM schema for routing one chat message."""

    model_config = ConfigDict(extra="forbid")

    intent: ChatIntentType


class CriticVerdict(BaseModel):
    """Isolated critic decision on a requested team change."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    reasoning: str = Field(min_length=1)


class TeamChangeRequest(BaseModel):
    """LLM schema for turning a requested change into names and requirements."""

    model_config = ConfigDict(extra="forbid")

    exclude_names: list[str] = Field(default_factory=list)
    require_names: list[str] = Field(default_factory=list)
    extra_requirements: list[Requirement] = Field(default_factory=list)

    @field_validator("exclude_names", "require_names")
    @classmethod
    def _names_are_nonempty_and_unique(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("faculty names must be non-empty")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("faculty names must be unique")
        return cleaned

    @model_validator(mode="after")
    def _extra_requirement_ids_are_unique(self) -> "TeamChangeRequest":
        ids = [item.req_id for item in self.extra_requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("extra requirement ids must be unique")
        return self


class TeamChange(BaseModel):
    """Code-resolved change ready to merge with the current constraints."""

    model_config = ConfigDict(extra="forbid")

    exclude_ids: list[str] = Field(default_factory=list)
    require_ids: list[str] = Field(default_factory=list)
    extra_requirements: list[Requirement] = Field(default_factory=list)
    unresolved_names: list[str] = Field(default_factory=list)
    ambiguous_names: dict[str, list[str]] = Field(default_factory=dict)
    conflicting_names: list[str] = Field(default_factory=list)

    @property
    def has_issues(self) -> bool:
        """True when the page must ask the user for clarification."""
        return bool(
            self.unresolved_names
            or self.ambiguous_names
            or self.conflicting_names
        )

    @model_validator(mode="after")
    def _resolved_ids_are_consistent(self) -> "TeamChange":
        if len(self.exclude_ids) != len(set(self.exclude_ids)):
            raise ValueError("exclude_ids must be unique")
        if len(self.require_ids) != len(set(self.require_ids)):
            raise ValueError("require_ids must be unique")
        overlap = set(self.exclude_ids) & set(self.require_ids)
        if overlap:
            raise ValueError(
                f"faculty ids cannot be both excluded and required: "
                f"{sorted(overlap)}"
            )
        extra_ids = [item.req_id for item in self.extra_requirements]
        if len(extra_ids) != len(set(extra_ids)):
            raise ValueError("extra requirement ids must be unique")
        return self


class ChatAnswer(BaseModel):
    """LLM schema for an evidence-grounded team question."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    cited_pub_ids: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False

    @field_validator("cited_pub_ids")
    @classmethod
    def _cited_ids_are_unique(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("cited pub ids must be non-empty")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("cited pub ids must be unique")
        return cleaned


class GroundedChatAnswer(BaseModel):
    """Chat answer after code-level citation verification."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    cited_pub_ids: list[str] = Field(default_factory=list)
    removed_pub_ids: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False

    @field_validator("cited_pub_ids", "removed_pub_ids")
    @classmethod
    def _ids_are_unique(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("pub ids must be non-empty")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("pub ids must be unique")
        return cleaned

    @model_validator(mode="after")
    def _valid_and_removed_are_disjoint(self) -> "GroundedChatAnswer":
        if set(self.cited_pub_ids) & set(self.removed_pub_ids):
            raise ValueError(
                "cited and removed pub ids must be disjoint"
            )
        return self
