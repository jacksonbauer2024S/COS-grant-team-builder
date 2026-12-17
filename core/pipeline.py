"""Requirement extraction and query expansion.

Phase 5 is the language half of the pipeline: an LLM turns a solicitation into
3-8 structured requirements, then writes three publication-style search
phrasings for each requirement. Retrieval, scoring, and selection remain pure
Python in later phases.

Every LLM output is validated by Pydantic in ``core.llm`` and cached here by
opportunity id. Extraction is reused forever unless ``force=True``; query
expansion is reused when the requirements hash still matches, so a forced
re-extraction cannot leave stale phrasings behind.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ValidationError

from team_builder_submission_copy.core.config import Settings, get_settings
from team_builder_submission_copy.core.faculty import faculty_metrics, load_publications
from team_builder_submission_copy.core.grants import GrantsError, get_detail
from team_builder_submission_copy.core.llm import LLMError, call_llm, calls_used, reset_call_counter
from team_builder_submission_copy.core.models import (
    GroundingReport,
    QueryCache,
    QueryPhrasings,
    RemovedCitation,
    RemovedRequirement,
    Requirement,
    RequirementCache,
    RequirementExtraction,
    RequirementScore,
    RoleAssignments,
    SolicitationDetail,
    Team,
    TeamCache,
    TeamConstraints,
    TeamDraft,
    TeamMember,
    TeamMemberDraft,
)

REQUIREMENT_PROMPT_VERSION = "phase5-requirements-v1"
QUERY_PROMPT_VERSION = "phase5-queries-v1"

# Keep a single LLM call within a bounded amount of solicitation text. The
# synopsis is the long field; eligibility is usually shorter.
MAX_SYNOPSIS_CHARS = 12000
MAX_ELIGIBILITY_CHARS = 6000

# Role assignment gets a bounded evidence packet per member: enough for a
# defensible rationale without making the prompt grow linearly with every
# requirement a member happens to touch.
MAX_EVIDENCE_PUBS_PER_MEMBER = 10
MAX_ROLE_ABSTRACT_CHARS = 1200

REQUIREMENT_SYSTEM_PROMPT = """\
You extract the research requirements a team must cover to pursue a federal
funding opportunity. Use only the solicitation text supplied in the user
message. Do not add requirements that the solicitation does not state. Return
between 3 and 8 requirements.

For each requirement:
- req_id: R1, R2, ... in output order.
- short_name: a concise label.
- description: what the team must be able to do, using the solicitation's own
  terms.
- type: one of scientific_expertise, methodology, domain, other.

Focus on the scientific expertise, methods, domains, and other capabilities the
team must cover. Administrative eligibility rules are constraints, not
requirements, unless they directly imply a needed expertise or domain. Do not
list generic requirements that could apply to any grant.
"""

QUERY_SYSTEM_PROMPT = """\
You write semantic search queries for a publication database. For each
requirement, write exactly 3 distinct phrasings that read like publication
titles or abstract sentences. Use scientific and technical terminology. Each
phrasing should target a different aspect of the requirement. Do not ask
questions, do not mention the solicitation, and do not invent requirements.
Return exactly one entry per req_id and no extras.
"""

ROLE_SYSTEM_PROMPT = """\
You assign roles and write evidence-grounded justifications for a research team.
Use only the requirements, member metrics, and evidence publications supplied
in the user message. Do not invent publications, facts, degrees, titles,
funding, or experience. You may cite only pub_ids listed in that member's own
evidence block, and only for that member.

Assign exactly one member the role "PI". Other roles may be "Co-PI", "Senior
Personnel", or a specific expertise role. Write a 2-4 sentence justification
for each member explaining why their evidence fits their role and the
requirements they address. requirements_addressed may contain only req_ids for
which that member has evidence. If a member has no evidence publications, do
not cite anything for them. Return exactly one assignment for every member.
"""


class PipelineError(RuntimeError):
    """Raised when a required extraction or expansion cannot be produced."""


def _validate_opp_id(opp_id: str | int) -> str:
    """Return a numeric opportunity id as a string, rejecting path fragments."""
    value = str(opp_id).strip()
    if not value or not value.isdigit():
        raise ValueError(f"invalid opportunity id: {opp_id!r}")
    return value


def _cache_path(kind: str, opp_id: str) -> Path:
    """Return the cache file path for a pipeline artifact."""
    return get_settings().cache_dir / kind / f"{opp_id}.json"


def _read_cache(path: Path) -> dict | None:
    """Read a cache JSON file, returning None when it does not exist."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(
            f"could not read cache {path}: {exc}. Delete it or use --force."
        ) from exc


def _write_cache(path: Path, model: BaseModel) -> None:
    """Atomically write a validated cache model as deterministic JSON."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(
            json.dumps(
                model.model_dump(mode="json"),
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except OSError as exc:
        raise PipelineError(f"could not write cache {path}: {exc}") from exc


def _truncate(text: str, limit: int) -> str:
    """Bound a long solicitation field and mark any truncation explicitly."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "not found"
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + f"\n[truncated at {limit} characters]"


def _requirements_hash(requirements: list[Requirement]) -> str:
    """Stable hash of the requirement list used to validate cached queries."""
    payload = [
        requirement.model_dump(mode="json") for requirement in requirements
    ]
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_requirements(
    extraction: RequirementExtraction,
) -> RequirementExtraction:
    """Rewrite req_ids to R1..Rn in output order for stable downstream keys."""
    normalized = [
        requirement.model_copy(update={"req_id": f"R{index}"})
        for index, requirement in enumerate(extraction.requirements, start=1)
    ]
    return RequirementExtraction(requirements=normalized)


def _phrasings_to_dict(
    phrasings: QueryPhrasings, req_ids: list[str]
) -> dict[str, list[str]]:
    """Return phrasings in the same order as the input requirements."""
    by_id = {
        item.req_id: list(item.queries) for item in phrasings.queries
    }
    return {req_id: by_id[req_id] for req_id in req_ids}


def _build_requirement_prompt(detail: SolicitationDetail) -> str:
    """Build the solicitation-only prompt for requirement extraction."""
    # Keep the prompt fields explicit rather than dumping the raw API payload.
    funding_instruments = ", ".join(detail.funding_instruments) or "not found"
    funding_categories = ", ".join(detail.funding_categories) or "not found"
    return (
        f"Opportunity number: {detail.number}\n"
        f"Title: {detail.title}\n"
        f"Status: {detail.status}\n"
        f"Category: {detail.category or 'not found'}\n"
        f"Funding instruments: {funding_instruments}\n"
        f"Funding categories: {funding_categories}\n\n"
        "Synopsis:\n"
        f"{_truncate(detail.description, MAX_SYNOPSIS_CHARS)}\n\n"
        "Eligibility:\n"
        f"{_truncate(detail.eligibility_description or '', MAX_ELIGIBILITY_CHARS)}\n\n"
        "Extract the 3 to 8 requirements now."
    )


def _build_query_prompt(
    detail: SolicitationDetail, requirements: list[Requirement]
) -> str:
    """Build the requirement-only prompt for three search phrasings each."""
    lines = [
        f"Opportunity title: {detail.title}",
        f"Category: {detail.category or 'not found'}",
        "",
        "Requirements:",
    ]
    for requirement in requirements:
        lines.append(
            f"{requirement.req_id} | {requirement.short_name} | {requirement.type}"
        )
        lines.append(requirement.description)
        lines.append("")
    lines.append(
        "Return exactly one entry per req_id, each with exactly 3 distinct phrasings."
    )
    return "\n".join(lines)


def extract_requirements(
    opp_id: str | int,
    force: bool = False,
    allow_llm: bool = True,
) -> list[Requirement]:
    """Extract and cache 3-8 structured requirements for one opportunity.

    The cache is keyed only by opportunity id and reused unless ``force=True``.
    The raw extraction is cached with its source number/title and prompt/model
    metadata so the result is auditable later. ``allow_llm=False`` is used by
    the LLM-free Phase 6 path; it raises instead of calling the model when the
    cache is absent.
    """
    opp_id = _validate_opp_id(opp_id)
    settings = get_settings()
    cache_path = _cache_path("requirements", opp_id)

    if cache_path.exists() and not force:
        raw = _read_cache(cache_path)
        try:
            cache = RequirementCache.model_validate(raw)
        except ValidationError as exc:
            raise PipelineError(
                f"cached requirements at {cache_path} are invalid: {exc}. "
                "Delete it or use --force."
            ) from exc
        if cache.opp_id != opp_id:
            raise PipelineError(
                f"cached requirements at {cache_path} belong to "
                f"{cache.opp_id!r}, not {opp_id!r}"
            )
        return list(cache.extraction.requirements)

    if not allow_llm:
        raise PipelineError(
            f"no cached requirements for {opp_id}; run the Phase 5 extraction "
            "first (allow_llm=True) before using the LLM-free Phase 6 path"
        )

    try:
        detail = get_detail(opp_id)
    except GrantsError as exc:
        raise PipelineError(
            f"could not load solicitation {opp_id}: {exc}"
        ) from exc

    try:
        extracted = call_llm(
            prompt=_build_requirement_prompt(detail),
            system=REQUIREMENT_SYSTEM_PROMPT,
            schema=RequirementExtraction,
            purpose=f"extract_requirements:{opp_id}",
        )
    except LLMError as exc:
        raise PipelineError(
            f"requirement extraction failed for {opp_id}: {exc}"
        ) from exc

    if not isinstance(extracted, RequirementExtraction):
        raise PipelineError(
            f"LLM returned {type(extracted).__name__}, expected RequirementExtraction"
        )
    normalized = _normalize_requirements(extracted)

    cache = RequirementCache(
        opp_id=opp_id,
        extracted_at=datetime.now(timezone.utc),
        prompt_version=REQUIREMENT_PROMPT_VERSION,
        llm_model=settings.vt_arc_model,
        source_number=detail.number,
        source_title=detail.title,
        extraction=normalized,
    )
    _write_cache(cache_path, cache)
    return list(normalized.requirements)


def expand_queries(
    opp_id: str | int,
    requirements: list[Requirement],
    force: bool = False,
    allow_llm: bool = True,
) -> dict[str, list[str]]:
    """Write and cache exactly three search phrasings per requirement.

    The cache includes a hash of the requirements. If the requirements change
    (for example after a forced re-extraction), the old phrasings are ignored
    and regenerated even when ``force`` is false. ``allow_llm=False`` is used
    by the LLM-free Phase 6 path; it raises when the matching cache is absent.
    """
    opp_id = _validate_opp_id(opp_id)
    settings = get_settings()
    if not requirements:
        raise ValueError("requirements must not be empty")

    req_ids = [requirement.req_id for requirement in requirements]
    if len(req_ids) != len(set(req_ids)):
        raise ValueError("requirement req_id values must be unique")
    requirements_hash = _requirements_hash(requirements)
    cache_path = _cache_path("queries", opp_id)

    if cache_path.exists() and not force:
        raw = _read_cache(cache_path)
        try:
            cache = QueryCache.model_validate(raw)
        except ValidationError as exc:
            raise PipelineError(
                f"cached queries at {cache_path} are invalid: {exc}. "
                "Delete it or use --force."
            ) from exc
        if cache.opp_id != opp_id:
            raise PipelineError(
                f"cached queries at {cache_path} belong to {cache.opp_id!r}, "
                f"not {opp_id!r}"
            )
        if cache.requirements_hash == requirements_hash:
            return _phrasings_to_dict(cache.phrasings, req_ids)

    if not allow_llm:
        raise PipelineError(
            f"no cached query phrasings for {opp_id} matching the current "
            "requirements; run the Phase 5 expansion first (allow_llm=True) "
            "before using the LLM-free Phase 6 path"
        )

    try:
        detail = get_detail(opp_id)
    except GrantsError as exc:
        raise PipelineError(
            f"could not load solicitation {opp_id}: {exc}"
        ) from exc

    try:
        phrasings = call_llm(
            prompt=_build_query_prompt(detail, requirements),
            system=QUERY_SYSTEM_PROMPT,
            schema=QueryPhrasings,
            purpose=f"expand_queries:{opp_id}",
        )
    except LLMError as exc:
        raise PipelineError(
            f"query expansion failed for {opp_id}: {exc}"
        ) from exc

    if not isinstance(phrasings, QueryPhrasings):
        raise PipelineError(
            f"LLM returned {type(phrasings).__name__}, expected QueryPhrasings"
        )

    returned_ids = {item.req_id for item in phrasings.queries}
    expected_ids = set(req_ids)
    if returned_ids != expected_ids:
        missing = sorted(expected_ids - returned_ids)
        extra = sorted(returned_ids - expected_ids)
        raise PipelineError(
            "query expansion returned the wrong requirement ids: "
            f"missing={missing}, extra={extra}"
        )

    cache = QueryCache(
        opp_id=opp_id,
        expanded_at=datetime.now(timezone.utc),
        prompt_version=QUERY_PROMPT_VERSION,
        llm_model=settings.vt_arc_model,
        requirements_hash=requirements_hash,
        phrasings=phrasings,
    )
    _write_cache(cache_path, cache)
    return _phrasings_to_dict(phrasings, req_ids)


def _float_or_none(value: object) -> float | None:
    """Convert a pandas scalar to a plain float or None."""
    if value is None or pd.isna(value):
        return None
    return float(value)


def _int_or_none(value: object) -> int | None:
    """Convert a pandas scalar to a plain int or None."""
    if value is None or pd.isna(value):
        return None
    return int(value)


def _text_or_empty(value: object) -> str:
    """Convert a pandas scalar to stripped text, with NA becoming empty."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _build_metric_lookup(metrics: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Index Phase 3 metrics by faculty id for fast deterministic lookup.

    The config has one ``h_index`` weight. Both H-index and H5 are Phase 3
    metrics, so their available percentile ranks are averaged under that one
    impact weight. Missing H-index/H5/prestige values stay None and are dropped
    per person during scoring instead of being imputed.
    """
    lookup: dict[str, dict[str, object]] = {}
    for row in metrics.itertuples(index=False):
        impact_values = [
            float(value)
            for value in (row.h_index_norm, row.h5_index_norm)
            if pd.notna(value)
        ]
        impact_norm = (
            sum(impact_values) / len(impact_values) if impact_values else None
        )
        lookup[str(row.faculty_id)] = {
            "scopus_id": _text_or_empty(row.scopus_id),
            "name": _text_or_empty(row.name),
            "department": _text_or_empty(row.department),
            "rank": _text_or_empty(row.rank),
            "h_index": _int_or_none(row.h_index),
            "h5_index": _int_or_none(row.h5_index),
            "mean_prestige": _float_or_none(row.mean_prestige),
            "total_pubs": int(row.total_pubs),
            "recent_pubs": int(row.recent_pubs),
            "total_citations": int(row.total_citations),
            "recency_norm": _float_or_none(row.recent_pubs_norm),
            "citations_norm": _float_or_none(row.total_citations_norm),
            "impact_norm": impact_norm,
            "prestige_norm": _float_or_none(row.mean_prestige_norm),
        }
    return lookup


def _rrf_merge(
    ranked_lists: list[list[tuple[str, float]]], rrf_k: int
) -> dict[str, float]:
    """Merge per-phrasing Chroma rankings with reciprocal rank fusion."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (pub_id, _distance) in enumerate(ranked, start=1):
            scores[pub_id] = scores.get(pub_id, 0.0) + 1.0 / (rrf_k + rank)
    return scores


def _retrieve_and_score(
    requirements: list[Requirement],
    queries: dict[str, list[str]],
    metrics: pd.DataFrame,
    pub_author_ids: dict[str, list[str]],
    pub_years: dict[str, int | None],
    settings: Settings,
) -> tuple[dict[str, dict[str, RequirementScore]], dict[str, float]]:
    """Retrieve evidence and compute deterministic per-requirement scores.

    No LLM is called here. For each requirement, every cached phrasing is
    queried against Chroma, the rankings are merged with RRF, and each faculty
    member's top three matching publications are weighted by recency. The raw
    semantic score is min-max normalized within each requirement before the
    Phase 3 metric weights are applied.
    """
    # Imported lazily so the Phase 5-only CLI does not pay the Chroma/torch
    # import cost when it is only inspecting cached language output.
    from team_builder_submission_copy.core.index import IndexingError, query

    metric_lookup = _build_metric_lookup(metrics)
    snapshot_year = int(
        metrics.attrs.get("snapshot_year")
        or max(
            (year for year in pub_years.values() if year is not None),
            default=pd.Timestamp.now().year,
        )
    )
    half_life = float(settings.recency_half_life_years)

    # h_index is the config's single impact weight; it is applied to the
    # combined H-index/H5 component built above.
    weights = {
        "semantic": settings.scoring.semantic,
        "recency": settings.scoring.recency,
        "citations": settings.scoring.citations,
        "impact": settings.scoring.h_index,
        "prestige": settings.scoring.prestige,
    }

    per_requirement: dict[str, dict[str, RequirementScore]] = {}

    for requirement in requirements:
        phrasings = queries.get(requirement.req_id) or [
            requirement.description
        ]
        ranked_lists: list[list[tuple[str, float]]] = []
        for phrasing in phrasings:
            try:
                ranked_lists.append(query(phrasing, settings.top_k))
            except IndexingError as exc:
                raise PipelineError(
                    f"retrieval failed for {requirement.req_id}: {exc}"
                ) from exc

        rrf_scores = _rrf_merge(ranked_lists, settings.rrf_k)
        if not rrf_scores:
            per_requirement[requirement.req_id] = {}
            continue

        # Group matched publications by the CoS faculty ids on each paper.
        matches: dict[str, list[tuple[float, str]]] = {}
        for pub_id, rrf_score in rrf_scores.items():
            for faculty_id in pub_author_ids.get(pub_id, []):
                matches.setdefault(str(faculty_id), []).append(
                    (rrf_score, pub_id)
                )

        if not matches:
            per_requirement[requirement.req_id] = {}
            continue

        raw_semantic: dict[str, float] = {}
        evidence: dict[str, list[str]] = {}
        for faculty_id, pubs in matches.items():
            # Top three by relevance; recency decay is then applied to the
            # contribution of each selected publication.
            top_three = sorted(
                pubs, key=lambda item: (-item[0], item[1])
            )[:3]
            raw = 0.0
            for rrf_score, pub_id in top_three:
                year = pub_years.get(pub_id)
                if year is None:
                    # Missing year earns no recency credit; all corpus rows
                    # currently have a year, but the policy is explicit.
                    decay = 0.0
                else:
                    age = max(0, snapshot_year - int(year))
                    decay = 0.5 ** (age / half_life)
                raw += rrf_score * decay
            raw_semantic[faculty_id] = raw
            evidence[faculty_id] = [pub_id for _, pub_id in top_three]

        raw_values = list(raw_semantic.values())
        min_raw = min(raw_values)
        max_raw = max(raw_values)
        scores_for_requirement: dict[str, RequirementScore] = {}

        for faculty_id, raw in raw_semantic.items():
            # Min-max normalization per requirement. If every candidate tied,
            # they all receive full semantic credit for this requirement.
            if max_raw > min_raw:
                semantic_norm = (raw - min_raw) / (max_raw - min_raw)
            else:
                semantic_norm = 1.0

            metric_values = metric_lookup.get(faculty_id)
            if metric_values is None:
                continue

            # Missing metrics are dropped and the remaining weights are
            # renormalized for that person; no value is silently imputed.
            components: list[tuple[str, float, float]] = [
                ("semantic", semantic_norm, weights["semantic"])
            ]
            for name in ("recency", "citations", "impact", "prestige"):
                value = metric_values.get(f"{name}_norm")
                weight = weights[name]
                if value is not None and weight > 0:
                    components.append((name, float(value), weight))

            total_weight = sum(weight for _, _, weight in components)
            if total_weight <= 0:
                final_score = 0.0
            else:
                final_score = (
                    sum(value * weight for _, value, weight in components)
                    / total_weight
                )
            # Guard against tiny floating-point excursions outside the model's
            # [0, 1] contract.
            final_score = min(1.0, max(0.0, final_score))

            scores_for_requirement[faculty_id] = RequirementScore(
                req_id=requirement.req_id,
                score=final_score,
                semantic_score=semantic_norm,
                evidence_pub_ids=evidence[faculty_id],
            )

        per_requirement[requirement.req_id] = scores_for_requirement

    # Overall score is the mean final score over all requirements, with no
    # evidence counting as zero. This makes the later fill step prefer broadly
    # strong faculty while the greedy phase handles coverage.
    overall_scores: dict[str, float] = {}
    for faculty_id in metric_lookup:
        total = 0.0
        for requirement in requirements:
            score = per_requirement.get(requirement.req_id, {}).get(faculty_id)
            if score is not None:
                total += score.score
        overall_scores[faculty_id] = (
            total / len(requirements) if requirements else 0.0
        )

    return per_requirement, overall_scores


def select_team(
    opp_id: str,
    requirements: list[Requirement],
    per_requirement_scores: dict[str, dict[str, RequirementScore]],
    overall_scores: dict[str, float],
    metrics: pd.DataFrame,
    constraints: TeamConstraints,
    team_size_min: int,
    team_size_max: int,
) -> TeamDraft:
    """Select a team with required members, greedy coverage, then score fill.

    Required members are locked in first but are not credited with covering a
    requirement. The greedy phase repeatedly finds an uncovered requirement with
    an eligible candidate and takes the highest scoring remaining faculty member
    for it. That member covers only the requirement they were chosen for; other
    evidence is retained for role justification but does not count as coverage.
    If the team is still below the minimum after coverage, the remaining slots
    are filled by overall score. All ties use faculty id ascending.
    """
    metric_lookup = _build_metric_lookup(metrics)
    known_ids = set(metric_lookup)

    required_ids = sorted({str(item) for item in constraints.require_ids})
    excluded_ids = {str(item) for item in constraints.exclude_ids}

    unknown_required = set(required_ids) - known_ids
    if unknown_required:
        raise ValueError(
            f"required faculty ids are not in the CoS roster: "
            f"{sorted(unknown_required)}"
        )
    unknown_excluded = excluded_ids - known_ids
    if unknown_excluded:
        raise ValueError(
            f"excluded faculty ids are not in the CoS roster: "
            f"{sorted(unknown_excluded)}"
        )
    if len(required_ids) > team_size_max:
        raise ValueError(
            f"{len(required_ids)} required faculty exceed team_size_max "
            f"({team_size_max})"
        )

    requirement_order = [requirement.req_id for requirement in requirements]

    selected_ids = list(required_ids)
    selected_set = set(selected_ids)
    # Required members were selected by constraint, not for a requirement, so
    # they do not cover any requirement under the strict coverage rule.
    selected_for: dict[str, str | None] = {
        faculty_id: None for faculty_id in selected_ids
    }
    covered: set[str] = set()

    # Greedy requirement coverage.
    while len(selected_ids) < team_size_max:
        uncovered = [
            req_id
            for req_id in requirement_order
            if req_id not in covered
        ]
        if not uncovered:
            break

        chosen_requirement: str | None = None
        chosen_faculty: str | None = None

        # requirement_order is deterministic, so ties between equally
        # uncovered requirements break by req_id order.
        for req_id in uncovered:
            candidates = [
                faculty_id
                for faculty_id in per_requirement_scores.get(req_id, {})
                if faculty_id not in selected_set
                and faculty_id not in excluded_ids
            ]
            if not candidates:
                continue
            chosen_faculty = sorted(
                candidates,
                key=lambda faculty_id: (
                    -per_requirement_scores[req_id][faculty_id].score,
                    faculty_id,
                ),
            )[0]
            chosen_requirement = req_id
            break

        if chosen_faculty is None or chosen_requirement is None:
            # Remaining uncovered requirements have no eligible candidates.
            break

        selected_ids.append(chosen_faculty)
        selected_set.add(chosen_faculty)
        selected_for[chosen_faculty] = chosen_requirement
        # Strict coverage: only the requirement selected for counts.
        covered.add(chosen_requirement)

    # Fill to the configured minimum by overall score.
    all_faculty_ids = sorted(known_ids)
    while len(selected_ids) < team_size_min:
        candidates = [
            faculty_id
            for faculty_id in all_faculty_ids
            if faculty_id not in selected_set
            and faculty_id not in excluded_ids
        ]
        if not candidates:
            break
        chosen_faculty = sorted(
            candidates,
            key=lambda faculty_id: (
                -overall_scores.get(faculty_id, 0.0),
                faculty_id,
            ),
        )[0]
        selected_ids.append(chosen_faculty)
        selected_set.add(chosen_faculty)
        # A score-fill member was not selected for a requirement.
        selected_for[chosen_faculty] = None

    members: list[TeamMemberDraft] = []
    for faculty_id in selected_ids:
        # Keep every evidence score for transparency and later role
        # justification, but only the selected requirement counts as coverage.
        member_scores: list[RequirementScore] = []
        for req_id in requirement_order:
            score = per_requirement_scores.get(req_id, {}).get(faculty_id)
            if score is not None:
                member_scores.append(score)

        selected_for_req_id = selected_for.get(faculty_id)
        covered_req_ids = (
            [selected_for_req_id]
            if selected_for_req_id is not None
            else []
        )

        info = metric_lookup[faculty_id]
        members.append(
            TeamMemberDraft(
                faculty_id=faculty_id,
                scopus_id=str(info["scopus_id"]),
                name=str(info["name"]),
                department=str(info["department"]),
                rank=str(info["rank"]),
                overall_score=float(overall_scores.get(faculty_id, 0.0)),
                per_requirement=member_scores,
                selected_for_req_id=selected_for_req_id,
                covered_req_ids=covered_req_ids,
                h_index=info["h_index"],
                h5_index=info["h5_index"],
                mean_prestige=info["mean_prestige"],
                total_pubs=int(info["total_pubs"]),
                recent_pubs=int(info["recent_pubs"]),
                total_citations=int(info["total_citations"]),
            )
        )

    # Rank the selected team from most to least relevant by overall score.
    members.sort(key=lambda member: (-member.overall_score, member.faculty_id))

    uncovered_reqs = [
        req_id for req_id in requirement_order if req_id not in covered
    ]
    return TeamDraft(
        opp_id=opp_id,
        requirements=requirements,
        members=members,
        uncovered_reqs=uncovered_reqs,
        constraints=constraints,
    )


def build_team_draft(
    opp_id: str | int, constraints: TeamConstraints | None = None
) -> TeamDraft:
    """Run the complete Phase 6 pipeline without making any LLM calls.

    Requirements and query phrasings must already be cached by Phase 5. Extra
    requirements supplied by a later chat adjustment are retrieved using their
    description as a code-only fallback query.
    """
    opp_id = _validate_opp_id(opp_id)
    settings = get_settings()
    constraints = constraints or TeamConstraints()

    requirements = extract_requirements(opp_id, allow_llm=False)

    # Merge later chat-added requirements, rejecting id collisions so every
    # requirement in the draft has one unambiguous key.
    all_requirements = list(requirements)
    existing_req_ids = {
        requirement.req_id for requirement in all_requirements
    }
    for extra in constraints.extra_requirements:
        if extra.req_id in existing_req_ids:
            raise ValueError(
                f"extra requirement id {extra.req_id!r} collides with an "
                "extracted requirement"
            )
        all_requirements.append(extra)
        existing_req_ids.add(extra.req_id)

    queries = expand_queries(opp_id, requirements, allow_llm=False)
    for extra in constraints.extra_requirements:
        # Phase 6 is LLM-free, so an added requirement uses its description as
        # a single fallback query. A later chat step can expand it further.
        queries[extra.req_id] = [extra.description]

    metrics = faculty_metrics()

    # The authoritative grouping map is built from the publication DataFrame,
    # never from Chroma's pipe-delimited metadata.
    from team_builder_submission_copy.core.index import get_pub_author_ids

    pub_author_ids = get_pub_author_ids()
    publications = load_publications()
    pub_years = {
        str(row.pub_id): (
            int(row.year) if pd.notna(row.year) else None
        )
        for row in publications.itertuples(index=False)
    }

    per_requirement, overall_scores = _retrieve_and_score(
        all_requirements,
        queries,
        metrics,
        pub_author_ids,
        pub_years,
        settings,
    )
    return select_team(
        opp_id=opp_id,
        requirements=all_requirements,
        per_requirement_scores=per_requirement,
        overall_scores=overall_scores,
        metrics=metrics,
        constraints=constraints,
        team_size_min=settings.team_size_min,
        team_size_max=settings.team_size_max,
    )


def _collect_member_evidence(
    team_draft: TeamDraft, publications_by_id: dict[str, object]
) -> dict[str, list[str]]:
    """Choose the bounded evidence packet sent to the role LLM for each member.

    The requirement the member was selected for comes first, then evidence from
    other requirements in requirement order. Only pub_ids present in the
    publication DataFrame are included. This same deterministic packet is used
    during verification, so a citation is valid only if the model could have
    seen it in its own evidence block.
    """
    evidence_by_member: dict[str, list[str]] = {}

    for member in team_draft.members:
        ordered_pub_ids: list[str] = []

        if member.selected_for_req_id is not None:
            for score in member.per_requirement:
                if score.req_id == member.selected_for_req_id:
                    ordered_pub_ids.extend(score.evidence_pub_ids)
                    break

        for score in member.per_requirement:
            if score.req_id == member.selected_for_req_id:
                continue
            ordered_pub_ids.extend(score.evidence_pub_ids)

        unique_pub_ids: list[str] = []
        seen: set[str] = set()
        for pub_id in ordered_pub_ids:
            if pub_id in seen or pub_id not in publications_by_id:
                continue
            seen.add(pub_id)
            unique_pub_ids.append(pub_id)
            if len(unique_pub_ids) >= MAX_EVIDENCE_PUBS_PER_MEMBER:
                break

        evidence_by_member[member.faculty_id] = unique_pub_ids

    return evidence_by_member


def _build_role_prompt(
    team_draft: TeamDraft,
    requirements: list[Requirement],
    evidence_by_member: dict[str, list[str]],
    publications_by_id: dict[str, object],
) -> str:
    """Build the requirements + metrics + bounded evidence prompt for roles."""
    lines = ["Requirements:"]
    for requirement in requirements:
        lines.append(
            f"{requirement.req_id} | {requirement.short_name} | "
            f"{requirement.type}"
        )
        lines.append(requirement.description)
        lines.append("")

    lines.append("Team members and evidence publications:")

    for member in team_draft.members:
        lines.append(
            f"\nMember: {member.faculty_id} | {member.name} | "
            f"{member.department} | {member.rank}"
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
        lines.append(
            "Selected for requirement: "
            f"{member.selected_for_req_id or 'none'}"
        )
        lines.append("Evidence publications (cite only these pub_ids):")

        for pub_id in evidence_by_member.get(member.faculty_id, []):
            row = publications_by_id.get(pub_id)
            if row is None:
                continue
            abstract = _truncate(
                _text_or_empty(row.abstract), MAX_ROLE_ABSTRACT_CHARS
            )
            lines.append(
                f"- {pub_id} | {_text_or_empty(row.year)} | "
                f"{_text_or_empty(row.journal)} | "
                f"{_text_or_empty(row.title)}"
            )
            lines.append(f"  Abstract: {abstract}")

    lines.append(
        "\nReturn exactly one assignment for every member. Cite only pub_ids "
        "from that member's own evidence block. requirements_addressed must be "
        "req_ids for which that member has evidence. Assign exactly one PI."
    )
    return "\n".join(lines)


def assign_roles(
    team_draft: TeamDraft, requirements: list[Requirement]
) -> RoleAssignments:
    """Make one validated LLM call assigning roles and justifications."""
    publications = load_publications()
    publications_by_id = {
        str(row.pub_id): row for row in publications.itertuples(index=False)
    }
    evidence_by_member = _collect_member_evidence(
        team_draft, publications_by_id
    )
    prompt = _build_role_prompt(
        team_draft, requirements, evidence_by_member, publications_by_id
    )

    try:
        assignments = call_llm(
            prompt=prompt,
            system=ROLE_SYSTEM_PROMPT,
            schema=RoleAssignments,
            purpose=f"assign_roles:{team_draft.opp_id}",
        )
    except LLMError as exc:
        raise PipelineError(
            f"role assignment failed for {team_draft.opp_id}: {exc}"
        ) from exc

    if not isinstance(assignments, RoleAssignments):
        raise PipelineError(
            f"LLM returned {type(assignments).__name__}, expected RoleAssignments"
        )

    expected_ids = {
        member.faculty_id for member in team_draft.members
    }
    returned_ids = {
        assignment.faculty_id for assignment in assignments.assignments
    }
    if returned_ids != expected_ids:
        missing = sorted(expected_ids - returned_ids)
        extra = sorted(returned_ids - expected_ids)
        raise PipelineError(
            "role assignments returned the wrong faculty ids: "
            f"missing={missing}, extra={extra}"
        )

    return assignments


def verify_grounding(
    team_draft: TeamDraft,
    requirements: list[Requirement],
    assignments: RoleAssignments,
) -> tuple[list[TeamMember], GroundingReport]:
    """Drop unverifiable citations and requirements, then flag uncited members.

    Verification uses the exact bounded evidence packet that was sent to the
    role LLM. Invalid citations are removed from the structured citation list,
    recorded in the report, and listed on the member. A member with no valid
    citation left is flagged rather than silently dropped.
    """
    publications = load_publications()
    publications_by_id = {
        str(row.pub_id): row for row in publications.itertuples(index=False)
    }
    evidence_by_member = _collect_member_evidence(
        team_draft, publications_by_id
    )

    assignment_by_id = {
        assignment.faculty_id: assignment
        for assignment in assignments.assignments
    }
    team_requirement_ids = {
        requirement.req_id for requirement in requirements
    }

    removed_citations: list[RemovedCitation] = []
    removed_requirements: list[RemovedRequirement] = []
    members_without_citations: list[str] = []
    verified_citation_count = 0
    members: list[TeamMember] = []

    for draft_member in team_draft.members:
        assignment = assignment_by_id.get(draft_member.faculty_id)
        if assignment is None:
            raise PipelineError(
                f"missing role assignment for {draft_member.faculty_id}"
            )

        allowed_pub_ids = set(
            evidence_by_member.get(draft_member.faculty_id, [])
        )
        valid_citations: list[str] = []
        member_removed_citations: list[str] = []

        for pub_id in assignment.cited_pub_ids:
            if pub_id in allowed_pub_ids:
                if pub_id not in valid_citations:
                    valid_citations.append(pub_id)
            else:
                member_removed_citations.append(pub_id)
                removed_citations.append(
                    RemovedCitation(
                        faculty_id=draft_member.faculty_id,
                        pub_id=pub_id,
                        reason="not in the evidence provided to the LLM",
                    )
                )

        evidence_req_ids = {
            score.req_id for score in draft_member.per_requirement
        }
        valid_requirements: list[str] = []
        for req_id in assignment.requirements_addressed:
            if (
                req_id in team_requirement_ids
                and req_id in evidence_req_ids
            ):
                if req_id not in valid_requirements:
                    valid_requirements.append(req_id)
            else:
                removed_requirements.append(
                    RemovedRequirement(
                        faculty_id=draft_member.faculty_id,
                        req_id=req_id,
                        reason=(
                            "requirement not in the team requirements or not "
                            "supported by this member's evidence"
                        ),
                    )
                )

        has_valid_citation = bool(valid_citations)
        if not has_valid_citation:
            members_without_citations.append(draft_member.faculty_id)
        verified_citation_count += len(valid_citations)

        members.append(
            TeamMember(
                **draft_member.model_dump(),
                role=assignment.role,
                justification=assignment.justification,
                cited_pub_ids=valid_citations,
                requirements_addressed=valid_requirements,
                grounding_removed_pub_ids=member_removed_citations,
                has_valid_citation=has_valid_citation,
            )
        )

    grounding = GroundingReport(
        removed_citations=removed_citations,
        removed_requirements=removed_requirements,
        members_without_citations=members_without_citations,
        verified_citations=verified_citation_count,
        unverified_citations_remaining=0,
    )
    return members, grounding


def _team_cache_key(
    team_draft: TeamDraft, requirements: list[Requirement]
) -> str:
    """Hash the deterministic inputs that define a final team.

    The prompt specifies opp_id + member ids + constraints. The requirements
    hash is included as well so a forced Phase 5 re-extraction cannot reuse
    justifications written against different requirement text.
    """
    payload = {
        "opp_id": team_draft.opp_id,
        "member_ids": [
            member.faculty_id for member in team_draft.members
        ],
        "exclude_ids": team_draft.constraints.exclude_ids,
        "require_ids": team_draft.constraints.require_ids,
        "extra_requirements": [
            requirement.model_dump(mode="json")
            for requirement in team_draft.constraints.extra_requirements
        ],
        "requirements_hash": _requirements_hash(requirements),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _team_cache_path(cache_key: str) -> Path:
    """Path of a cached final Team keyed by its deterministic hash."""
    return get_settings().cache_dir / "teams" / f"{cache_key}.json"


def build_team(
    opp_id: str | int,
    constraints: TeamConstraints | None = None,
    force: bool = False,
    reset_budget: bool = True,
) -> Team:
    """Run Phases 5-7 and return a validated, grounded Team.

    Phase 5 LLM work is reused from cache when present. The final Team is
    cached by the deterministic team key so repeated identical builds reuse the
    same roles and justifications. ``force=True`` bypasses only the final-team
    cache. ``reset_budget=False`` lets a chat turn keep its per-turn LLM cap
    across the rebuild.
    """
    opp_id = _validate_opp_id(opp_id)
    settings = get_settings()
    if reset_budget:
        reset_call_counter(settings.max_llm_calls_per_build)
    constraints = constraints or TeamConstraints()

    # Phase 5: ensure requirements and query phrasings exist. These are cached
    # after the first call, so normal rebuilds make no Phase 5 LLM calls.
    requirements = extract_requirements(opp_id, allow_llm=True)
    expand_queries(opp_id, requirements, allow_llm=True)

    # Phase 6: deterministic draft.
    draft = build_team_draft(opp_id, constraints)

    cache_key = _team_cache_key(draft, draft.requirements)
    cache_path = _team_cache_path(cache_key)

    if cache_path.exists() and not force:
        raw = _read_cache(cache_path)
        try:
            cached = TeamCache.model_validate(raw)
        except ValidationError as exc:
            raise PipelineError(
                f"cached team at {cache_path} is invalid: {exc}. "
                "Delete it or use --force."
            ) from exc
        if cached.cache_key != cache_key:
            raise PipelineError(
                f"cached team at {cache_path} has key {cached.cache_key!r}, "
                f"expected {cache_key!r}"
            )
        if cached.team.opp_id != opp_id:
            raise PipelineError(
                f"cached team at {cache_path} belongs to "
                f"{cached.team.opp_id!r}, not {opp_id!r}"
            )
        if cached.llm_model != settings.vt_arc_model:
            # Roles written by a different configured model are not reused;
            # fall through and regenerate them with the current model.
            pass
        else:
            return cached.team

    if not draft.members:
        # An empty team cannot have a PI or any citations. This is an edge case
        # for an empty roster/exclusion set, handled without an LLM call.
        grounding = GroundingReport(
            removed_citations=[],
            removed_requirements=[],
            members_without_citations=[],
            verified_citations=0,
            unverified_citations_remaining=0,
        )
        team = Team(
            opp_id=draft.opp_id,
            requirements=draft.requirements,
            members=[],
            uncovered_reqs=draft.uncovered_reqs,
            constraints=draft.constraints,
            grounding=grounding,
            llm_model=settings.vt_arc_model,
            created_at=datetime.now(timezone.utc),
        )
        cache = TeamCache(
            cache_key=cache_key,
            cached_at=datetime.now(timezone.utc),
            llm_model=settings.vt_arc_model,
            team=team,
        )
        _write_cache(cache_path, cache)
        return team

    # Phase 7: one role call, then deterministic grounding verification.
    assignments = assign_roles(draft, draft.requirements)
    members, grounding = verify_grounding(
        draft, draft.requirements, assignments
    )

    try:
        team = Team(
            opp_id=draft.opp_id,
            requirements=draft.requirements,
            members=members,
            uncovered_reqs=draft.uncovered_reqs,
            constraints=draft.constraints,
            grounding=grounding,
            llm_model=settings.vt_arc_model,
            created_at=datetime.now(timezone.utc),
        )
    except ValidationError as exc:
        raise PipelineError(
            f"final team validation failed: {exc}"
        ) from exc

    cache = TeamCache(
        cache_key=cache_key,
        cached_at=datetime.now(timezone.utc),
        llm_model=settings.vt_arc_model,
        team=team,
    )
    _write_cache(cache_path, cache)
    return team


def _print_draft(draft: TeamDraft, settings: Settings) -> None:
    """Print the LLM-free Phase 6 draft with selection and scores."""
    requirement_names = {
        requirement.req_id: requirement.short_name
        for requirement in draft.requirements
    }
    print(f"Opportunity: {draft.opp_id}")
    print(f"Requirements: {len(draft.requirements)}")
    print(f"Team members: {len(draft.members)}")

    for rank, member in enumerate(draft.members, start=1):
        print(
            f"\n{rank}. {member.name} ({member.department})  "
            f"overall={member.overall_score:.3f}  id={member.faculty_id}"
        )
        if member.selected_for_req_id:
            print(
                f"   selected for: {member.selected_for_req_id} "
                f"({requirement_names[member.selected_for_req_id]})"
            )
        else:
            print("   selected for: none (required or score-fill member)")
        for score in member.per_requirement:
            evidence = ", ".join(score.evidence_pub_ids)
            print(
                f"     {score.req_id}: final={score.score:.3f} "
                f"semantic={score.semantic_score:.3f} evidence={evidence}"
            )

    if draft.uncovered_reqs:
        print("\nUncovered requirements:")
        for req_id in draft.uncovered_reqs:
            print(f"  {req_id} ({requirement_names[req_id]})")
    else:
        print("\nUncovered requirements: none")

    print(
        f"\nLLM calls used this run: "
        f"{calls_used()}/{settings.max_llm_calls_per_build}"
    )
    print(f"Requirements cache: {_cache_path('requirements', draft.opp_id)}")
    print(f"Queries cache:      {_cache_path('queries', draft.opp_id)}")


def _print_team(team: Team, settings: Settings) -> None:
    """Print the final grounded Team and its audit report."""
    requirement_names = {
        requirement.req_id: requirement.short_name
        for requirement in team.requirements
    }
    print(f"Opportunity: {team.opp_id}")
    print(f"Requirements: {len(team.requirements)}")
    print(f"Team members: {len(team.members)}")

    for rank, member in enumerate(team.members, start=1):
        print(
            f"\n{rank}. {member.name} ({member.department})  "
            f"role={member.role}  overall={member.overall_score:.3f}  "
            f"id={member.faculty_id}"
        )
        if member.selected_for_req_id:
            print(
                f"   selected for: {member.selected_for_req_id} "
                f"({requirement_names[member.selected_for_req_id]})"
            )
        else:
            print("   selected for: none (required or score-fill member)")
        print(f"   justification: {member.justification}")
        print(
            "   cited pubs: "
            f"{', '.join(member.cited_pub_ids) or 'none'}"
        )
        print(
            "   requirements addressed: "
            f"{', '.join(member.requirements_addressed) or 'none'}"
        )
        if member.grounding_removed_pub_ids:
            print(
                "   removed citations: "
                f"{', '.join(member.grounding_removed_pub_ids)}"
            )

    if team.uncovered_reqs:
        print("\nUncovered requirements:")
        for req_id in team.uncovered_reqs:
            print(f"  {req_id} ({requirement_names[req_id]})")
    else:
        print("\nUncovered requirements: none")

    grounding = team.grounding
    print("\nGrounding report:")
    print(f"  verified citations: {grounding.verified_citations}")
    print(
        "  unverified citations remaining: "
        f"{grounding.unverified_citations_remaining}"
    )
    print(f"  removed citations: {len(grounding.removed_citations)}")
    for item in grounding.removed_citations:
        print(
            f"    {item.faculty_id} -> {item.pub_id}: {item.reason}"
        )
    print(
        f"  removed requirements: {len(grounding.removed_requirements)}"
    )
    for item in grounding.removed_requirements:
        print(
            f"    {item.faculty_id} -> {item.req_id}: {item.reason}"
        )
    print(
        "  members without valid citations: "
        f"{', '.join(grounding.members_without_citations) or 'none'}"
    )

    print(
        f"\nLLM calls used this run: "
        f"{calls_used()}/{settings.max_llm_calls_per_build}"
    )
    print(f"Team cache directory: {settings.cache_dir / 'teams'}")


def _main() -> None:
    """CLI: build the full grounded team by default, or an intermediate view."""
    parser = argparse.ArgumentParser(
        description=(
            "Build the full grounded team (default), or print the "
            "LLM-free Phase 6 draft / cached Phase 5 requirements."
        )
    )
    parser.add_argument("--opp", required=True, help="Grants.gov opportunity id.")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="FACULTY_ID",
        help="Exclude a faculty id (repeatable).",
    )
    parser.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="FACULTY_ID",
        help="Require a faculty id (repeatable).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--draft",
        action="store_true",
        help="Print the LLM-free Phase 6 TeamDraft only.",
    )
    mode.add_argument(
        "--show-requirements",
        action="store_true",
        help="Print the cached Phase 5 extraction only.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore the cached final Team (roles and justifications).",
    )
    args = parser.parse_args()

    settings = get_settings()
    reset_call_counter(settings.max_llm_calls_per_build)
    opp_id = _validate_opp_id(args.opp)
    constraints = TeamConstraints(
        exclude_ids=args.exclude,
        require_ids=args.require,
    )

    try:
        if args.show_requirements:
            requirements = extract_requirements(opp_id, allow_llm=False)
            queries = expand_queries(opp_id, requirements, allow_llm=False)
            print(f"Opportunity: {opp_id}")
            print(f"Requirements: {len(requirements)}")
            for requirement in requirements:
                print(
                    f"  {requirement.req_id} [{requirement.type}] "
                    f"{requirement.short_name}"
                )
                print(f"      {requirement.description}")
            print("\nQuery phrasings:")
            for req_id, phrasings in queries.items():
                print(f"  {req_id}:")
                for index, phrasing in enumerate(phrasings, start=1):
                    print(f"    {index}. {phrasing}")
            print(
                f"\nLLM calls used this run: "
                f"{calls_used()}/{settings.max_llm_calls_per_build}"
            )
            return

        if args.draft:
            draft = build_team_draft(opp_id, constraints)
            _print_draft(draft, settings)
            return

        team = build_team(opp_id, constraints, force=args.force)
    except (PipelineError, GrantsError, ValueError) as exc:
        raise SystemExit(f"Pipeline check failed: {exc}") from exc

    _print_team(team, settings)


if __name__ == "__main__":
    _main()
