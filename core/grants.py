"""Grants.gov harvester, local store, archive, and detail cache.

The API contract was verified against live ``search2`` and ``fetchOpportunity``
responses before these parsers were written. ``search2`` returns summary fields
only; award amounts and the full description come from ``fetchOpportunity``.

The local store is deliberately additive: solicitations that disappear from the
open set are moved to ``data/archive.json`` with an ``archived_at`` timestamp,
and archived records are never deleted.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests
from pydantic import ValidationError

from team_builder_submission_copy.core.config import get_settings
from team_builder_submission_copy.core.models import (
    ArchivedSolicitation,
    ArchiveStore,
    RefreshReport,
    SolicitationDetail,
    SolicitationStore,
    SolicitationSummary,
)

# Verified live against https://api.grants.gov/v1/api/search2 on 2026-10-20.
SEARCH_URL = "https://api.grants.gov/v1/api/search2"
FETCH_URL = "https://api.grants.gov/v1/api/fetchOpportunity"
OPEN_STATUSES = "forecasted|posted"

# 1000 fits comfortably within the API's observed row limit (2000 returned all
# 1468 open records), while still exercising real pagination.
PAGE_SIZE = 1000
TIMEOUT_SECONDS = 30
HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": "vt-grants-team-builder/0.1",
}


class GrantsError(RuntimeError):
    """Base class for clear, user-facing Grants.gov failures."""


class GrantsNetworkError(GrantsError):
    """The request could not reach Grants.gov or timed out."""


class GrantsHTTPError(GrantsError):
    """Grants.gov returned a non-200 HTTP status."""


class GrantsAPIError(GrantsError):
    """Grants.gov returned a non-zero application error code."""


class GrantsResponseError(GrantsError):
    """Grants.gov returned malformed or unexpected JSON."""


class GrantsValidationError(GrantsError):
    """A live or cached record did not match our Pydantic schema."""


class GrantsCacheError(GrantsError):
    """A local JSON file could not be read, written, or validated."""


def _normalize_opp_id(opp_id: str | int | None) -> str:
    """Return a validated numeric opportunity id as a string.

    The API uses numeric ids. Rejecting anything else also prevents a caller
    from using ``../`` or another path fragment in the cache filename.
    """
    if opp_id is None:
        raise ValueError("opportunity id is missing")
    value = str(opp_id).strip()
    if not value or not value.isdigit():
        raise ValueError(f"invalid opportunity id: {opp_id!r}")
    return value


def _opp_sort_key(opp_id: str) -> tuple[int, int | str]:
    """Sort numeric ids numerically, with a string fallback for safety."""
    return (0, int(opp_id)) if opp_id.isdigit() else (1, opp_id)


def _required_text(mapping: dict[str, Any], key: str) -> str:
    """Read a required, non-empty string field from an API mapping."""
    value = mapping.get(key)
    if value is None:
        raise ValueError(f"missing required field {key!r}")
    text = str(value).strip()
    if not text:
        raise ValueError(f"empty required field {key!r}")
    return text


def _optional_text(value: Any) -> str | None:
    """Return a stripped string, or None for missing/empty values."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _to_float(value: Any) -> float | None:
    """Parse an amount that may be numeric, a numeric string, or 'none'."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text or text.lower() in {"none", "n/a", "na", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _to_int(value: Any) -> int | None:
    """Parse a count that may be numeric, a numeric string, or 'none'."""
    number = _to_float(value)
    return int(number) if number is not None else None


def _parse_date(value: Any) -> date | None:
    """Parse every date format observed in the two Grants.gov endpoints.

    Observed search2 values are ``MM/DD/YYYY`` (or empty). Observed detail
    values are ``YYYY-MM-DD-HH-MM-SS`` plus a long human display string such as
    ``Nov 21, 2024 12:00:00 AM EST``. Unknown values become None rather than
    crashing an entire refresh; the untouched value remains in ``raw``.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "n/a", "na", "null"}:
        return None

    # Detail ``*DateStr`` format: 2024-11-21-00-00-00.
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            pass

    # search2 format: 11/21/2024.
    try:
        return datetime.strptime(text, "%m/%d/%Y").date()
    except ValueError:
        pass

    # Long detail format: Nov 21, 2024 12:00:00 AM EST.
    match = re.match(r"([A-Za-z]{3}\s+\d{1,2},\s+\d{4})", text)
    if match:
        try:
            return datetime.strptime(match.group(1), "%b %d, %Y").date()
        except ValueError:
            pass

    return None


def _sorted_unique_strings(values: Any) -> list[str]:
    """Normalize an API list of scalars into a deterministic string list."""
    if not isinstance(values, (list, tuple, set)):
        return []
    cleaned = {str(value).strip() for value in values if value is not None}
    return sorted(value for value in cleaned if value)


def _html_to_text(value: Any) -> str:
    """Turn the HTML synopsis into readable text while preserving all words."""
    if value is None:
        return ""
    text = re.sub(r"(?is)<[^>]+>", " ", str(value))
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _option_descriptions(values: Any) -> list[str]:
    """Extract sorted, de-duplicated descriptions from API option objects.

    The API returns applicantTypes/funding lists in a varying order, so sorting
    by option id is what makes repeated refreshes byte-for-byte comparable.
    """
    if not isinstance(values, list):
        return []

    pairs: list[tuple[str, str]] = []
    for item in values:
        if not isinstance(item, dict):
            continue
        description = str(item.get("description") or "").strip()
        if not description:
            continue
        pairs.append((str(item.get("id") or ""), description))

    pairs.sort(key=lambda pair: (pair[0], pair[1]))

    result: list[str] = []
    seen: set[str] = set()
    for _, description in pairs:
        if description not in seen:
            seen.add(description)
            result.append(description)
    return result


def _cfda_numbers(values: Any) -> list[str]:
    """Extract sorted CFDA numbers from the detail ``cfdas`` list."""
    if not isinstance(values, list):
        return []
    numbers = {
        str(item.get("cfdaNumber")).strip()
        for item in values
        if isinstance(item, dict) and item.get("cfdaNumber") is not None
    }
    return sorted(number for number in numbers if number)


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST JSON to Grants.gov and convert every failure into a clear error."""
    try:
        response = requests.post(
            url,
            json=payload,
            headers=HEADERS,
            timeout=TIMEOUT_SECONDS,
        )
    except requests.Timeout as exc:
        raise GrantsNetworkError(
            f"Grants.gov did not respond within {TIMEOUT_SECONDS}s: {url}"
        ) from exc
    except requests.RequestException as exc:
        raise GrantsNetworkError(f"Network error calling {url}: {exc}") from exc

    if response.status_code != 200:
        snippet = response.text[:500].replace("\n", " ")
        raise GrantsHTTPError(
            f"Grants.gov returned HTTP {response.status_code} for {url}: {snippet}"
        )

    try:
        body = response.json()
    except ValueError as exc:
        snippet = response.text[:500].replace("\n", " ")
        raise GrantsResponseError(
            f"Grants.gov returned non-JSON content for {url}: {snippet}"
        ) from exc

    if not isinstance(body, dict):
        raise GrantsResponseError(f"Grants.gov returned a non-object for {url}")

    errorcode = body.get("errorcode")
    if errorcode not in (None, 0, "0"):
        raise GrantsAPIError(
            f"Grants.gov API error {errorcode} for {url}: {body.get('msg')}"
        )
    return body


def _summary_from_hit(hit: Any) -> SolicitationSummary:
    """Validate one search2 hit and normalize it into a summary model."""
    if not isinstance(hit, dict):
        raise GrantsValidationError(f"search2 hit is not an object: {hit!r}")
    try:
        return SolicitationSummary(
            opp_id=_normalize_opp_id(hit.get("id")),
            number=_required_text(hit, "number"),
            title=_required_text(hit, "title"),
            agency_code=_required_text(hit, "agencyCode"),
            agency=_required_text(hit, "agency"),
            open_date=_parse_date(hit.get("openDate")),
            close_date=_parse_date(hit.get("closeDate")),
            status=_required_text(hit, "oppStatus"),
            doc_type=_required_text(hit, "docType"),
            cfda_list=_sorted_unique_strings(hit.get("cfdaList")),
        )
    except (ValidationError, ValueError) as exc:
        raise GrantsValidationError(
            f"search2 returned an invalid hit: {json.dumps(hit, default=str)[:800]}"
        ) from exc


def _detail_from_payload(payload: Any) -> SolicitationDetail:
    """Normalize a fetchOpportunity ``data`` object into a detail model."""
    if not isinstance(payload, dict):
        raise GrantsValidationError(
            f"fetchOpportunity data is not an object: {type(payload).__name__}"
        )

    # A detail payload contains either a forecast section or a synopsis
    # section. Prefer the section named by docType when both are present.
    doc_type = str(payload.get("docType") or "").strip()
    if doc_type == "synopsis" and isinstance(payload.get("synopsis"), dict):
        section = payload["synopsis"]
    elif doc_type == "forecast" and isinstance(payload.get("forecast"), dict):
        section = payload["forecast"]
    elif isinstance(payload.get("synopsis"), dict):
        doc_type = "synopsis"
        section = payload["synopsis"]
    elif isinstance(payload.get("forecast"), dict):
        doc_type = "forecast"
        section = payload["forecast"]
    else:
        raise GrantsValidationError(
            "fetchOpportunity payload contains neither a synopsis nor a forecast"
        )

    agency_details = payload.get("agencyDetails")
    if not isinstance(agency_details, dict):
        agency_details = section.get("agencyDetails")
    if not isinstance(agency_details, dict):
        agency_details = {}

    top_details = payload.get("topAgencyDetails")
    if not isinstance(top_details, dict):
        top_details = section.get("topAgencyDetails")
    if not isinstance(top_details, dict):
        top_details = {}

    category_details = payload.get("opportunityCategory")
    if not isinstance(category_details, dict):
        category_details = {}

    try:
        opp_id = _normalize_opp_id(payload.get("id") or section.get("opportunityId"))

        # The *DateStr fields are the machine-readable forms. The fallbacks
        # cover the forecast fields that have no synopsis equivalent.
        posting_raw = section.get("postingDateStr") or section.get("postingDate")
        response_raw = (
            section.get("responseDateStr")
            or section.get("responseDate")
            or section.get("estApplicationResponseDateStr")
            or section.get("estApplicationResponseDate")
        )
        archive_raw = section.get("archiveDateStr") or section.get("archiveDate")

        description_raw = section.get("synopsisDesc") or section.get("forecastDesc")

        return SolicitationDetail(
            opp_id=opp_id,
            number=_required_text(payload, "opportunityNumber"),
            title=_required_text(payload, "opportunityTitle"),
            agency_code=(
                _optional_text(payload.get("owningAgencyCode"))
                or _optional_text(section.get("agencyCode"))
                or _optional_text(agency_details.get("agencyCode"))
                or ""
            ),
            agency_name=(
                _optional_text(agency_details.get("agencyName"))
                or _optional_text(section.get("agencyName"))
                or ""
            ),
            top_agency_code=_optional_text(
                top_details.get("topAgencyCode") or top_details.get("agencyCode")
            ),
            top_agency_name=_optional_text(top_details.get("agencyName")),
            doc_type=doc_type,
            status="posted" if doc_type == "synopsis" else "forecasted",
            category=_optional_text(category_details.get("description")),
            posting_date=_parse_date(posting_raw),
            response_date=_parse_date(response_raw),
            archive_date=_parse_date(archive_raw),
            award_ceiling=_to_float(section.get("awardCeiling")),
            award_floor=_to_float(section.get("awardFloor")),
            estimated_funding=_to_float(section.get("estimatedFunding")),
            number_of_awards=_to_int(section.get("numberOfAwards")),
            description=_html_to_text(description_raw),
            eligibility_description=(
                _html_to_text(section.get("applicantEligibilityDesc")) or None
            ),
            applicant_types=_option_descriptions(section.get("applicantTypes")),
            funding_instruments=_option_descriptions(section.get("fundingInstruments")),
            funding_categories=_option_descriptions(
                section.get("fundingActivityCategories")
            ),
            cfda_numbers=_cfda_numbers(payload.get("cfdas")),
            contact_name=_optional_text(section.get("agencyContactName")),
            contact_email=_optional_text(section.get("agencyContactEmail")),
            contact_phone=_optional_text(section.get("agencyContactPhone")),
            link=f"https://www.grants.gov/search-results-detail/{opp_id}",
            raw=payload,
        )
    except (ValidationError, ValueError) as exc:
        raise GrantsValidationError(
            "fetchOpportunity returned a payload that does not match the schema"
        ) from exc


def _fetch_all_open_hits() -> list[dict[str, Any]]:
    """Page through search2 until every open opportunity has been collected."""
    hits: list[dict[str, Any]] = []
    start = 0

    while True:
        body = _post_json(
            SEARCH_URL,
            {
                "oppStatuses": OPEN_STATUSES,
                "rows": PAGE_SIZE,
                "startRecordNum": start,
            },
        )
        data = body.get("data")
        if not isinstance(data, dict):
            raise GrantsResponseError("search2 response is missing its data object")

        page = data.get("oppHits")
        if page is None:
            page = []
        if not isinstance(page, list):
            raise GrantsResponseError("search2 oppHits is not a list")
        if not page:
            break

        hits.extend(page)
        start += len(page)

        try:
            hit_count = int(data.get("hitCount") or 0)
        except (TypeError, ValueError):
            hit_count = 0
        if hit_count and start >= hit_count:
            break

    return hits


def _cache_path(opp_id: str) -> Path:
    """Path of the cached fetchOpportunity payload for one opportunity."""
    return get_settings().cache_dir / "opportunities" / f"{opp_id}.json"


def _read_json(path: Path) -> Any | None:
    """Read a local JSON file, or return None when it does not exist."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GrantsCacheError(f"could not read {path}: {exc}") from exc


def _write_json(path: Path, payload: Any) -> None:
    """Atomically replace a JSON file so a crash cannot leave a partial store."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except OSError as exc:
        raise GrantsCacheError(f"could not write {path}: {exc}") from exc


def load_solicitations() -> SolicitationStore | None:
    """Read and validate ``data/solicitations.json``; None before first refresh."""
    path = get_settings().data_dir / "solicitations.json"
    raw = _read_json(path)
    if raw is None:
        return None
    try:
        return SolicitationStore.model_validate(raw)
    except ValidationError as exc:
        raise GrantsCacheError(f"{path} does not match the store schema: {exc}") from exc


def load_archive() -> ArchiveStore:
    """Read and validate ``data/archive.json``; empty when it does not exist."""
    path = get_settings().data_dir / "archive.json"
    raw = _read_json(path)
    if raw is None:
        return ArchiveStore()
    try:
        return ArchiveStore.model_validate(raw)
    except ValidationError as exc:
        raise GrantsCacheError(f"{path} does not match the archive schema: {exc}") from exc


def get_detail(opp_id: str | int, force: bool = False) -> SolicitationDetail:
    """Return a validated opportunity detail, using the local cache when present.

    ``force=True`` bypasses the cache and refreshes it from Grants.gov.
    """
    opp_id = _normalize_opp_id(opp_id)
    path = _cache_path(opp_id)

    if path.exists() and not force:
        cached = _read_json(path)
        if not isinstance(cached, dict):
            raise GrantsCacheError(f"cached detail at {path} is not an object")
        # Accept the documented wrapper and, defensively, a bare payload.
        payload = cached.get("payload") if isinstance(cached.get("payload"), dict) else cached
        try:
            detail = _detail_from_payload(payload)
        except GrantsValidationError as exc:
            raise GrantsCacheError(f"cached detail at {path} is invalid: {exc}") from exc
        if detail.opp_id != opp_id:
            raise GrantsCacheError(
                f"cached detail at {path} is for opportunity {detail.opp_id}, "
                f"not {opp_id}"
            )
        return detail

    body = _post_json(FETCH_URL, {"opportunityId": opp_id})
    payload = body.get("data")
    if not isinstance(payload, dict):
        raise GrantsResponseError(
            f"fetchOpportunity for {opp_id} is missing its data object"
        )

    detail = _detail_from_payload(payload)
    if detail.opp_id != opp_id:
        raise GrantsResponseError(
            f"fetchOpportunity returned opportunity {detail.opp_id} for {opp_id}"
        )

    _write_json(
        path,
        {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "opportunity_id": opp_id,
            "payload": payload,
        },
    )
    return detail


def refresh() -> RefreshReport:
    """Refresh the open-solicitation store and archive anything no longer open.

    The write happens only after every page has been fetched and validated, so
    a mid-refresh network failure leaves the previous complete store intact.
    """
    settings = get_settings()
    refreshed_at = datetime.now(timezone.utc)

    hits = _fetch_all_open_hits()

    # De-duplicate by opportunity id. The first occurrence wins, which makes
    # the result deterministic if the API returns an overlapping page.
    current_by_id: dict[str, SolicitationSummary] = {}
    for hit in hits:
        summary = _summary_from_hit(hit)
        current_by_id.setdefault(summary.opp_id, summary)

    current = sorted(
        current_by_id.values(), key=lambda item: _opp_sort_key(item.opp_id)
    )

    previous_store = load_solicitations()
    previous = (
        {item.opp_id: item for item in previous_store.solicitations}
        if previous_store is not None
        else {}
    )

    archive_store = load_archive()
    archived = {item.opp_id: item for item in archive_store.archived}

    # Preserve every record: previous open opportunities that are absent from
    # this refresh move to the archive exactly once, with the first archive time.
    newly_archived = 0
    for opp_id, summary in sorted(
        previous.items(), key=lambda item: _opp_sort_key(item[0])
    ):
        if opp_id in current_by_id or opp_id in archived:
            continue
        archived[opp_id] = ArchivedSolicitation(
            **summary.model_dump(), archived_at=refreshed_at
        )
        newly_archived += 1

    store = SolicitationStore(
        refreshed_at=refreshed_at,
        opp_statuses=OPEN_STATUSES,
        count=len(current),
        solicitations=current,
    )
    archive = ArchiveStore(
        archived=sorted(archived.values(), key=lambda item: _opp_sort_key(item.opp_id))
    )

    # Write the archive first: if the second write fails, the previous
    # solicitations.json still contains the records, so nothing is lost.
    _write_json(settings.data_dir / "archive.json", archive.model_dump(mode="json"))
    _write_json(
        settings.data_dir / "solicitations.json", store.model_dump(mode="json")
    )

    current_ids = set(current_by_id)
    previous_ids = set(previous)
    return RefreshReport(
        open_count=len(current),
        new_count=len(current_ids - previous_ids),
        still_open_count=len(current_ids & previous_ids),
        newly_archived=newly_archived,
        archived_total=len(archive.archived),
        refreshed_at=refreshed_at,
    )


def _main() -> None:
    """Phase 1 done check: refresh, print counts, and fetch one detail."""
    parser = argparse.ArgumentParser(
        description="Refresh open Grants.gov solicitations and fetch one detail."
    )
    parser.add_argument(
        "--opp-id",
        help="Opportunity id to fetch; defaults to the first open solicitation.",
    )
    args = parser.parse_args()

    try:
        report = refresh()
        print("Refresh complete:")
        print(f"  open solicitations:  {report.open_count}")
        print(f"  new since last run:  {report.new_count}")
        print(f"  still open:          {report.still_open_count}")
        print(f"  newly archived:      {report.newly_archived}")
        print(f"  archive total:       {report.archived_total}")
        print(f"  refreshed at:        {report.refreshed_at.isoformat()}")

        store = load_solicitations()
        if store is None or not store.solicitations:
            print("\nNo open solicitations available; skipping detail fetch.")
            return

        opp_id = args.opp_id or store.solicitations[0].opp_id
        print(f"\nFetching detail for opportunity {opp_id}...")
        detail = get_detail(opp_id)
        print(f"  number:              {detail.number}")
        print(f"  title:               {detail.title}")
        print(f"  agency:              {detail.agency_name}")
        print(f"  doc type / status:   {detail.doc_type} / {detail.status}")
        print(f"  posting date:        {detail.posting_date}")
        print(f"  response date:       {detail.response_date}")
        print(f"  award ceiling/floor: {detail.award_ceiling} / {detail.award_floor}")
        print(f"  estimated funding:   {detail.estimated_funding}")
        print(f"  description chars:   {len(detail.description)}")
        print(f"  cache:               {_cache_path(opp_id)}")
    except (GrantsError, ValueError) as exc:
        raise SystemExit(f"Phase 1 check failed: {exc}") from exc


if __name__ == "__main__":
    _main()
