"""Faculty and publication loading with deterministic metrics.

The source interface is deliberately independent of the CSV implementation so
Phase 9 can add the Elsevier/Scopus source without changing downstream code.

Verified join: ``publications.csv['Author(s) ID']`` (a semicolon-separated list)
maps to ``authors.csv['Scopus ID']``. One Scopus id, 56940337900, is shared by
two roster members; those papers are attributed by matching the surname in
``Author full names`` first, then the given name. The given-name fallback is
needed for the observed name change "Ryan, Anne G." -> "Driscoll, Anne R.".
If neither match identifies exactly one roster member, the paper is not
credited to either person and the occurrence is counted in the join stats.

Prestige: publications.csv has no CiteScore, SNIP, SJR, or quartile column.
authors.csv does have ``Top Journal Quartile %``, so that author-level field is
used as the per-faculty prestige metric. It is a percentile of the author's
publications in top-quartile journals, not a per-publication score.

Elsevier source: the key is limited to 20,000 requests/week, while a full live
rebuild would need ~20,000 abstract calls plus author searches. The Elsevier
implementation therefore uses live Scopus Search for current metadata and
author ids, uses publications.csv as the cached abstract/keyword snapshot, and
calls Abstract Retrieval only for EIDs absent from that snapshot. Every live
Search and Abstract response is cached under data/cache/elsevier/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import requests

from team_builder_submission_copy.core.config import get_settings

# "Last 5 years" is anchored to the newest publication year in the corpus so
# metrics do not silently change just because the wall clock advances.
RECENT_WINDOW_YEARS = 5


class FacultyDataError(RuntimeError):
    """Raised when faculty or publication data is missing or malformed."""


class FacultyDataSource(Protocol):
    """Interface every faculty data source must implement."""

    def load_faculty(self) -> pd.DataFrame:
        """Return CoS faculty with deterministic, unique faculty ids."""

    def load_publications(self) -> pd.DataFrame:
        """Return publications with CoS faculty ids attached."""

    def faculty_metrics(self) -> pd.DataFrame:
        """Return per-faculty raw metrics and 0-1 percentile ranks."""


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read a source CSV with the BOM stripped and clear errors on failure."""
    if not path.exists():
        raise FacultyDataError(f"missing data file: {path}")
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise FacultyDataError(f"could not read {path}: {exc}") from exc


def _require_columns(frame: pd.DataFrame, required: set[str], path: Path) -> None:
    """Fail clearly if a source file no longer has the expected schema."""
    missing = required - set(frame.columns)
    if missing:
        raise FacultyDataError(
            f"{path} is missing required columns: {sorted(missing)}"
        )


def _clean_scopus_id(value: Any) -> str | None:
    """Normalize a Scopus id that may be an int or a numeric string."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    match = re.fullmatch(r"(\d+)(?:\.0+)?", text)
    return match.group(1) if match else None


def _parse_author_ids(value: Any) -> list[str]:
    """Split the semicolon-delimited ``Author(s) ID`` string into ids."""
    if value is None:
        return []
    result: list[str] = []
    for token in str(value).split(";"):
        cleaned = _clean_scopus_id(token)
        if cleaned is not None and cleaned not in result:
            result.append(cleaned)
    return result


def _parse_author_names(value: Any) -> dict[str, tuple[str, str]]:
    """Map Scopus id -> (surname, given name) from ``Author full names``.

    The observed format is ``Surname, Given (123456789); ...``. The surname is
    used first to disambiguate the one duplicated Scopus id; the given name is
    a fallback for the observed Ryan -> Driscoll name change.
    """
    if value is None:
        return {}
    result: dict[str, tuple[str, str]] = {}
    for match in re.finditer(r"([^;()]+?)\s*\((\d+)\)", str(value)):
        full_name = match.group(1).strip().strip(",;")
        author_id = match.group(2)
        if not full_name:
            continue
        if "," in full_name:
            surname, given = full_name.split(",", 1)
        else:
            surname, given = full_name, ""
        surname = surname.strip().casefold()
        if surname and author_id not in result:
            result[author_id] = (surname, given.strip())
    return result


def _surname(name: Any) -> str:
    """Return the case-folded surname from a roster Author value."""
    return str(name).split(",")[0].strip().casefold()


def _first_token(value: Any) -> str:
    """Return the first alphabetic token of a given-name string."""
    match = re.match(r"([^\W\d_]+)", str(value).strip(), flags=re.UNICODE)
    return match.group(1).casefold() if match else ""


def _first_name(name: Any) -> str:
    """Return the case-folded given name from a roster Author value."""
    text = str(name)
    if "," not in text:
        return ""
    return _first_token(text.split(",", 1)[1])


def _text_or_empty(value: Any) -> str:
    """Convert a pandas scalar to stripped text, with NA becoming empty."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _slugify(value: Any) -> str:
    """Make a stable ASCII slug for disambiguated faculty ids."""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "unknown"


def _assign_faculty_ids(frame: pd.DataFrame) -> pd.Series:
    """Give every roster row a unique id.

    Normal faculty use their Scopus id. Only people who share a Scopus id get a
    ``<id>:<name-slug>`` suffix, which keeps the common case readable while
    preventing their publication metrics from being merged.
    """
    counts = frame["scopus_id"].value_counts()
    duplicated_ids = set(counts[counts > 1].index)

    ids: list[str] = []
    for scopus_id, name in zip(frame["scopus_id"], frame["name"]):
        if scopus_id in duplicated_ids:
            ids.append(f"{scopus_id}:{_slugify(name)}")
        else:
            ids.append(str(scopus_id))

    series = pd.Series(ids, index=frame.index, dtype="string")
    if series.duplicated().any():
        duplicates = sorted(series[series.duplicated()].tolist())
        raise FacultyDataError(f"duplicate faculty ids generated: {duplicates}")
    return series


def _merge_keywords(author_keywords: Any, index_keywords: Any) -> str:
    """Merge the two keyword columns into one deterministic string."""
    values: dict[str, str] = {}
    for value in (author_keywords, index_keywords):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        for token in str(value).split(";"):
            cleaned = token.strip()
            if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
                continue
            # Keep the first spelling seen for each case-insensitive keyword.
            values.setdefault(cleaned.casefold(), cleaned)
    return "; ".join(sorted(values.values(), key=str.casefold))


def _percentile_rank(series: pd.Series) -> pd.Series:
    """Map values to 0-1 by average percentile rank across valid rows.

    The minimum valid value maps to 0.0 and the maximum to 1.0. Ties share the
    average rank. Missing values stay missing; callers can distinguish them
    with the accompanying ``has_*`` flags rather than silently imputing data.
    """
    numeric = pd.to_numeric(series, errors="coerce").astype("Float64")
    result = pd.Series(pd.NA, index=series.index, dtype="Float64")

    valid = numeric.notna()
    count = int(valid.sum())
    if count == 0:
        return result
    if count == 1:
        result.loc[valid] = 1.0
        return result

    ranks = numeric[valid].rank(method="average")
    result.loc[valid] = (ranks - 1.0) / (count - 1.0)
    return result


class CSVFacultySource:
    """Faculty and publication source backed by the two local CSV exports."""

    def __init__(
        self,
        authors_path: Path | None = None,
        publications_path: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.authors_path = authors_path or settings.data_dir / "authors.csv"
        self.publications_path = (
            publications_path or settings.data_dir / "publications.csv"
        )

    def load_faculty(self) -> pd.DataFrame:
        """Load only College of Science faculty and normalize their metrics."""
        raw = _read_csv(self.authors_path)
        _require_columns(
            raw,
            {
                "Author",
                "Scopus ID",
                "H-Index",
                "H5 Index",
                "Scholarly Output",
                "Citation Count",
                "Corporate Collaboration %",
                "International Collaboration %",
                "Top Journal Quartile %",
                "Gender",
                "Appointment Type",
                "Class Description",
                "Rank",
                "Tenure",
                "College",
                "Department",
                "Functional Title",
                "Hire Date",
            },
            self.authors_path,
        )

        # The roster is already CoS-only today, but keep the filter explicit so
        # adding another college later cannot leak non-CoS faculty into scoring.
        cos = raw[
            raw["College"].astype("string").str.strip().str.casefold()
            == "college of science"
        ].copy()
        if cos.empty:
            raise FacultyDataError(
                f"{self.authors_path} contains no College of Science faculty"
            )

        frame = pd.DataFrame(
            {
                "scopus_id": cos["Scopus ID"].map(_clean_scopus_id),
                "name": cos["Author"].astype("string").str.strip(),
                "college": cos["College"].astype("string").str.strip(),
                "department": cos["Department"].astype("string").str.strip(),
                "rank": cos["Rank"].astype("string").str.strip(),
                "tenure": cos["Tenure"].astype("string").str.strip(),
                "appointment_type": cos["Appointment Type"]
                .astype("string")
                .str.strip(),
                "class_description": cos["Class Description"]
                .astype("string")
                .str.strip(),
                "functional_title": cos["Functional Title"]
                .astype("string")
                .str.strip(),
                "gender": cos["Gender"].astype("string").str.strip(),
                "hire_date": pd.to_datetime(cos["Hire Date"], errors="coerce"),
                "h_index": pd.to_numeric(cos["H-Index"], errors="coerce").astype(
                    "Int64"
                ),
                "h5_index": pd.to_numeric(cos["H5 Index"], errors="coerce").astype(
                    "Int64"
                ),
                "scholarly_output": pd.to_numeric(
                    cos["Scholarly Output"], errors="coerce"
                ).astype("Int64"),
                "citation_count": pd.to_numeric(
                    cos["Citation Count"], errors="coerce"
                ).astype("Int64"),
                "corporate_collaboration_pct": pd.to_numeric(
                    cos["Corporate Collaboration %"], errors="coerce"
                ).astype("Float64"),
                "international_collaboration_pct": pd.to_numeric(
                    cos["International Collaboration %"], errors="coerce"
                ).astype("Float64"),
                "top_journal_quartile_pct": pd.to_numeric(
                    cos["Top Journal Quartile %"], errors="coerce"
                ).astype("Float64"),
            }
        )

        if frame["scopus_id"].isna().any():
            bad = frame.loc[frame["scopus_id"].isna(), "name"].tolist()
            raise FacultyDataError(
                f"CoS faculty rows without a valid Scopus id: {bad[:10]}"
            )
        if frame["name"].isna().any():
            raise FacultyDataError("CoS faculty rows without an Author name")

        frame.insert(0, "faculty_id", _assign_faculty_ids(frame))

        return (
            frame.sort_values("faculty_id", kind="mergesort")
            .reset_index(drop=True)
        )

    def _load_publications(self, faculty: pd.DataFrame) -> pd.DataFrame:
        """Join publications to the supplied faculty roster.

        ``faculty`` is passed in so ``faculty_metrics`` does not reread the
        authors file. The join uses Scopus ids, with surname disambiguation for
        the one duplicated id.
        """
        raw = _read_csv(self.publications_path, low_memory=False)
        _require_columns(
            raw,
            {
                "Author(s) ID",
                "Author full names",
                "Title",
                "Year",
                "Source title",
                "Cited by",
                "Abstract",
                "Author Keywords",
                "Index Keywords",
                "EID",
                "DOI",
                "Document Type",
            },
            self.publications_path,
        )

        # Map each Scopus id to the roster rows that carry it. Most ids have a
        # single row; the duplicate id has two and needs name disambiguation.
        faculty_by_scopus: dict[str, list[Any]] = {}
        for row in faculty.itertuples(index=False):
            faculty_by_scopus.setdefault(str(row.scopus_id), []).append(row)
        duplicated_scopus_ids = {
            scopus_id
            for scopus_id, rows in faculty_by_scopus.items()
            if len(rows) > 1
        }

        raw_ids = raw["Author(s) ID"].map(_parse_author_ids)
        raw_names = raw["Author full names"].map(_parse_author_names)

        mapped_author_ids: list[list[str]] = []
        shared_id_occurrences = 0
        resolved_by_surname = 0
        resolved_by_given_name = 0
        unresolved_shared_id_occurrences = 0

        for ids, name_map in zip(raw_ids, raw_names):
            mapped: set[str] = set()
            for scopus_id in ids:
                roster_rows = faculty_by_scopus.get(scopus_id)
                if not roster_rows:
                    continue

                if scopus_id not in duplicated_scopus_ids:
                    mapped.add(str(roster_rows[0].faculty_id))
                    continue

                # Shared id: match the surname first. If the person changed
                # names (Ryan -> Driscoll), fall back to the given name.
                shared_id_occurrences += 1
                paper_name = name_map.get(scopus_id)
                if paper_name is None:
                    unresolved_shared_id_occurrences += 1
                    continue

                paper_surname, paper_given = paper_name
                surname_matches = [
                    row
                    for row in roster_rows
                    if _surname(row.name) == paper_surname
                ]
                if len(surname_matches) == 1:
                    mapped.add(str(surname_matches[0].faculty_id))
                    resolved_by_surname += 1
                    continue
                if len(surname_matches) > 1:
                    # More than one surname match is genuinely ambiguous.
                    unresolved_shared_id_occurrences += 1
                    continue

                paper_first_name = _first_token(paper_given)
                given_name_matches = [
                    row
                    for row in roster_rows
                    if _first_name(row.name) == paper_first_name
                ]
                if paper_first_name and len(given_name_matches) == 1:
                    mapped.add(str(given_name_matches[0].faculty_id))
                    resolved_by_given_name += 1
                else:
                    unresolved_shared_id_occurrences += 1

            mapped_author_ids.append(sorted(mapped))

        frame = pd.DataFrame(
            {
                "pub_id": raw["EID"].astype("string").str.strip(),
                "title": raw["Title"].astype("string").str.strip(),
                "abstract": raw["Abstract"].astype("string"),
                "year": pd.to_numeric(raw["Year"], errors="coerce").astype("Int64"),
                "journal": raw["Source title"].astype("string").str.strip(),
                "citations": pd.to_numeric(raw["Cited by"], errors="coerce")
                .fillna(0)
                .astype("Int64"),
                "keywords": [
                    _merge_keywords(author_keywords, index_keywords)
                    for author_keywords, index_keywords in zip(
                        raw["Author Keywords"], raw["Index Keywords"]
                    )
                ],
                "author_ids": mapped_author_ids,
                "doi": raw["DOI"].astype("string").str.strip(),
                "document_type": raw["Document Type"].astype("string").str.strip(),
            }
        )

        if frame["pub_id"].isna().any() or (frame["pub_id"] == "").any():
            raise FacultyDataError("publication rows without an EID/pub_id")
        if frame["pub_id"].duplicated().any():
            duplicates = sorted(
                frame.loc[frame["pub_id"].duplicated(), "pub_id"].tolist()
            )
            raise FacultyDataError(
                f"publication EIDs are not unique: {duplicates[:10]}"
            )

        # A paper with no attributable CoS author is outside this app's corpus.
        frame = frame[frame["author_ids"].map(bool)].copy()
        frame = frame.sort_values("pub_id", kind="mergesort").reset_index(drop=True)

        represented = {
            faculty_id for ids in frame["author_ids"] for faculty_id in ids
        }
        roster_ids = set(faculty["faculty_id"].astype(str))

        frame.attrs["join_stats"] = {
            "source_rows": int(len(raw)),
            "source_missing_abstracts": int(raw["Abstract"].isna().sum()),
            "publications_with_cos_authors": int(len(frame)),
            "shared_scopus_ids": sorted(duplicated_scopus_ids),
            "shared_id_occurrences": int(shared_id_occurrences),
            "resolved_shared_id_by_surname": int(resolved_by_surname),
            "resolved_shared_id_by_given_name": int(resolved_by_given_name),
            "resolved_shared_id_occurrences": int(
                resolved_by_surname + resolved_by_given_name
            ),
            "unresolved_shared_id_occurrences": int(
                unresolved_shared_id_occurrences
            ),
            "unique_cos_faculty_ids": int(len(represented)),
            "roster_faculty_without_publications": int(
                len(roster_ids - represented)
            ),
        }
        return frame

    def load_publications(self) -> pd.DataFrame:
        """Load publications and attach the CoS faculty ids on each paper."""
        return self._load_publications(self.load_faculty())

    def faculty_metrics(self) -> pd.DataFrame:
        """Compute per-faculty publication metrics and percentile ranks."""
        faculty = self.load_faculty()
        publications = self._load_publications(faculty)
        if publications.empty:
            raise FacultyDataError(
                "no publications with a CoS author were found; check the "
                "configured faculty source data"
            )

        years = publications["year"].dropna()
        snapshot_year = int(years.max()) if not years.empty else pd.Timestamp.now().year
        recent_cutoff_year = snapshot_year - (RECENT_WINDOW_YEARS - 1)

        # One row per (publication, CoS author), so each CoS co-author receives
        # credit for the paper and its citations.
        per_author = publications[["author_ids", "year", "citations"]].explode(
            "author_ids"
        )
        per_author = per_author.rename(columns={"author_ids": "faculty_id"})

        counts = (
            per_author.groupby("faculty_id", sort=True)
            .agg(
                total_pubs=("faculty_id", "size"),
                total_citations=("citations", "sum"),
            )
            .reset_index()
        )
        recent = (
            per_author[
                per_author["year"].notna()
                & (per_author["year"] >= recent_cutoff_year)
            ]
            .groupby("faculty_id", sort=True)
            .size()
            .rename("recent_pubs")
            .reset_index()
        )
        counts = counts.merge(recent, on="faculty_id", how="left")

        metrics = faculty.merge(counts, on="faculty_id", how="left")
        metrics["total_pubs"] = (
            metrics["total_pubs"].fillna(0).astype("Int64")
        )
        metrics["recent_pubs"] = (
            metrics["recent_pubs"].fillna(0).astype("Int64")
        )
        metrics["total_citations"] = (
            metrics["total_citations"].fillna(0).astype("Int64")
        )

        # Prestige is the available author-level quartile metric. See module
        # docstring: there is no per-publication CiteScore/SNIP/SJR field.
        metrics["mean_prestige"] = metrics["top_journal_quartile_pct"]

        rank_specs = [
            ("total_pubs", "total_pubs_norm"),
            ("recent_pubs", "recent_pubs_norm"),
            ("total_citations", "total_citations_norm"),
            ("h_index", "h_index_norm"),
            ("h5_index", "h5_index_norm"),
            ("mean_prestige", "mean_prestige_norm"),
        ]
        for raw_column, norm_column in rank_specs:
            metrics[norm_column] = _percentile_rank(metrics[raw_column])

        for raw_column in ("h_index", "h5_index", "mean_prestige"):
            metrics[f"has_{raw_column}"] = metrics[raw_column].notna()

        output_columns = [
            "faculty_id",
            "scopus_id",
            "name",
            "department",
            "rank",
            "total_pubs",
            "recent_pubs",
            "total_citations",
            "h_index",
            "h5_index",
            "mean_prestige",
            "total_pubs_norm",
            "recent_pubs_norm",
            "total_citations_norm",
            "h_index_norm",
            "h5_index_norm",
            "mean_prestige_norm",
            "has_h_index",
            "has_h5_index",
            "has_mean_prestige",
        ]
        metrics = (
            metrics[output_columns]
            .sort_values("faculty_id", kind="mergesort")
            .reset_index(drop=True)
        )
        metrics.attrs["snapshot_year"] = snapshot_year
        metrics.attrs["recent_cutoff_year"] = recent_cutoff_year
        metrics.attrs["prestige_source"] = "authors.csv:Top Journal Quartile %"
        metrics.attrs["join_stats"] = publications.attrs.get("join_stats", {})
        return metrics


class ElsevierFacultySource(CSVFacultySource):
    """Hybrid Elsevier source: live Scopus Search + cached CSV abstracts.

    Search responses provide current metadata and complete author lists. The
    CSV snapshot supplies abstracts/keywords for EIDs it already contains; only
    EIDs absent from the snapshot trigger Abstract Retrieval. This keeps the
    20,000-request weekly quota from being consumed by a full 20k abstract
    rebuild while still using the live API for current publication data.
    """

    SEARCH_URL = "https://api.elsevier.com/content/search/scopus"
    ABSTRACT_URL = (
        "https://api.elsevier.com/content/abstract/scopus_id/{scopus_id}"
    )
    SEARCH_FIELDS = (
        "dc:identifier,eid,dc:title,prism:publicationName,prism:coverDate,"
        "citedby-count,prism:doi,subtypeDescription,author"
    )
    PAGE_SIZE = 200
    REQUEST_DELAY_SECONDS = 0.05
    MAX_RETRIES = 3

    def __init__(
        self,
        authors_path: Path | None = None,
        publications_path: Path | None = None,
        cache_dir: Path | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(authors_path, publications_path)
        settings = get_settings()
        self.api_key = (api_key or settings.elsevier_api_key or "").strip()
        if not self.api_key:
            raise FacultyDataError(
                "ELSEVIER_API_KEY is not set; cannot use FACULTY_SOURCE=elsevier"
            )
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else settings.cache_dir / "elsevier"
        )
        self.search_cache_dir = self.cache_dir / "search"
        self.abstract_cache_dir = self.cache_dir / "abstracts"
        self._publications_cache: pd.DataFrame | None = None
        self._live_calls = 0
        self._cache_hits = 0
        self._session = requests.Session()
        self._session.headers.update(
            {
                "X-ELS-APIKey": self.api_key,
                "Accept": "application/json",
            }
        )

    @staticmethod
    def _format_reset(value: str | None) -> str:
        """Format the quota reset epoch as a readable UTC timestamp."""
        if not value:
            return "unknown"
        try:
            return datetime.fromtimestamp(
                int(value), tz=timezone.utc
            ).isoformat()
        except (TypeError, ValueError, OSError):
            return value

    def _read_raw(self, path: Path) -> Any:
        """Read a cached raw Elsevier response."""
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FacultyDataError(
                f"could not read Elsevier cache {path}: {exc}"
            ) from exc

    def _write_raw(self, path: Path, payload: Any) -> None:
        """Atomically cache one raw Elsevier response."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        except OSError as exc:
            raise FacultyDataError(
                f"could not write Elsevier cache {path}: {exc}"
            ) from exc

    def _request_json(
        self,
        url: str,
        params: dict[str, Any],
        cache_path: Path,
        label: str,
    ) -> Any:
        """Return a cached raw response, or call Elsevier with backoff."""
        if cache_path.exists():
            self._cache_hits += 1
            return self._read_raw(cache_path)

        last_error: Any = None
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                response = self._session.get(
                    url, params=params, timeout=60
                )
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(0.5 * (2 ** attempt))
                continue

            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise FacultyDataError(
                        f"Elsevier returned non-JSON for {label}: "
                        f"{response.text[:300]}"
                    ) from exc
                self._write_raw(cache_path, data)
                self._live_calls += 1
                time.sleep(self.REQUEST_DELAY_SECONDS)

                remaining = response.headers.get("X-RateLimit-Remaining")
                if remaining is not None:
                    try:
                        if int(remaining) <= 0:
                            raise FacultyDataError(
                                "Elsevier quota exhausted after "
                                f"{label}; resets at "
                                f"{self._format_reset(response.headers.get('X-RateLimit-Reset'))}"
                            )
                    except ValueError:
                        pass
                return data

            if response.status_code in {429, 500, 502, 503, 504}:
                last_error = f"HTTP {response.status_code}"
                time.sleep(0.5 * (2 ** attempt))
                continue

            snippet = response.text[:500].replace("\n", " ")
            if response.status_code in {401, 403}:
                raise FacultyDataError(
                    "Elsevier rejected the API key or entitlement for "
                    f"{label}: HTTP {response.status_code}. Check "
                    "ELSEVIER_API_KEY and campus access."
                )
            raise FacultyDataError(
                f"Elsevier request failed for {label}: "
                f"HTTP {response.status_code}: {snippet}"
            )

        raise FacultyDataError(
            f"Elsevier request failed for {label} after retries: {last_error}"
        )

    def _search_author(self, author_id: str) -> list[dict[str, Any]]:
        """Page through Scopus Search for one AU-ID and return all entries."""
        entries: list[dict[str, Any]] = []
        start = 0
        while True:
            cache_path = (
                self.search_cache_dir
                / f"auid_{author_id}_start_{start}_count_{self.PAGE_SIZE}.json"
            )
            data = self._request_json(
                self.SEARCH_URL,
                {
                    "query": f"AU-ID({author_id})",
                    "count": self.PAGE_SIZE,
                    "start": start,
                    "field": self.SEARCH_FIELDS,
                },
                cache_path,
                f"search AU-ID({author_id}) start={start}",
            )
            results = (
                data.get("search-results")
                if isinstance(data, dict)
                else None
            )
            if not isinstance(results, dict):
                raise FacultyDataError(
                    f"Elsevier search response missing search-results for "
                    f"AU-ID({author_id})"
                )
            page = results.get("entry") or []
            if isinstance(page, dict):
                page = [page]
            if not page:
                break
            entries.extend(page)
            try:
                total = int(results.get("opensearch:totalResults") or 0)
            except (TypeError, ValueError):
                total = 0
            start += len(page)
            if total and start >= total:
                break
        return entries

    def _get_abstract(self, scopus_id: str) -> dict[str, Any] | None:
        """Fetch one Abstract Retrieval response, returning None on 404."""
        cache_path = self.abstract_cache_dir / f"{scopus_id}.json"
        try:
            data = self._request_json(
                self.ABSTRACT_URL.format(scopus_id=scopus_id),
                {},
                cache_path,
                f"abstract {scopus_id}",
            )
        except FacultyDataError as exc:
            # A missing abstract should not discard an otherwise valid paper.
            if "HTTP 404" in str(exc):
                return None
            raise
        return data if isinstance(data, dict) else None

    @staticmethod
    def _search_authors(entry: dict[str, Any]) -> list[dict[str, Any]]:
        """Return the search result's author list as dictionaries."""
        authors = entry.get("author")
        if isinstance(authors, dict):
            authors = [authors]
        if not isinstance(authors, list):
            return []
        return [author for author in authors if isinstance(author, dict)]

    @staticmethod
    def _abstract_authors(
        payload: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Return an Abstract Retrieval payload's author list."""
        if not payload:
            return []
        response = payload.get("abstracts-retrieval-response")
        if not isinstance(response, dict):
            return []
        authors = response.get("authors")
        if isinstance(authors, dict):
            authors = authors.get("author")
        if isinstance(authors, dict):
            authors = [authors]
        if not isinstance(authors, list):
            return []

        result: list[dict[str, Any]] = []
        for author in authors:
            if not isinstance(author, dict):
                continue
            result.append(
                {
                    "authid": author.get("@auid"),
                    "surname": author.get("ce:surname"),
                    "given-name": author.get("ce:given-name"),
                }
            )
        return result

    def _map_authors(
        self,
        authors: list[dict[str, Any]],
        faculty_by_scopus: dict[str, list[Any]],
        duplicated_ids: set[str],
        stats: dict[str, int],
    ) -> list[str]:
        """Map API author entries to unique roster faculty ids."""
        mapped: set[str] = set()

        for author in authors:
            authid = _clean_scopus_id(
                author.get("authid") or author.get("@auid")
            )
            if not authid:
                continue
            roster_rows = faculty_by_scopus.get(authid)
            if not roster_rows:
                continue

            if authid not in duplicated_ids:
                mapped.add(str(roster_rows[0].faculty_id))
                continue

            stats["shared_id_occurrences"] += 1
            paper_surname = str(
                author.get("surname") or ""
            ).strip().casefold()
            surname_matches = (
                [
                    row
                    for row in roster_rows
                    if _surname(row.name) == paper_surname
                ]
                if paper_surname
                else []
            )
            if len(surname_matches) == 1:
                mapped.add(str(surname_matches[0].faculty_id))
                stats["resolved_shared_id_by_surname"] += 1
                continue
            if len(surname_matches) > 1:
                stats["unresolved_shared_id_occurrences"] += 1
                continue

            paper_first = _first_token(
                author.get("given-name") or author.get("given") or ""
            )
            given_matches = (
                [
                    row
                    for row in roster_rows
                    if _first_name(row.name) == paper_first
                ]
                if paper_first
                else []
            )
            if len(given_matches) == 1:
                mapped.add(str(given_matches[0].faculty_id))
                stats["resolved_shared_id_by_given_name"] += 1
            else:
                stats["unresolved_shared_id_occurrences"] += 1

        return sorted(mapped)

    @staticmethod
    def _year_from_cover_date(value: Any) -> int | None:
        """Extract the four-digit year from a Scopus cover date."""
        match = re.match(r"(\d{4})", str(value or ""))
        return int(match.group(1)) if match else None

    @staticmethod
    def _to_int(value: Any) -> int | None:
        """Parse an integer-like Scopus field."""
        if value is None:
            return None
        text = str(value).strip().replace(",", "")
        if not text or text.lower() in {"nan", "none", "null"}:
            return None
        try:
            return int(float(text))
        except ValueError:
            return None

    @staticmethod
    def _coredata(payload: dict[str, Any] | None) -> dict[str, Any]:
        """Return the Abstract Retrieval coredata mapping, if present."""
        if not payload:
            return {}
        response = payload.get("abstracts-retrieval-response")
        if not isinstance(response, dict):
            return {}
        coredata = response.get("coredata")
        return coredata if isinstance(coredata, dict) else {}

    @staticmethod
    def _keywords(payload: dict[str, Any] | None) -> str:
        """Merge Elsevier author keywords into the CSV keyword string shape."""
        if not payload:
            return ""
        response = payload.get("abstracts-retrieval-response")
        if not isinstance(response, dict):
            return ""
        authkeywords = response.get("authkeywords")
        if not isinstance(authkeywords, dict):
            return ""
        items = authkeywords.get("author-keyword")
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            return ""

        values: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            value = item.get("$")
            if value:
                values.append(str(value).strip())
        return _merge_keywords("; ".join(values), None)

    @staticmethod
    def _scopus_id_from_entry(entry: dict[str, Any]) -> str | None:
        """Extract the numeric Scopus id used by Abstract Retrieval."""
        identifier = entry.get("dc:identifier")
        if identifier:
            text = str(identifier).strip()
            if ":" in text:
                text = text.split(":")[-1]
            if text.isdigit():
                return text
        eid = entry.get("eid")
        if eid:
            text = str(eid).strip().split("-")[-1]
            if text.isdigit():
                return text
        return None

    def _load_publications(self, faculty: pd.DataFrame) -> pd.DataFrame:
        """Build publications from live search plus the CSV abstract snapshot."""
        if self._publications_cache is not None:
            cached = self._publications_cache.copy()
            cached.attrs.update(self._publications_cache.attrs)
            return cached

        # The normalized CSV is the author-id fallback. The raw CSV is the
        # complete abstract/keyword snapshot, including papers that did not
        # map to a CoS author during the earlier CSV build.
        normalized_publications = super()._load_publications(faculty)
        normalized_by_id = {
            str(row.pub_id): row
            for row in normalized_publications.itertuples(index=False)
        }
        raw_publications = _read_csv(
            self.publications_path, low_memory=False
        )
        raw_by_id = {
            str(record["EID"]).strip(): record
            for record in raw_publications.to_dict("records")
            if str(record.get("EID") or "").strip()
        }

        faculty_by_scopus: dict[str, list[Any]] = {}
        for row in faculty.itertuples(index=False):
            faculty_by_scopus.setdefault(str(row.scopus_id), []).append(row)
        duplicated_ids = {
            scopus_id
            for scopus_id, rows in faculty_by_scopus.items()
            if len(rows) > 1
        }

        stats = {
            "shared_id_occurrences": 0,
            "resolved_shared_id_by_surname": 0,
            "resolved_shared_id_by_given_name": 0,
            "unresolved_shared_id_occurrences": 0,
        }

        entries_by_eid: dict[str, dict[str, Any]] = {}
        author_ids = sorted(
            {
                str(item)
                for item in faculty["scopus_id"].dropna().unique()
            }
        )
        for author_id in author_ids:
            for entry in self._search_author(author_id):
                if not isinstance(entry, dict):
                    continue
                eid = str(entry.get("eid") or "").strip()
                if not eid:
                    continue
                entries_by_eid.setdefault(eid, entry)

        records: list[dict[str, Any]] = []
        for eid in sorted(entries_by_eid):
            entry = entries_by_eid[eid]
            raw_row = raw_by_id.get(eid)
            normalized_row = normalized_by_id.get(eid)
            search_authors = self._search_authors(entry)
            abstract_payload: dict[str, Any] | None = None
            coredata: dict[str, Any] = {}
            abstract_authors: list[dict[str, Any]] = []

            if raw_row is not None:
                raw_abstract = raw_row.get("Abstract")
                abstract = (
                    raw_abstract if pd.notna(raw_abstract) else pd.NA
                )
                keywords = _merge_keywords(
                    raw_row.get("Author Keywords"),
                    raw_row.get("Index Keywords"),
                )
            else:
                scopus_id = self._scopus_id_from_entry(entry)
                abstract_payload = (
                    self._get_abstract(scopus_id) if scopus_id else None
                )
                coredata = self._coredata(abstract_payload)
                abstract = coredata.get("dc:description") or pd.NA
                keywords = self._keywords(abstract_payload)
                abstract_authors = self._abstract_authors(abstract_payload)

            authors_for_mapping = search_authors or abstract_authors
            mapped_author_ids = self._map_authors(
                authors_for_mapping,
                faculty_by_scopus,
                duplicated_ids,
                stats,
            )
            if not mapped_author_ids and normalized_row is not None:
                mapped_author_ids = [
                    str(item) for item in normalized_row.author_ids
                ]
            if not mapped_author_ids and raw_row is not None:
                raw_ids_for_csv = _parse_author_ids(
                    raw_row.get("Author(s) ID")
                )
                raw_names_for_csv = _parse_author_names(
                    raw_row.get("Author full names")
                )
                csv_author_entries = [
                    {
                        "authid": raw_id,
                        "surname": raw_names_for_csv.get(
                            raw_id, ("", "")
                        )[0],
                        "given-name": raw_names_for_csv.get(
                            raw_id, ("", "")
                        )[1],
                    }
                    for raw_id in raw_ids_for_csv
                ]
                mapped_author_ids = self._map_authors(
                    csv_author_entries,
                    faculty_by_scopus,
                    duplicated_ids,
                    stats,
                )
            if not mapped_author_ids:
                continue

            def raw_text(key: str) -> str:
                """Read a fallback text field from the raw CSV snapshot."""
                if raw_row is None:
                    return ""
                return _text_or_empty(raw_row.get(key))

            def normalized_text(key: str) -> str:
                """Read a fallback text field from the normalized CSV view."""
                if normalized_row is None:
                    return ""
                return _text_or_empty(getattr(normalized_row, key, ""))

            title = (
                _text_or_empty(entry.get("dc:title"))
                or raw_text("Title")
                or normalized_text("title")
                or _text_or_empty(coredata.get("dc:title"))
            )
            year = self._year_from_cover_date(
                entry.get("prism:coverDate")
            )
            if year is None and raw_row is not None:
                raw_year = raw_row.get("Year")
                year = int(raw_year) if pd.notna(raw_year) else None
            if year is None and normalized_row is not None:
                year = (
                    int(normalized_row.year)
                    if pd.notna(normalized_row.year)
                    else None
                )
            if year is None:
                year = self._year_from_cover_date(
                    coredata.get("prism:coverDate")
                )

            journal = (
                _text_or_empty(entry.get("prism:publicationName"))
                or raw_text("Source title")
                or normalized_text("journal")
                or _text_or_empty(coredata.get("prism:publicationName"))
            )
            citations = self._to_int(entry.get("citedby-count"))
            if citations is None and raw_row is not None:
                citations = self._to_int(raw_row.get("Cited by"))
            if citations is None and normalized_row is not None:
                citations = (
                    int(normalized_row.citations)
                    if pd.notna(normalized_row.citations)
                    else 0
                )
            if citations is None:
                citations = (
                    self._to_int(coredata.get("citedby-count")) or 0
                )
            doi = (
                _text_or_empty(entry.get("prism:doi"))
                or raw_text("DOI")
                or normalized_text("doi")
                or _text_or_empty(coredata.get("prism:doi"))
            )
            document_type = (
                _text_or_empty(entry.get("subtypeDescription"))
                or raw_text("Document Type")
                or normalized_text("document_type")
                or _text_or_empty(coredata.get("subtypeDescription"))
            )

            records.append(
                {
                    "pub_id": eid,
                    "title": title,
                    "abstract": abstract,
                    "year": year,
                    "journal": journal,
                    "citations": citations,
                    "keywords": keywords,
                    "author_ids": mapped_author_ids,
                    "doi": doi,
                    "document_type": document_type,
                }
            )

        if not records:
            raise FacultyDataError(
                "Elsevier search returned no publications with a CoS author"
            )

        frame = pd.DataFrame(
            {
                "pub_id": pd.Series(
                    [record["pub_id"] for record in records],
                    dtype="string",
                ),
                "title": pd.Series(
                    [record["title"] for record in records],
                    dtype="string",
                ),
                "abstract": pd.Series(
                    [record["abstract"] for record in records],
                    dtype="string",
                ),
                "year": pd.Series(
                    [record["year"] for record in records],
                    dtype="Int64",
                ),
                "journal": pd.Series(
                    [record["journal"] for record in records],
                    dtype="string",
                ),
                "citations": pd.Series(
                    [record["citations"] for record in records],
                    dtype="Int64",
                ),
                "keywords": pd.Series(
                    [record["keywords"] for record in records],
                    dtype="str",
                ),
                "author_ids": [
                    record["author_ids"] for record in records
                ],
                "doi": pd.Series(
                    [record["doi"] for record in records],
                    dtype="string",
                ),
                "document_type": pd.Series(
                    [record["document_type"] for record in records],
                    dtype="string",
                ),
            }
        )
        frame = frame[frame["author_ids"].map(bool)].copy()
        frame = frame.sort_values(
            "pub_id", kind="mergesort"
        ).reset_index(drop=True)

        represented = {
            faculty_id
            for ids in frame["author_ids"]
            for faculty_id in ids
        }
        roster_ids = set(faculty["faculty_id"].astype(str))

        frame.attrs["join_stats"] = {
            "source_rows": len(entries_by_eid),
            "source_missing_abstracts": int(
                frame["abstract"].isna().sum()
            ),
            "publications_with_cos_authors": len(frame),
            "shared_scopus_ids": sorted(duplicated_ids),
            "shared_id_occurrences": stats["shared_id_occurrences"],
            "resolved_shared_id_by_surname": stats[
                "resolved_shared_id_by_surname"
            ],
            "resolved_shared_id_by_given_name": stats[
                "resolved_shared_id_by_given_name"
            ],
            "resolved_shared_id_occurrences": (
                stats["resolved_shared_id_by_surname"]
                + stats["resolved_shared_id_by_given_name"]
            ),
            "unresolved_shared_id_occurrences": stats[
                "unresolved_shared_id_occurrences"
            ],
            "unique_cos_faculty_ids": len(represented),
            "roster_faculty_without_publications": len(
                roster_ids - represented
            ),
            "source": "elsevier_scopus_search",
            "abstract_source": (
                "raw publications.csv snapshot + Abstract Retrieval for "
                "EIDs absent from the snapshot"
            ),
            "csv_snapshot_rows": len(raw_by_id),
            "elsevier_only_rows": sum(
                1 for eid in entries_by_eid if eid not in raw_by_id
            ),
            "elsevier_live_calls": self._live_calls,
            "elsevier_cache_hits": self._cache_hits,
        }
        self._publications_cache = frame
        cached = frame.copy()
        cached.attrs.update(frame.attrs)
        return cached


@lru_cache(maxsize=1)
def get_faculty_source() -> FacultyDataSource:
    """Return the configured faculty source (cached for one process)."""
    settings = get_settings()
    if settings.faculty_source == "csv":
        return CSVFacultySource()
    if settings.faculty_source == "elsevier":
        return ElsevierFacultySource()
    raise ValueError(
        f"unsupported FACULTY_SOURCE: {settings.faculty_source!r}"
    )


def load_faculty() -> pd.DataFrame:
    """Load CoS faculty from the configured source."""
    return get_faculty_source().load_faculty()


def load_publications() -> pd.DataFrame:
    """Load publications from the configured source."""
    return get_faculty_source().load_publications()


def faculty_metrics() -> pd.DataFrame:
    """Compute deterministic per-faculty metrics from the configured source."""
    return get_faculty_source().faculty_metrics()


def _print_inspection(source: FacultyDataSource) -> None:
    """Print the source columns, dtypes, row counts, and three sample rows."""
    if isinstance(source, ElsevierFacultySource):
        print("ELSEVIER HYBRID SOURCE")
        print("  roster: authors.csv")
        print("  live catalogue: Scopus Search (AU-ID)")
        print("  abstract/keyword fallback: publications.csv")
        print("  Abstract Retrieval: only for EIDs absent from publications.csv")
        print(f"  raw response cache: {source.cache_dir}")
        return
    if not isinstance(source, CSVFacultySource):
        print("Inspection is only implemented for the CSV source.")
        return

    authors = _read_csv(source.authors_path)
    publications = _read_csv(source.publications_path, low_memory=False)

    with pd.option_context(
        "display.max_columns", 50, "display.width", 220, "display.max_colwidth", 60
    ):
        print("AUTHORS.CSV")
        print(f"  shape: {authors.shape}")
        print(f"  columns: {list(authors.columns)}")
        print("  dtypes:")
        print(authors.dtypes.to_string())
        print("  first 3 rows:")
        print(authors.head(3).to_string(index=False))

        print("\nPUBLICATIONS.CSV")
        print(f"  shape: {publications.shape}")
        print(f"  columns: {list(publications.columns)}")
        print("  dtypes:")
        print(publications.dtypes.to_string())
        sample_columns = [
            "Authors",
            "Author full names",
            "Author(s) ID",
            "Title",
            "Year",
            "Source title",
            "Cited by",
            "EID",
        ]
        print("  first 3 rows (key columns):")
        print(
            publications[sample_columns]
            .head(3)
            .to_string(index=False)
        )


def _main() -> None:
    """Phase 3 done check: top 10 per metric plus missing-abstract count."""
    parser = argparse.ArgumentParser(
        description="Inspect faculty/publication data and print Phase 3 metrics."
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print source columns, dtypes, row counts, and sample rows first.",
    )
    args = parser.parse_args()

    try:
        source = get_faculty_source()
        if args.inspect:
            _print_inspection(source)

        faculty = source.load_faculty()
        publications = source.load_publications()
        metrics = source.faculty_metrics()

        join_stats = publications.attrs.get("join_stats", {})
        snapshot_year = metrics.attrs.get("snapshot_year")
        recent_cutoff = metrics.attrs.get("recent_cutoff_year")

        print(f"\nCoS faculty rows: {len(faculty):,}")
        print(
            "Publications with >=1 CoS author: "
            f"{len(publications):,} "
            f"(source rows: {join_stats.get('source_rows', 0):,})"
        )
        print(
            "Publications with missing abstracts (CoS corpus): "
            f"{int(publications['abstract'].isna().sum()):,} "
            f"(source: {join_stats.get('source_missing_abstracts', 0):,})"
        )
        print(
            "Join key: publications.csv['Author(s) ID'] "
            "-> authors.csv['Scopus ID']"
        )
        print(
            "Shared Scopus ids "
            f"{join_stats.get('shared_scopus_ids', [])}: "
            f"{join_stats.get('shared_id_occurrences', 0)} occurrences "
            f"(surname: "
            f"{join_stats.get('resolved_shared_id_by_surname', 0)}, "
            f"given name: "
            f"{join_stats.get('resolved_shared_id_by_given_name', 0)}, "
            f"unresolved: "
            f"{join_stats.get('unresolved_shared_id_occurrences', 0)})"
        )
        print(
            "Roster members without an attributed publication: "
            f"{join_stats.get('roster_faculty_without_publications', 0)}"
        )
        print(
            f"Recent window: {recent_cutoff}-{snapshot_year} "
            f"(newest publication year = {snapshot_year})"
        )
        print(
            "Prestige: authors.csv 'Top Journal Quartile %' "
            "(no per-publication CiteScore/SNIP/SJR/quartile field)"
        )

        metric_specs = [
            ("total_pubs", "total_pubs_norm", "total publications"),
            (
                "recent_pubs",
                "recent_pubs_norm",
                f"recent publications ({recent_cutoff}-{snapshot_year})",
            ),
            ("total_citations", "total_citations_norm", "total citations"),
            ("h_index", "h_index_norm", "H-index"),
            ("h5_index", "h5_index_norm", "H5 index"),
            (
                "mean_prestige",
                "mean_prestige_norm",
                "mean prestige (Top Journal Quartile %)",
            ),
        ]
        for raw_column, norm_column, label in metric_specs:
            print(f"\nTop 10 by {label}:")
            top = (
                metrics.dropna(subset=[raw_column])
                .sort_values(
                    [raw_column, "faculty_id"], ascending=[False, True]
                )
                .head(10)
            )
            print(
                top[["name", "department", raw_column, norm_column]].to_string(
                    index=False
                )
            )
    except FacultyDataError as exc:
        raise SystemExit(f"Phase 3 check failed: {exc}") from exc


if __name__ == "__main__":
    _main()
