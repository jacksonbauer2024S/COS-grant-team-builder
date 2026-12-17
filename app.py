"""Page 1: browse open Grants.gov solicitations and hand off to team building.

The table is built only from ``data/solicitations.json``, which contains open
opportunities. Closed and archived records are never loaded here. Award
amounts and funding categories are not part of the ``search2`` summary, so
they are shown in the selected opportunity's detail preview instead of being
guessed in the table.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from team_builder_submission_copy.core.grants import GrantsError, get_detail, load_solicitations, refresh
from team_builder_submission_copy.core.models import SolicitationDetail, SolicitationStore

SORT_OPTIONS = [
    "Close date (soonest first)",
    "Close date (latest first)",
    "Post date (newest first)",
    "Post date (oldest first)",
    "Title (A-Z)",
    "Agency (A-Z)",
]

STATUS_OPTIONS = ["posted", "forecasted"]
DOC_TYPE_OPTIONS = ["synopsis", "forecast"]


def _format_date(value: date | None) -> str:
    """Format a normalized detail date for the preview."""
    return value.strftime("%m/%d/%Y") if value is not None else "not found"


def _format_money(value: float | None) -> str:
    """Format an award amount, or say so explicitly when it is absent."""
    return f"${value:,.0f}" if value is not None else "not found"


def _build_frame(store: SolicitationStore) -> pd.DataFrame:
    """Convert the validated solicitation store into a display DataFrame."""
    rows = [
        {
            "opp_id": item.opp_id,
            "number": item.number,
            "title": item.title,
            "agency": item.agency,
            "status": item.status,
            "doc_type": item.doc_type,
            "open_date": item.open_date,
            "close_date": item.close_date,
            "cfda": ", ".join(item.cfda_list),
            "detail_url": item.detail_link,
        }
        for item in store.solicitations
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    # Convert date objects to pandas timestamps so sorting, filtering, and the
    # Streamlit DateColumn all use the same nullable representation.
    frame["open_date"] = pd.to_datetime(frame["open_date"], errors="coerce")
    frame["close_date"] = pd.to_datetime(frame["close_date"], errors="coerce")

    # Base order is deterministic by numeric opportunity id. Every later sort
    # is stable, so ties keep this order.
    frame["_opp_sort"] = pd.to_numeric(frame["opp_id"], errors="coerce")
    frame = (
        frame.sort_values(["_opp_sort", "opp_id"], kind="mergesort")
        .drop(columns="_opp_sort")
        .reset_index(drop=True)
    )
    return frame


def _apply_filters(
    frame: pd.DataFrame,
    agencies: list[str],
    statuses: list[str],
    doc_types: list[str],
    close_from: date | None,
    close_to: date | None,
) -> pd.DataFrame:
    """Apply the sidebar filters; empty selections mean 'no restriction'."""
    filtered = frame

    if agencies:
        filtered = filtered[filtered["agency"].isin(agencies)]
    if statuses:
        filtered = filtered[filtered["status"].isin(statuses)]
    if doc_types:
        filtered = filtered[filtered["doc_type"].isin(doc_types)]

    # A date bound necessarily excludes opportunities whose close date is
    # missing; the sidebar caption explains that behavior.
    if close_from is not None:
        filtered = filtered[
            filtered["close_date"].notna()
            & (filtered["close_date"].dt.date >= close_from)
        ]
    if close_to is not None:
        filtered = filtered[
            filtered["close_date"].notna()
            & (filtered["close_date"].dt.date <= close_to)
        ]

    return filtered


def _sort_frame(frame: pd.DataFrame, sort_label: str) -> pd.DataFrame:
    """Apply the selected stable sort, keeping missing dates at the end."""
    if frame.empty:
        return frame

    if sort_label == "Close date (soonest first)":
        return frame.sort_values(
            "close_date", ascending=True, na_position="last", kind="mergesort"
        )
    if sort_label == "Close date (latest first)":
        return frame.sort_values(
            "close_date", ascending=False, na_position="last", kind="mergesort"
        )
    if sort_label == "Post date (newest first)":
        return frame.sort_values(
            "open_date", ascending=False, na_position="last", kind="mergesort"
        )
    if sort_label == "Post date (oldest first)":
        return frame.sort_values(
            "open_date", ascending=True, na_position="last", kind="mergesort"
        )
    if sort_label == "Title (A-Z)":
        return (
            frame.assign(_key=frame["title"].str.casefold())
            .sort_values("_key", kind="mergesort")
            .drop(columns="_key")
        )
    if sort_label == "Agency (A-Z)":
        return (
            frame.assign(_key=frame["agency"].str.casefold())
            .sort_values("_key", kind="mergesort")
            .drop(columns="_key")
        )
    return frame


def _render_preview(opp_id: str) -> None:
    """Show a short detail preview and the Build a team handoff button."""
    detail: SolicitationDetail | None = None

    # Detail is fetched lazily for the selected row and then served from
    # data/cache/opportunities/, so subsequent selections are fast.
    with st.spinner("Loading opportunity details..."):
        try:
            detail = get_detail(opp_id)
        except GrantsError as exc:
            st.error(f"Could not load details for opportunity {opp_id}: {exc}")

    with st.container(border=True):
        if detail is not None:
            st.subheader(detail.title)
            columns = st.columns(4)
            columns[0].metric("Agency", detail.agency_name)
            columns[1].metric("Status", detail.status)
            columns[2].metric("Posted", _format_date(detail.posting_date))
            columns[3].metric("Closes", _format_date(detail.response_date))

            st.markdown(
                f"**Award ceiling:** {_format_money(detail.award_ceiling)}  \n"
                f"**Award floor:** {_format_money(detail.award_floor)}  \n"
                f"**Estimated funding:** {_format_money(detail.estimated_funding)}  \n"
                f"**Category:** {detail.category or 'not found'}  \n"
                f"**Funding instruments:** "
                f"{', '.join(detail.funding_instruments) or 'not found'}"
            )
            st.markdown(f"[View opportunity on Grants.gov]({detail.link})")
        else:
            # Even if the detail call fails, the summary row is still enough
            # to hand off to the team builder.
            st.subheader(f"Opportunity {opp_id}")

        if st.button("Build a team", type="primary", key=f"build_team_{opp_id}"):
            st.session_state["selected_opp_id"] = opp_id
            st.switch_page("pages/team_builder.py")


def main() -> None:
    """Render the solicitation browser."""
    st.set_page_config(page_title="Grants.gov Team Builder", layout="wide")

    st.title("Grants.gov Team Builder")
    st.caption(
        "Browse currently open Grants.gov solicitations and choose one to build "
        "a Virginia Tech College of Science team."
    )

    # The flash survives the rerun that follows a successful refresh.
    flash = st.session_state.pop("refresh_flash", None)
    if flash:
        st.success(flash)

    store: SolicitationStore | None = None
    store_error: str | None = None
    try:
        store = load_solicitations()
    except GrantsError as exc:
        store_error = str(exc)

    header = st.columns([1.2, 1, 2])
    with header[0]:
        refresh_clicked = st.button("Refresh solicitations", type="primary")
    with header[1]:
        if store is not None:
            st.metric("Open solicitations", f"{store.count:,}")
    with header[2]:
        if store is not None:
            refreshed = store.refreshed_at.astimezone().strftime(
                "%Y-%m-%d %H:%M:%S %Z"
            )
            st.caption(f"Last refreshed: {refreshed}")

    if refresh_clicked:
        with st.spinner("Fetching open solicitations from Grants.gov..."):
            try:
                report = refresh()
            except GrantsError as exc:
                st.error(f"Refresh failed: {exc}")
            else:
                st.session_state["refresh_flash"] = (
                    f"Refresh complete: {report.open_count:,} open, "
                    f"{report.new_count:,} new, "
                    f"{report.newly_archived:,} newly archived."
                )
                st.rerun()

    if store_error is not None:
        st.error(f"Could not load the solicitation store: {store_error}")
        st.stop()
    if store is None:
        st.info(
            "No solicitation data yet. Click **Refresh solicitations** to fetch "
            "the current open opportunities."
        )
        st.stop()

    frame = _build_frame(store)
    if frame.empty:
        st.info("The solicitation store contains no open solicitations.")
        st.stop()

    with st.sidebar:
        st.header("Filters")

        agencies = sorted(
            frame["agency"].dropna().unique().tolist(), key=str.casefold
        )
        selected_agencies = st.multiselect(
            "Agency",
            options=agencies,
            help="Leave empty to include every agency.",
        )

        selected_statuses = st.multiselect(
            "Status",
            options=STATUS_OPTIONS,
            default=STATUS_OPTIONS,
            help="Leave empty to include every status.",
        )

        selected_doc_types = st.multiselect(
            "Document type",
            options=DOC_TYPE_OPTIONS,
            default=DOC_TYPE_OPTIONS,
            help="Leave empty to include both document types.",
        )

        st.divider()
        st.subheader("Close date")
        close_from = st.date_input("From", value=None)
        close_to = st.date_input("To", value=None)
        st.caption(
            "Opportunities with no close date are hidden when a range is set."
        )

        st.divider()
        sort_label = st.selectbox("Sort by", options=SORT_OPTIONS)
        st.caption(
            "Award amount and funding category are not in search2 summaries; "
            "they appear in the selected opportunity preview."
        )

    if close_from is not None and close_to is not None and close_from > close_to:
        st.error(
            "The close-date range is reversed: 'From' must be on or before 'To'."
        )
        st.stop()

    filtered = _apply_filters(
        frame,
        selected_agencies,
        selected_statuses,
        selected_doc_types,
        close_from,
        close_to,
    )
    filtered = _sort_frame(filtered, sort_label).reset_index(drop=True)

    st.caption(
        f"Showing {len(filtered):,} of {len(frame):,} open solicitations."
    )

    if filtered.empty:
        st.info("No solicitations match the current filters.")
        st.stop()

    display_columns = [
        "opp_id",
        "title",
        "agency",
        "status",
        "open_date",
        "close_date",
        "number",
        "cfda",
        "detail_url",
    ]
    display_frame = filtered[display_columns].reset_index(drop=True)

    event = st.dataframe(
        display_frame,
        width="stretch",
        height=520,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "opp_id": st.column_config.TextColumn("ID", width="small"),
            "title": st.column_config.TextColumn("Title", width="large"),
            "agency": st.column_config.TextColumn("Agency", width="medium"),
            "status": st.column_config.TextColumn("Status", width="small"),
            "open_date": st.column_config.DateColumn(
                "Posted", format="MM/DD/YYYY"
            ),
            "close_date": st.column_config.DateColumn(
                "Closes", format="MM/DD/YYYY"
            ),
            "number": st.column_config.TextColumn("Number", width="small"),
            "cfda": st.column_config.TextColumn("CFDA", width="small"),
            "detail_url": st.column_config.LinkColumn(
                "Grants.gov", display_text="Open"
            ),
        },
        key="solicitation_table",
    )

    # The selection is a list of positional row indexes in display_frame.
    selection = getattr(event, "selection", None)
    selected_rows = list(getattr(selection, "rows", []) or [])
    if selected_rows and 0 <= selected_rows[0] < len(filtered):
        _render_preview(str(filtered.iloc[selected_rows[0]]["opp_id"]))
    else:
        st.info("Select a row to preview the opportunity and build a team.")


if __name__ == "__main__":
    main()
