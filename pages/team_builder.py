"""Page 2: the fixed team template and the follow-up chatbot.

The page reuses the cached Phase 7 Team when possible, renders one stable
template, and routes every chat turn through the fixed, capped chat workflow.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from team_builder_submission_copy.core.chat import handle_chat_turn
from team_builder_submission_copy.core.faculty import load_publications
from team_builder_submission_copy.core.grants import GrantsError, get_detail
from team_builder_submission_copy.core.models import Team
from team_builder_submission_copy.core.pipeline import build_team

st.set_page_config(page_title="Build a team", layout="wide")


def _format_date(value: date | None) -> str:
    """Format a detail date for the solicitation header."""
    return value.strftime("%m/%d/%Y") if value is not None else "not found"


def _format_money(value: float | None) -> str:
    """Format an award amount for the solicitation header."""
    return f"${value:,.0f}" if value is not None else "not found"


@st.cache_data(show_spinner=False)
def _publications_frame() -> pd.DataFrame:
    """Load the publication corpus once per Streamlit session/cache."""
    return load_publications()


def _render_header(detail: object | None, opp_id: str) -> None:
    """Render the solicitation header in the same order every time."""
    if detail is None:
        st.title(f"Opportunity {opp_id}")
        st.caption("Solicitation details are unavailable.")
        return

    st.title(detail.title)
    st.caption(
        f"{detail.number} | {detail.agency_name} | {detail.status}"
    )
    columns = st.columns(4)
    columns[0].metric("Posted", _format_date(detail.posting_date))
    columns[1].metric("Closes", _format_date(detail.response_date))
    columns[2].metric(
        "Award ceiling", _format_money(detail.award_ceiling)
    )
    columns[3].metric("Award floor", _format_money(detail.award_floor))
    st.markdown(f"[View opportunity on Grants.gov]({detail.link})")


def _render_requirements(team: Team) -> None:
    """Render requirements with their strict coverage status."""
    st.subheader("Requirements and coverage")
    requirement_names = {
        requirement.req_id: requirement.short_name
        for requirement in team.requirements
    }

    if team.uncovered_reqs:
        st.warning(
            "Uncovered requirements: "
            + ", ".join(
                f"{req_id} ({requirement_names[req_id]})"
                for req_id in team.uncovered_reqs
            )
        )
    else:
        st.success("Every requirement has a selected member.")

    for requirement in team.requirements:
        covered_by = [
            member
            for member in team.members
            if requirement.req_id in member.covered_req_ids
        ]
        with st.container(border=True):
            st.markdown(
                f"**{requirement.req_id} — {requirement.short_name}**"
            )
            st.caption(f"Type: {requirement.type}")
            st.write(requirement.description)
            if covered_by:
                st.success(
                    "Covered by "
                    + ", ".join(
                        f"{member.name} ({member.role})"
                        for member in covered_by
                    )
                )
            else:
                st.warning("Uncovered")


def _render_members(team: Team, publications: pd.DataFrame) -> None:
    """Render one fixed-format card per selected faculty member."""
    st.subheader("Team members")
    requirement_names = {
        requirement.req_id: requirement.short_name
        for requirement in team.requirements
    }
    publications_by_id = publications.set_index("pub_id")

    for member in team.members:
        selected_label = "none (required or score-fill member)"
        if member.selected_for_req_id is not None:
            selected_label = (
                f"{member.selected_for_req_id} "
                f"({requirement_names[member.selected_for_req_id]})"
            )

        with st.container(border=True):
            st.subheader(f"{member.name} — {member.role}")
            st.caption(
                f"{member.department} | "
                f"{member.rank or 'rank not found'} | "
                f"selected for {selected_label}"
            )
            st.write(member.justification)

            metrics = st.columns(6)
            metrics[0].metric("Total pubs", member.total_pubs)
            metrics[1].metric("Recent pubs", member.recent_pubs)
            metrics[2].metric("Citations", f"{member.total_citations:,}")
            metrics[3].metric(
                "H-index",
                member.h_index if member.h_index is not None else "not found",
            )
            metrics[4].metric(
                "H5 index",
                member.h5_index if member.h5_index is not None else "not found",
            )
            metrics[5].metric(
                "Prestige",
                f"{member.mean_prestige:.1f}"
                if member.mean_prestige is not None
                else "not found",
            )

            st.markdown("**Cited publications**")
            if not member.cited_pub_ids:
                st.caption("No verified citations.")
                continue

            for pub_id in member.cited_pub_ids:
                if pub_id not in publications_by_id.index:
                    st.markdown(
                        f"- `{pub_id}` — not found in the publication corpus"
                    )
                    continue
                row = publications_by_id.loc[pub_id]
                st.markdown(
                    f"- **{row.title}** ({row.year}) — *{row.journal}*  \n"
                    f"  `{pub_id}`"
                )
                with st.expander("Source abstract"):
                    abstract = (
                        row.abstract
                        if pd.notna(row.abstract)
                        else "Abstract not found."
                    )
                    st.write(abstract)


def _render_chat(team: Team) -> None:
    """Render chat history and process one new user message."""
    st.subheader("Team chat")
    history = st.session_state.setdefault("chat_history", [])

    for item in history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            citations = item.get("citations") or []
            if citations:
                publications = _publications_frame().set_index("pub_id")
                with st.expander("Cited publications"):
                    for pub_id in citations:
                        if pub_id in publications.index:
                            row = publications.loc[pub_id]
                            st.markdown(
                                f"- `{pub_id}` — **{row.title}** "
                                f"({row.year}) — *{row.journal}*"
                            )
                        else:
                            st.markdown(f"- `{pub_id}` — not found")
            if item.get("removed_citations"):
                st.caption(
                    "Removed citations not present in the team evidence: "
                    + ", ".join(item["removed_citations"])
                )
            if item.get("insufficient_evidence"):
                st.warning(
                    "The available team evidence does not fully answer this question."
                )

    prompt = st.chat_input(
        "Ask about the team or request a change"
    )
    if not prompt:
        return
    prompt = prompt.strip()
    if not prompt:
        return

    history.append({"role": "user", "content": prompt})
    with st.spinner("Thinking..."):
        try:
            result = handle_chat_turn(team, prompt)
        except Exception as exc:
            history.append(
                {
                    "role": "assistant",
                    "content": f"I couldn't complete that request: {exc}",
                }
            )
            st.session_state["chat_history"] = history
            st.rerun()
            return

    if result.team is not None:
        st.session_state["current_team"] = result.team

    item = {
        "role": "assistant",
        "content": result.assistant_message,
    }
    if result.answer is not None:
        item["citations"] = result.answer.cited_pub_ids
        item["removed_citations"] = result.answer.removed_pub_ids
        item["insufficient_evidence"] = result.answer.insufficient_evidence

    history.append(item)
    st.session_state["chat_history"] = history
    st.rerun()


def main() -> None:
    """Build or reuse the selected team and render the fixed page template."""
    opp_id = st.session_state.get("selected_opp_id")
    if not opp_id:
        st.title("Build a team")
        st.warning(
            "No solicitation selected. Return to the solicitations page and "
            "choose one."
        )
        if st.button("Back to solicitations"):
            st.switch_page("app.py")
        st.stop()

    opp_id = str(opp_id)
    if st.session_state.get("team_opp_id") != opp_id:
        st.session_state["team_opp_id"] = opp_id
        st.session_state.pop("current_team", None)
        st.session_state["chat_history"] = []

    team = st.session_state.get("current_team")
    if team is None or team.opp_id != opp_id:
        with st.spinner("Building the team..."):
            try:
                team = build_team(opp_id)
            except Exception as exc:
                st.error(f"Could not build the team: {exc}")
                if st.button("Back to solicitations"):
                    st.switch_page("app.py")
                st.stop()
        st.session_state["current_team"] = team

    try:
        detail = get_detail(opp_id)
    except GrantsError as exc:
        st.warning(f"Could not load the solicitation header: {exc}")
        detail = None

    if st.button("Back to solicitations"):
        st.switch_page("app.py")

    _render_header(detail, opp_id)
    _render_requirements(team)
    _render_members(team, _publications_frame())
    _render_chat(team)


main()
