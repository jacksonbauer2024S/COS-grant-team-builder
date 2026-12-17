# Grants.gov Team Builder

A Streamlit app that browses open Grants.gov solicitations and builds an
explainable, reproducible team of Virginia Tech College of Science faculty. It
retrieves publication evidence, scores faculty in deterministic Python, selects
a team, assigns grounded roles, and supports follow-up questions and team
changes through chat.

## Overview

1. **Solicitations** (`app.py`): refresh, filter, sort, and preview open
   opportunities, then hand off to team building.
2. **Build a team** (`pages/team_builder.py`): a fixed template with the
   solicitation header, requirement coverage, member cards, cited
   publications, and chat.

The pipeline is a **workflow**, not an autonomous agent. Code controls every
step. The LLM handles only narrow language tasks: extracting requirements,
writing search phrasings, assigning roles and justifications, routing chat
messages, and answering questions from team evidence.

## Quick start

### 1. Environment

Python 3.11+. Use the course environment or a venv:

```bash
conda activate ads_5984
# or
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configuration

```bash
cp .env.example .env   # never commit .env
```

```text
VT_ARC_API_KEY=...
VT_ARC_BASE_URL=https://llm-api.arc.vt.edu/api/v1
VT_ARC_MODEL=vt-arc-llm
ELSEVIER_API_KEY=...
FACULTY_SOURCE=csv            # csv | elsevier
CHROMA_DIR=/path/to/chroma    # optional, keeps a separate index per source
```

`core/config.py` falls back to the legacy `OPEN_AI_*` names. The `vt-arc-llm`
alias currently resolves to `DeepSeek-V4.1-Flash`, and the resolved model is
logged with every call.

### 3. Data

Unzip the course downloads into `data/`:

```text
data/authors.csv        # CoS roster + UDC metrics
data/publications.csv   # Elsevier publication snapshot + abstracts
```

### 4. Build the index

```bash
python -m core.index --build                     # skips if built, add --force to rebuild
python -m core.index --query "protein folding"   # sanity check
```

One Chroma document per publication, embedded with
`sentence-transformers/all-MiniLM-L6-v2` (pinned in `config.yaml`). Uses CUDA
when available, otherwise CPU (about 3-4 minutes for ~20k publications).

### 5. Run

```bash
python -m core.grants    # optional, the page 1 Refresh button does the same
streamlit run app.py
```

Select a solicitation, click **Build a team**, and use the chat on page 2.

## Pipeline

1. Load solicitation detail (cached by opportunity id).
2. Extract 3-8 structured requirements (one LLM call, cached).
3. Write three search phrasings per requirement (one LLM call, cached).
4. Query ChromaDB for each phrasing and merge results with reciprocal rank
   fusion (RRF).
5. Score faculty per requirement from semantic evidence plus metrics.
6. Select a team with deterministic greedy coverage.
7. Assign roles and justifications (one LLM call, cached).
8. Verify every cited publication id against the evidence provided.
9. Render with the fixed Streamlit template.

Chat follow-up:

```text
message -> classify (change_team | question)
  change:   isolated critic -> parse -> resolve names in code
            -> merge constraints -> rebuild team -> verify grounding
  question: answer from current team evidence -> verify cited ids
```

Ambiguous or unknown names return candidates and ask for clarification instead
of guessing. The critic sees only the requirements, current team, and
requested change, not the chat history.

## Design Choice: Retrieval with ChromaDB

We use a vector database, not GraphRAG. Each publication is one ChromaDB
document, embedded with a sentence transformer and compared by cosine
similarity. For each requirement, an LLM generates three research-like search
phrases, and their results are merged with reciprocal rank fusion (RRF).

Since retrieval depends on text similarity and the only relationship we need
is publication to author, a graph database would add complexity without
improving results.

**Reproducible.** LLM calls use temperature 0 and a fixed seed, and outputs
are cached by their inputs. Scoring, ranking, and selection are deterministic,
pure Python. The vector index records its embedding model and faculty source,
and the app rejects mismatches. Clearing the caches reruns the LLM layer for
testing.

**Explainable.** Each member has requirement scores and the publications that
support them. LLM-written roles and justifications must cite those
publications. Every citation is verified and members with no valid citations
are flagged. Chat answers are verified the same way. The UI shows the
solicitation, requirement coverage, metrics, cited publications with
abstracts, and warnings for uncovered requirements.

**Rational.** Team selection is rule based, not decided by the LLM. It enforces
required and excluded faculty, then adds the best candidate for each uncovered
requirement. Each member counts only toward the requirement they were selected
for. Remaining slots are filled to five by overall score. Scores combine
semantic match, recency, citations, H-index, and journal prestige, and missing
metrics are dropped with weights renormalized.

## Implementation details

### Scoring

- RRF score is `1 / (rrf_k + rank)` with a fixed `rrf_k` from `config.yaml`.
- Each member's top three publications per requirement get exponential recency
  decay (5-year half-life), then the semantic score is min-max normalized
  within the requirement.
- Weights live in `config.yaml`. The `h_index` weight applies to the mean of
  the available H-index and H5 percentile ranks.
- Missing metrics are dropped and remaining weights renormalized. Values are
  never imputed.
- Overall score is the mean per-requirement score, with no evidence counting
  as zero.

### Selection

- Required faculty are locked in and excluded faculty filtered out.
- Greedy coverage adds the best remaining candidate for an uncovered
  requirement until all are covered or `team_size_max` is reached.
- Coverage is strict. Extra evidence supports justifications but does not
  count as coverage.
- Remaining slots are filled to `team_size_min` by overall score. Default is
  exactly five members with one PI.
- Ties break by faculty, requirement, or publication id.

### Caching and grounding

- Requirements are cached by opportunity id, phrasings by opportunity id +
  requirements hash, roles by opportunity + member ids + constraints +
  requirements hash, and chat outputs by exact prompt + model.
- `--force` reruns the role LLM and may produce a different but still grounded
  assignment. The cache is the reproducibility mechanism.
- `verify_grounding()` drops cited ids not in the evidence sent to the LLM,
  records every removal, and flags members left without a valid citation.

### Cost and latency

- A new build makes 1-3 LLM calls. Cached reruns reuse them.
- Caps: 8 LLM calls per build, 6 per chat turn. Chat rebuilds use
  `reset_budget=False` so they count against the chat cap.
- Every call is logged with purpose, prompt, response, model, and timestamp.
- The index build is the largest one-time cost. Queries are fast because the
  embedding model stays loaded.

### Elsevier source

`FACULTY_SOURCE=elsevier` uses `ElsevierFacultySource` behind the same
interface as the CSV source:

- Live Scopus Search (`AU-ID(...)`, paginated) supplies current metadata and
  full author lists.
- `publications.csv` supplies abstracts and keywords for its 21,485 EIDs.
- Abstract Retrieval runs only for EIDs missing from that snapshot.
- Raw responses are cached under `data/cache/elsevier/`, so reruns use no
  quota.
- Requests use the `X-ELS-APIKey` header with exponential backoff on 429/5xx.

The key has a 20,000-request weekly quota, and a full live rebuild would need
about that many Abstract Retrieval calls, so the CSV snapshot hybrid is
intentional. The live source returns ~20,653 publications with a CoS author
(CSV: 20,060).

Build a matching index before switching sources:

```bash
# Separate Elsevier index (keeps the CSV index)
FACULTY_SOURCE=elsevier CHROMA_DIR=/tmp/chroma_elsevier \
  python -m core.index --build --force

# Or replace the default index
FACULTY_SOURCE=elsevier python -m core.index --build --force
```

The default source is CSV, so the app works without an Elsevier key.

## CLI reference

```bash
python -m core.llm                       # LLM connectivity check
python -m core.grants                    # Grants.gov refresh + one detail fetch
python -m core.faculty [--inspect]       # faculty metrics and data inspection
python -m core.index --build [--force]
python -m core.index --query "protein folding"

python -m core.pipeline --opp 357305 --show-requirements   # requirements + phrasings
python -m core.pipeline --opp 357305 --draft               # LLM-free scores and coverage
python -m core.pipeline --opp 357305                       # full grounded team
python -m core.pipeline --opp 357305 --exclude <faculty_id> --require <faculty_id>
python -m core.pipeline --opp 357305 --force
```

Faculty ids are stable. The one duplicated Scopus id includes a name slug
(e.g. `56940337900:driscoll-anne-r`).

## Tests

LLM-free, using the real CSV data and the cached example opportunity `357305`:

```bash
python -m core.index --build
python -m core.pipeline --opp 357305   # prepares caches
python -m pytest tests -q
```

Integration tests skip if the index or caches are missing. **13 tests
passing**, covering:

- deterministic drafts and cached teams for identical inputs
- excluded faculty never appear, required faculty always appear
- strict one-requirement-per-member coverage
- the scoring phase never calls the LLM
- final team is valid and grounded
- chat routing for changes, rejections, ambiguous names, and questions
- name resolution and constraint merging

## Project layout

```text
app.py                  # Page 1: solicitation browser
pages/team_builder.py   # Page 2: team template + chat
core/config.py          # .env + config.yaml + overrides
core/models.py          # Pydantic schemas
core/llm.py             # validated, capped, logged LLM wrapper
core/grants.py          # Grants.gov harvester, archive, detail cache
core/faculty.py         # CSV/Elsevier faculty sources + metrics
core/index.py           # ChromaDB build/query + pub-author map
core/pipeline.py        # requirements -> retrieval -> scoring -> team -> roles
core/chat.py            # classifier, critic, changes, Q&A
config.yaml             # team size, weights, k, caps, embedding model
data/                   # input CSVs + generated state, caches, index
logs/                   # llm_calls.jsonl + index_builds.jsonl
tests/                  # pipeline, role, and chat tests
```

## Generated files

Gitignored: `.env`, `data/chroma/`, `data/cache/`, `logs/`, `.venv/`,
`__pycache__/`, `.pytest_cache/`.

| Path | Contents |
|---|---|
| `data/solicitations.json`, `data/archive.json` | Refresh state |
| `data/cache/opportunities/` | Opportunity detail |
| `data/cache/requirements/`, `data/cache/queries/` | Requirement and phrasing LLM outputs |
| `data/cache/teams/` | Final roles and justifications |
| `data/cache/chat/` | Chat LLM outputs |
| `data/cache/elsevier/` | Raw Scopus responses |
| `logs/` | LLM call and index build audit logs |

For a submission zip, include the code, README, and both input CSVs. Small
caches are optional for exact justification reproduction. Exclude `.env`,
virtual environments, Python caches, `data/chroma/`, and
`data/cache/elsevier/`, which the commands above rebuild.

## Known limitations

- **Strict coverage**: five members and up to eight requirements can leave
  gaps (R6-R8 in `357305`). The UI warns instead of claiming coverage.
- **Solicitation table**: `search2` summaries lack award amount and funding
  category, so those appear only in the detail preview.
- **Hyper-authored publications** count toward raw publication and citation
  totals with no special handling.
- **Prestige** uses the author-level UDC `Top Journal Quartile %`. No
  per-publication journal metric is available.
- **Emails** are not in `authors.csv`, so none are shown.
- **Live Elsevier data** includes in-press 2027 records, shifting the recent
  window to 2023-2027 (CSV: 2022-2026).
- **LLM nondeterminism**: the hosted model can vary across fresh calls even at
  temperature 0. Caches provide reproducibility, and `--force` bypasses them.

## Data sources

- Grants.gov `search2` / `fetchOpportunity` (public)
- Virginia Tech UDC `authors.csv` (CoS roster and metrics)
- Elsevier `publications.csv` snapshot, plus optional live Scopus Search and
  Abstract Retrieval