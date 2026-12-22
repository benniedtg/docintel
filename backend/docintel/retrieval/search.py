"""Hybrid search inside one or many chunk sets (a document's, or a notebook's files'): vector and full-text
candidates, fused by reciprocal rank, then reranked.

Modes (the eval compares them; the API uses "full"):
- keyword: Postgres full text only. A plain question finds entries holding any of its words, those holding all of
  them first, then by ts_rank_cd; a query in websearch syntax (quotes, -word, or) keeps its meaning;
- vector: cosine distance to the query embedding only;
- fused: both lists, combined by reciprocal rank fusion;
- full: fused, then the top candidates reranked by the reranker model.
"""

from collections.abc import Sequence
from typing import Literal

from sqlalchemy import Text, cast, func, literal_column, select, text, union_all
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.orm import Session

from docintel.gpu import models
from docintel.db import ChunkRow, ChunkSet
from docintel.schema import Cite, SearchHit

Mode = Literal["keyword", "vector", "fused", "full"]

CANDIDATES = 50  # from each list
RRF_K = 10  # at 60, an entry in one list only, even at rank 1, fell behind dozens in both (docs/m2c-eval.md)
RERANK = 30  # fused candidates the reranker sees
# Reserve room in the fused list for other sources even when a file contributes different hits to each candidate list.
CANDIDATES_PER_SOURCE = RERANK // 3


def run(
    session: Session, chunk_sets: ChunkSet | Sequence[ChunkSet], query: str, mode: Mode = "full", limit: int = 10,
    *, cover_sources: bool = False,
) -> list[SearchHit]:
    """Raises models.ModelServerUnavailable when a mode needs the model server and it cannot answer. The sets are of
    one organization; each hit says which set it came from (`chunk_set_id`). Notebook chat caps each source's share
    of a candidate list before fusion so a long file cannot supply every passage."""
    sets = [chunk_sets] if isinstance(chunk_sets, ChunkSet) else list(chunk_sets)
    if not sets:
        return []
    in_sets = _in_sets(sets)
    per_source = cover_sources and len(sets) > 1
    ranked = []
    if mode != "keyword":
        ranked.append(vector_candidates(in_sets, models.embed([query], query=True).vectors[0], per_source=per_source))
    if mode != "vector":
        ranked.append(keyword_candidates(in_sets, query, per_source=per_source))

    lists = union_all(*ranked).subquery() if len(ranked) > 1 else ranked[0].subquery()
    fused = (
        select(lists.c.id, func.sum(1.0 / (RRF_K + lists.c.rank)).label("score")).group_by(lists.c.id).subquery()
    )
    plan_with_values(session)
    rows = session.execute(
        select(ChunkRow, fused.c.score)
        .join(fused, fused.c.id == ChunkRow.id)
        .order_by(fused.c.score.desc(), ChunkRow.ordinal, ChunkRow.id)
        .limit(RERANK if mode == "full" else limit)
    ).all()

    scored = [(row, float(score)) for row, score in rows]
    if mode == "full" and scored:
        relevance = models.rerank(query, [row.embed for row, _ in scored])
        scored = sorted(
            ((row, r) for (row, _), r in zip(scored, relevance, strict=True)),
            key=lambda s: (-s[1], s[0].ordinal, s[0].id),
        )
    return [hit(row, score) for row, score in scored[:limit]]


def hit(row: ChunkRow, score: float) -> SearchHit:
    return SearchHit(
        chunk_id=row.id, kind=row.kind, score=score, content=row.content, pages=row.pages,
        blocks=[Cite.model_validate(c) for c in row.cites], chunk_set_id=row.chunk_set_id,
    )


def openings(session: Session, sets: Sequence[ChunkSet]) -> dict[str, SearchHit]:
    """The first indexed text chunk of each file, for context alongside that file's search hits."""
    rows = session.scalars(select(ChunkRow).where(*_in_sets(sets), ChunkRow.kind == "chunk", ChunkRow.ordinal == 0))
    return {row.chunk_set_id: hit(row, 0.0) for row in rows}


def plan_with_values(session: Session) -> None:
    """Plan this transaction's queries with their values. psycopg prepares a statement it has sent five times, and
    Postgres may then plan it without them: the keyword query parsed its words again for every row it read (p95 over
    200 files on the VPS: 1.7-5.3 s, and 0.7 s planned with them)."""
    session.execute(text("SET LOCAL plan_cache_mode = force_custom_plan"))


def _in_sets(sets: Sequence[ChunkSet]) -> tuple:
    """The filter of both candidate lists: these sets, of their organization. Ties break on ordinal then id, so the
    order across sets is stable (within one set the ordinal alone decides, as before)."""
    return (ChunkRow.org_id == sets[0].org_id, ChunkRow.chunk_set_id.in_([s.id for s in sets]))


def vector_candidates(in_sets: tuple, vector: list[float], *, per_source: bool = False):
    """The CANDIDATES entries nearest to `vector`, with their rank (exact distance)."""
    return _ranked(in_sets, (ChunkRow.embedding.cosine_distance(vector), ChunkRow.ordinal, ChunkRow.id), per_source)


def keyword_candidates(in_sets: tuple, query: str, *, per_source: bool = False):
    """The CANDIDATES best full-text matches for `query`, with their rank."""
    all_q = func.websearch_to_tsquery(literal_column("'english'::regconfig"), query)
    if _plain(query):
        # Any word matches; entries holding every word come first. Phrase groups survive the rewrite, as `<->`
        # binds tighter than `&` and `|`.
        any_q = cast(func.replace(cast(all_q, Text), " & ", " | "), TSQUERY)
        order = (
            ChunkRow.tsv.op("@@")(all_q).desc(), func.ts_rank_cd(ChunkRow.tsv, any_q).desc(), ChunkRow.ordinal,
            ChunkRow.id,
        )
        condition = ChunkRow.tsv.op("@@")(any_q)
    else:
        order = (func.ts_rank_cd(ChunkRow.tsv, all_q).desc(), ChunkRow.ordinal, ChunkRow.id)
        condition = ChunkRow.tsv.op("@@")(all_q)
    return _ranked((*in_sets, condition), order, per_source)


def _plain(query: str) -> bool:
    """No websearch syntax: no quote, no word starting with "-", no standalone "or". Only a plain query may become
    an any-word query: the rewrite would turn "and not X" into "or not X", which matches nearly every entry."""
    return '"' not in query and not any(w.startswith("-") or w.lower() == "or" for w in query.split())


def _ranked(where, order, per_source: bool):
    """The CANDIDATES best entries by `order`, with their rank (1 = best)."""
    rank = func.row_number().over(order_by=order).label("rank")
    if per_source:
        source_rank = func.row_number().over(partition_by=ChunkRow.chunk_set_id, order_by=order).label("source_rank")
        rows = select(ChunkRow.id, rank, source_rank).where(*where).subquery()
        return (
            select(rows.c.id, func.row_number().over(order_by=rows.c.rank).label("rank"))
            .where(rows.c.source_rank <= CANDIDATES_PER_SOURCE)
            .order_by(rows.c.rank)
            .limit(CANDIDATES)
        )
    return (
        select(ChunkRow.id, rank)
        .where(*where)
        .order_by(*order)
        .limit(CANDIDATES)
    )
