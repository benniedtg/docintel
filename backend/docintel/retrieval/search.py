"""Hybrid search inside one chunk set: vector and full-text candidates, fused by reciprocal rank, then reranked.

Modes (the eval compares them; the API uses "full"):
- keyword: Postgres full text only. A plain question finds entries holding any of its words, those holding all of
  them first, then by ts_rank_cd; a query in websearch syntax (quotes, -word, or) keeps its meaning;
- vector: cosine distance to the query embedding only;
- fused: both lists, combined by reciprocal rank fusion;
- full: fused, then the top candidates reranked by the reranker model.
"""

from typing import Literal

from sqlalchemy import Text, cast, func, literal_column, select, union_all
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.orm import Session

from docintel.gpu import models
from docintel.db import ChunkRow, ChunkSet
from docintel.schema import Cite, SearchHit

Mode = Literal["keyword", "vector", "fused", "full"]

CANDIDATES = 50  # from each list
RRF_K = 10  # at 60, an entry in one list only, even at rank 1, fell behind dozens in both (docs/m2c-eval.md)
RERANK = 30  # fused candidates the reranker sees


def run(session: Session, chunk_set: ChunkSet, query: str, mode: Mode = "full", limit: int = 10) -> list[SearchHit]:
    """Raises models.ModelServerUnavailable when a mode needs the model server and it cannot answer."""
    in_set = (ChunkRow.org_id == chunk_set.org_id, ChunkRow.chunk_set_id == chunk_set.id)
    ranked = []
    if mode != "keyword":
        distance = ChunkRow.embedding.cosine_distance(models.embed([query], query=True).vectors[0])
        ranked.append(_ranked(in_set, (distance, ChunkRow.ordinal)))
    if mode != "vector":
        all_q = func.websearch_to_tsquery(literal_column("'english'::regconfig"), query)
        if _plain(query):
            # Any word matches; entries holding every word come first. Phrase groups survive the rewrite, as `<->`
            # binds tighter than `&` and `|`.
            any_q = cast(func.replace(cast(all_q, Text), " & ", " | "), TSQUERY)
            order = (ChunkRow.tsv.op("@@")(all_q).desc(), func.ts_rank_cd(ChunkRow.tsv, any_q).desc(), ChunkRow.ordinal)
            ranked.append(_ranked((*in_set, ChunkRow.tsv.op("@@")(any_q)), order))
        else:
            rank_cd = func.ts_rank_cd(ChunkRow.tsv, all_q)
            ranked.append(_ranked((*in_set, ChunkRow.tsv.op("@@")(all_q)), (rank_cd.desc(), ChunkRow.ordinal)))

    lists = union_all(*ranked).subquery() if len(ranked) > 1 else ranked[0].subquery()
    fused = (
        select(lists.c.id, func.sum(1.0 / (RRF_K + lists.c.rank)).label("score")).group_by(lists.c.id).subquery()
    )
    rows = session.execute(
        select(ChunkRow, fused.c.score)
        .join(fused, fused.c.id == ChunkRow.id)
        .order_by(fused.c.score.desc(), ChunkRow.ordinal)
        .limit(RERANK if mode == "full" else limit)
    ).all()

    scored = [(row, float(score)) for row, score in rows]
    if mode == "full" and scored:
        relevance = models.rerank(query, [row.embed for row, _ in scored])
        scored = sorted(
            ((row, r) for (row, _), r in zip(scored, relevance, strict=True)), key=lambda s: (-s[1], s[0].ordinal)
        )
    return [
        SearchHit(
            chunk_id=row.id, kind=row.kind, score=score, content=row.content, pages=row.pages,
            blocks=[Cite.model_validate(c) for c in row.cites],
        )
        for row, score in scored[:limit]
    ]


def _plain(query: str) -> bool:
    """No websearch syntax: no quote, no word starting with "-", no standalone "or". Only a plain query may become
    an any-word query: the rewrite would turn "and not X" into "or not X", which matches nearly every entry."""
    return '"' not in query and not any(w.startswith("-") or w.lower() == "or" for w in query.split())


def _ranked(where, order):
    """The CANDIDATES best entries by `order`, with their rank (1 = best)."""
    return (
        select(ChunkRow.id, func.row_number().over(order_by=order).label("rank"))
        .where(*where)
        .order_by(*order)
        .limit(CANDIDATES)
    )
