"""Hybrid search inside one chunk set: vector and full-text candidates, fused by reciprocal rank, then reranked.

Modes (the eval compares them; the API uses "full"):
- keyword: Postgres full text only (websearch syntax, ts_rank_cd);
- vector: cosine distance to the query embedding only;
- fused: both lists, combined by reciprocal rank fusion;
- full: fused, then the top candidates reranked by the reranker model.
"""

from typing import Literal

from sqlalchemy import func, literal_column, select, union_all
from sqlalchemy.orm import Session

from docintel import models
from docintel.db import ChunkRow, ChunkSet
from docintel.schema import Cite, SearchHit

Mode = Literal["keyword", "vector", "fused", "full"]

CANDIDATES = 50  # from each list
RRF_K = 60
RERANK = 30  # fused candidates the reranker sees


def run(session: Session, chunk_set: ChunkSet, query: str, mode: Mode = "full", limit: int = 10) -> list[SearchHit]:
    """Raises models.ModelServerUnavailable when a mode needs the model server and it cannot answer."""
    in_set = (ChunkRow.org_id == chunk_set.org_id, ChunkRow.chunk_set_id == chunk_set.id)
    ranked = []
    if mode != "keyword":
        distance = ChunkRow.embedding.cosine_distance(models.embed([query], query=True).vectors[0])
        ranked.append(_ranked(in_set, (distance, ChunkRow.ordinal)))
    if mode != "vector":
        tsquery = func.websearch_to_tsquery(literal_column("'english'::regconfig"), query)
        rank_cd = func.ts_rank_cd(ChunkRow.tsv, tsquery)
        ranked.append(_ranked((*in_set, ChunkRow.tsv.op("@@")(tsquery)), (rank_cd.desc(), ChunkRow.ordinal)))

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


def _ranked(where, order):
    """The CANDIDATES best entries by `order`, with their rank (1 = best)."""
    return (
        select(ChunkRow.id, func.row_number().over(order_by=order).label("rank"))
        .where(*where)
        .order_by(*order)
        .limit(CANDIDATES)
    )
