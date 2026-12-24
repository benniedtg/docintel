"""What makes two extractions the same, for reuse (M3 plan, D9): the parse result, the schema, the instructions, the
model and the extractor's behaviour. Nothing here is stored in the clear: the hashes are one-way."""

import hashlib
import json

from lexer_studio.config import settings

# Bumped when the engine's behaviour changes what it returns: prompts, verification, confidence rules.
# 4: lists; 5: lists inside list items; 6: total rows removed, printed sums filled, x-lexer-studio-infer;
# 7: a party's value read only from another party's lines refused (parties.py);
# 8: prompts sized by the server's token counts, a reply cut off is asked again in parts;
# 9: a quote cut at its length limit is read on to the end of its line
EXTRACTOR_VERSION = 9


def model_id() -> str:
    """The model an extraction is made with, as `model@revision` (the bare model when no revision is pinned)."""
    rev = settings.vlm_revision
    return f"{settings.vlm_model}@{rev}" if rev else settings.vlm_model


def instructions_hash(text: str | None) -> str | None:
    return None if text is None else "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def identity(
    parse_result_id: str | None, document_id: str, schema_hash: str, compiler_version: int, instructions: str | None,
    model: str, extractor_version: int,
) -> str:
    """The reuse hash. Before the document's first final result exists there is no parse result id: the document
    stands in for it until the job resolves one."""
    payload = {
        "parse_result": parse_result_id if parse_result_id is not None else "pending:" + document_id,
        "schema_hash": schema_hash,
        "compiler_version": compiler_version,
        "instructions": instructions_hash(instructions),
        "model": model,
        "extractor_version": extractor_version,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
