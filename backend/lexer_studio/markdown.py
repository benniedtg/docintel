"""Blocks as Markdown. The parse result's chunk and M2a's chunks use the same conventions."""

from lexer_studio.schema import Block


def block_markdown(block: Block, content: str | None = None) -> str:
    """One block as Markdown. `content` replaces the block's own, for a part of a split block."""
    text = block.content if content is None else content
    if block.type == "Title":
        return f"# {text}"
    if block.type == "Section Header":
        return "#" * min((block.level or 1) + 1, 6) + f" {text}"
    if block.type == "List Item":
        return f"- {text}"
    return text


def markdown(blocks: list[Block]) -> str:
    return "\n\n".join(p for p in map(block_markdown, blocks) if p.strip())
