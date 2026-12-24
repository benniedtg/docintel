"""A document VLM as the page parser (M4 Part B, phase B2): a model's reply for one page, as the same blocks today's
parser writes. Kept out of lexer_studio/parse, whose files make up parse_version, until the VLM parser is rolled out.

    reader (ovis, paddle) -> Regions -> blocks.page_blocks (text layer, cells, confidence) -> page.parse_page
"""
