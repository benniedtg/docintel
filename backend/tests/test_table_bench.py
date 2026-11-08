from types import SimpleNamespace

from tools.table_bench import teds, tree_from_cells, tree_from_html

REFERENCE = """<table>
<tr><td></td><th>2024</th><th>2025</th></tr>
<tr><td colspan="3">Income</td></tr><tr></tr>
<tr><td>Sales</td><td>1,200</td><td>1,350</td></tr>
</table>"""


def cell(row, col, text, col_span=1):
    return SimpleNamespace(row=row, col=col, row_span=1, col_span=col_span, text=text)


def test_cells_matching_the_reference_score_one():
    # the empty top-left cell is not emitted, as a parse leaves it out
    cells = [cell(0, 1, "2024"), cell(0, 2, "2025"), cell(1, 0, "Income", col_span=3),
             cell(2, 0, "Sales"), cell(2, 1, "1,200"), cell(2, 2, " 1,350\n")]
    assert teds(tree_from_cells(cells), tree_from_html(REFERENCE)) == 1.0


def test_text_errors_cost_less_than_structure_errors():
    reference = tree_from_html(REFERENCE)
    typo = [cell(0, 1, "2024"), cell(0, 2, "2025"), cell(1, 0, "Incone", col_span=3),
            cell(2, 0, "Sales"), cell(2, 1, "1,200"), cell(2, 2, "1,350")]
    split = [cell(0, 1, "2024"), cell(0, 2, "2025"), cell(1, 0, "Income"),
             cell(2, 0, "Sales"), cell(2, 1, "1,200"), cell(2, 2, "1,350")]
    assert teds(tree_from_cells(typo), reference, structure_only=True) == 1.0
    assert 0.9 < teds(tree_from_cells(typo), reference) < 1.0
    assert teds(tree_from_cells(split), reference, structure_only=True) < 1.0
    assert teds(tree_from_cells(split), reference) < teds(tree_from_cells(typo), reference)


def test_html_without_a_table_gives_none():
    assert tree_from_html("<p>no table</p>") is None
