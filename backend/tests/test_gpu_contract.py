"""The GPU package's two sides agree (lexer_studio/gpu): the Modal apps load as modules, under the names their clients
call, and contract.py stays importable in a container that has only the standard library and modal."""

import ast
import importlib
import importlib.util
from pathlib import Path

from lexer_studio.gpu import contract, models, remote

GPU = Path(contract.__file__).parent


def test_the_modal_apps_load_under_the_names_their_clients_use():
    parse_app = importlib.import_module("lexer_studio.gpu.parse_app")
    models_app = importlib.import_module("lexer_studio.gpu.models_app")
    assert parse_app.app.name == contract.PARSE_APP
    assert hasattr(parse_app, contract.PARSE_CLASS)
    assert models_app.app.name == contract.MODELS_APP
    assert hasattr(models_app, contract.MODELS_CLASS)


def test_the_parse_app_starts_the_parse_server_that_exists():
    source = (GPU / "parse_app.py").read_text()
    assert '"-m", "lexer_studio.gpu.parse_service"' in source
    assert importlib.util.find_spec("lexer_studio.gpu.parse_service") is not None


def test_both_sides_of_a_parse_call_use_the_contract_names():
    assert (remote.ORIGINAL, remote.RESULT) == (contract.ORIGINAL, contract.RESULT)
    assert remote.RESULT_JSON == f"./{contract.RESULT_JSON}"


def test_contract_and_package_import_only_the_standard_library():
    for name in ("contract.py", "__init__.py"):
        tree = ast.parse((GPU / name).read_text())
        imported = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
        assert imported == [], f"{name} imports {[ast.unparse(n) for n in imported]}"


def test_the_model_client_is_the_one_retrieval_uses():
    from lexer_studio.retrieval import answer, search

    assert search.models is models and answer.models is models
