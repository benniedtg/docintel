"""The parse version names the mode and the engine that read the pages, so a result of one is never reused for the
other."""

from lexer_studio.config import settings
from lexer_studio.parse import version


def _version(monkeypatch, mode="fast", **values) -> str:
    for key, value in values.items():
        monkeypatch.setattr(settings, key, value)
    version.parse_version.cache_clear()
    try:
        return version.parse_version(mode)
    finally:
        version.parse_version.cache_clear()


def test_the_document_vlm_and_its_model_change_the_version(monkeypatch):
    fast = _version(monkeypatch)
    ovis = _version(monkeypatch, "vision", vlm_parser_model="ovisocr3")
    paddle = _version(monkeypatch, "vision", vlm_parser_model="paddleocr-vl")
    assert len({fast, ovis, paddle}) == 3


def test_the_vlm_model_setting_alone_leaves_the_fast_version(monkeypatch):
    assert _version(monkeypatch, vlm_parser_model="ovisocr3") == _version(monkeypatch, vlm_parser_model="paddleocr-vl")


def test_fast_is_the_version_without_a_mode(monkeypatch):
    version.parse_version.cache_clear()
    assert version.parse_version() == version.parse_version("fast") != version.parse_version("vision")
