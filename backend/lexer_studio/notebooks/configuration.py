"""The configuration a notebook holds and copies into each of its files' documents."""

from dataclasses import dataclass
from typing import ClassVar

from pydantic import ValidationError

from lexer_studio.notebooks.errors import NotebookError
from lexer_studio.schema import EnhanceConfig, ParseConfig, RetrievalConfig


@dataclass(frozen=True)
class NotebookConfig:
    """`values` is the config as stored: {parsing, enhance, retrieval: {chunking, table_summaries}}."""

    PARTS: ClassVar[dict] = {"parsing": ParseConfig, "enhance": EnhanceConfig, "retrieval": RetrievalConfig}

    values: dict

    @classmethod
    def read(cls, raw) -> "NotebookConfig":
        """A client's config, each part validated by the document's own model and defaulted when absent. A client's
        retrieval.enabled and file_context are ignored: a notebook's files are always indexed, with file context, and
        both are set true when the config is copied into a document (document_settings)."""
        raw = {} if raw is None else raw
        if not isinstance(raw, dict):
            raise NotebookError.invalid("config must be an object.")
        unknown = sorted(set(raw) - set(cls.PARTS))
        if unknown:
            raise NotebookError.invalid(f"Unknown config fields: {', '.join(unknown)}.")
        out = {}
        for name, model in cls.PARTS.items():
            try:
                out[name] = model.model_validate(raw.get(name, {})).model_dump()
            except ValidationError as e:
                raise NotebookError.invalid(f"config.{name}: {e.errors()[0]['msg']}") from None
        for field in ("enabled", "file_context"):
            del out["retrieval"][field]
        del out["parsing"]["spreadsheet"]  # a notebook takes no spreadsheets
        out["enhance"]["correct"] = sorted(set(out["enhance"]["correct"]))  # the order of a set is no change
        return cls(out)

    def merged(self, raw) -> "NotebookConfig":
        """A PATCH's config: a top-level section it leaves out keeps its stored value; one it gives is validated
        whole."""
        return self.read({**self.values, **raw} if isinstance(raw, dict) else raw)

    @property
    def parsing(self) -> ParseConfig:
        return ParseConfig.model_validate(self.values["parsing"])

    def reparses(self, old: "NotebookConfig") -> bool:
        """Whether files made with `old` have to be parsed again, not only indexed."""
        return any(self.values[part] != old.values[part] for part in ("parsing", "enhance"))

    def document_settings(self) -> tuple[RetrievalConfig, EnhanceConfig, ParseConfig]:
        """The config as a file's document settings, with retrieval and file context always on."""
        retrieval = RetrievalConfig.model_validate({**self.values["retrieval"], "enabled": True, "file_context": True})
        return retrieval, EnhanceConfig.model_validate(self.values["enhance"]), self.parsing
