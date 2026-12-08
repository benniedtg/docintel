from enum import StrEnum


class ErrorCode(StrEnum):
    """Failure codes shown to API clients and in Studio (SPEC.md §4)."""

    UNSUPPORTED_TYPE = "unsupported_type"
    FILE_TOO_LARGE = "file_too_large"
    TOO_MANY_PAGES = "too_many_pages"
    ENCRYPTED = "encrypted"
    CORRUPT = "corrupt"
    TIMEOUT = "timeout"
    PAGE_FAILED = "page_failed"
    INCOMPLETE = "incomplete"  # a page did not finish and the engine gave no page-specific cause
    WORKER_LOST = "worker_lost"
    MODEL_SERVER_UNAVAILABLE = "model_server_unavailable"
    MODEL_SERVER_STARTING = "model_server_starting"  # managed: the model server is starting; retry after eta_s
    ANSWER_FAILED = "answer_failed"  # ask: the model's reply was cut off, refused or invalid
    PARSE_FAILED = "parse_failed"  # extract: the document's parse failed, so there is nothing to extract from
    INTERNAL = "internal"


class ProcessingError(Exception):
    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message
