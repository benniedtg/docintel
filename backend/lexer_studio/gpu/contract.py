"""The names both sides of each GPU connection agree on: the Modal apps and classes, and the files a parse call
leaves in its volume. The Modal apps (parse_app.py, models_app.py) import this inside their containers, where only
the standard library and modal are installed, so it imports nothing else."""

# The GPU parse service: parse_app.py deploys it; remote.py, called from the worker's converter, calls it by these
# names. settings.parse_service names the app the worker uses (empty: parse on the worker only).
PARSE_APP = "lexer-studio-parse"
PARSE_CLASS = "Parser"
ORIGINAL, RESULT = "original", "result.tar"  # in the caller's ephemeral volume: the upload, and the result archive
RESULT_JSON = "result.json"  # the response, inside the archive (parse_service.py writes it)

# The model server: models_app.py deploys it; the URL serves /v1/embeddings, /v1/rerank and /v1/chat/completions,
# which models.py calls.
MODELS_APP = "lexer-studio-models"
MODELS_CLASS = "Models"
