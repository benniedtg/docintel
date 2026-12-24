"""Everything about the GPU provider and how parsing and retrieval reach it. Modal runs both GPU services; the model
server ran on RunPod until rev 3.8 (SPEC §3, docs/modal-models-plan.md).

contract.py          names both sides share: Modal apps and classes, the files a parse call leaves in its volume
Parsing
  parse_app.py       the Modal app `lexer-studio-parse`: GPU containers that run parse_service.py
  parse_service.py   the parse server inside each container (converter processes, chunks shared with helpers)
  remote.py          the worker's side: sends a document to parse_app.py and unpacks the result
Retrieval and answers
  models_app.py      the Modal app `lexer-studio-models`: vLLM's embedding model, reranker and VLM behind one URL
  models.py          the API's and worker's side: OpenAI-compatible calls to the three models
  model_server.py    the managed server's shared state in Postgres: demand, ready, the start estimate
  model_supervisor.py  keeps the server running while there is demand, with requests to it

Deploy the Modal apps from backend/, as modules so that Modal mounts this package with them:

    .venv/bin/modal deploy -m lexer_studio.gpu.parse_app
    .venv/bin/modal deploy -m lexer_studio.gpu.models_app

Nothing here imports at package level: the containers import contract.py and their app module only.
"""
