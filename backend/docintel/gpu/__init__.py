"""Everything about the GPU provider and how parsing and retrieval reach it. Modal runs both GPU services; RunPod ran
the model server until rev 3.8 (SPEC §3, docs/modal-models-plan.md) and is removed once the move is verified.

contract.py          names both sides share: Modal apps and classes, the files a parse call leaves in its volume
Parsing
  parse_app.py       the Modal app `docintel-parse`: GPU containers that run parse_service.py
  parse_service.py   the parse server inside each container (converter processes, chunks shared with helpers)
  remote.py          the worker's side: sends a document to parse_app.py and unpacks the result
Retrieval and answers
  models_app.py      the Modal app `docintel-models`: vLLM's embedding model, reranker and VLM behind one URL
  models.py          the API's and worker's side: OpenAI-compatible calls to the three models
  model_server.py    the managed server's shared state in Postgres: demand, ready, the start estimate
  model_supervisor.py  starts the server when there is demand and stops it when idle
  runpod.py          RunPod's API for the supervisor's pods, until the move to Modal is verified

Deploy the Modal apps from backend/, as modules so that Modal mounts this package with them:

    .venv/bin/modal deploy -m docintel.gpu.parse_app
    .venv/bin/modal deploy -m docintel.gpu.models_app

Nothing here imports at package level: the containers import contract.py and their app module only.
"""
