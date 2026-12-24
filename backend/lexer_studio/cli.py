import argparse
import logging


JOB_KINDS = ("parse", "index", "extract")


def _kinds(value: str) -> list[str]:
    kinds = [k.strip() for k in value.split(",") if k.strip()]
    unknown = [k for k in kinds if k not in JOB_KINDS]
    if not kinds or unknown:
        bad = ", ".join(unknown) or repr(value)
        raise argparse.ArgumentTypeError(f"unknown job kind {bad}: use {', '.join(JOB_KINDS)}")
    return kinds


def main() -> None:
    parser = argparse.ArgumentParser(prog="lexer-studio")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="create database tables")
    org = sub.add_parser("create-org", help="create an organization and print its API key")
    org.add_argument("name")
    org.add_argument("--scope", action="append", default=[], help="extra permission, e.g. documents:delete")
    grant = sub.add_parser("grant-scope", help="give an API key an extra permission")
    grant.add_argument("key_prefix", help="the key's first 12 characters (dik_...)")
    grant.add_argument("scope", help="e.g. documents:delete")
    api = sub.add_parser("api", help="run the HTTP API")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    worker = sub.add_parser("worker", help="run a worker (parse, index and extract jobs)")
    worker.add_argument(
        "--kinds", type=_kinds, help="comma-separated job kinds to run (parse, index, extract); default all. "
        "Without parse, no parse models are loaded.",
    )
    reindex = sub.add_parser("reindex", help="queue indexing for documents with no index for their current settings")
    reindex.add_argument("--document", help="only this document id")
    sub.add_parser("models-check", help="check the model servers (embedding and reranker) answer as search needs")
    sub.add_parser("models-supervisor", help="keep the model server running while retrieval needs it")
    sub.add_parser("janitor", help="run deletion cleanup and the retention sweep")
    sub.add_parser("apply-deletion-ledger", help="after restoring a backup: delete again what the ledger says is deleted")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.command == "init-db":
        from lexer_studio.db import init_db

        init_db()
    elif args.command == "create-org":
        from lexer_studio.auth import create_org
        from lexer_studio.db import SessionLocal, init_db

        init_db()
        with SessionLocal() as session:
            org, key = create_org(session, args.name, tuple(args.scope))
        print(f"org_id:  {org.id}\napi_key: {key}  (shown once; store it now)")
    elif args.command == "grant-scope":
        from lexer_studio.auth import grant_scope
        from lexer_studio.db import SessionLocal, init_db

        init_db()
        with SessionLocal() as session:
            key = grant_scope(session, args.key_prefix, args.scope)
        print(f"{key.prefix}...: {', '.join(key.scopes)}")
    elif args.command == "api":
        import uvicorn

        uvicorn.run("lexer_studio.api:app", host=args.host, port=args.port)
    elif args.command == "worker":
        from lexer_studio.worker import run

        run(kinds=args.kinds)
    elif args.command == "reindex":
        from lexer_studio.config import settings
        from lexer_studio.db import SessionLocal, init_db
        from lexer_studio.retrieval.indexing import reindex

        if not settings.embedding_url:
            raise SystemExit("LEXER_STUDIO_EMBEDDING_URL is not set: index jobs would have no model server.")
        init_db()
        with SessionLocal() as session:
            queued = reindex(session, args.document)
        print(f"queued {len(queued)} index job(s)")
    elif args.command == "models-check":
        from lexer_studio.gpu.models import ModelServerUnavailable, check

        try:
            print("\n".join(check()))
        except (ModelServerUnavailable, AssertionError) as e:
            raise SystemExit(f"models-check failed: {e}") from None
    elif args.command == "models-supervisor":
        from lexer_studio.gpu.model_supervisor import run

        run()
    elif args.command == "janitor":
        from lexer_studio.deletion import run

        run()
    elif args.command == "apply-deletion-ledger":
        from lexer_studio.db import init_db
        from lexer_studio.deletion import apply_ledger, process_one

        init_db()
        print(f"reopened {apply_ledger()} deletion(s)")
        while process_one():
            pass


if __name__ == "__main__":
    main()
