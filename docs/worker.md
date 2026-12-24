# Running the parse worker

The worker is a long-running process: `lexer-studio worker` (in `backend/`). It loads the
models once (about 10 s), then claims parse jobs from Postgres one at a time.

## How it behaves

- **Ownership.** A claimed job has a 60 s lease (`LEXER_STUDIO_LEASE_S`). A heartbeat
  thread renews it every 20 s while the parse runs. If the worker dies, renewals stop
  and another worker re-claims the job within a minute. Renewal and completion are
  fenced on the attempt number and an unexpired lease, so a stale worker never
  publishes.
- **Time limits.** Pages are converted in chunks of at most 16 (`LEXER_STUDIO_CHUNK_PAGES`). Each
  chunk has a guard: 30 s per page, at least 180 s (`LEXER_STUDIO_GUARD_S_PER_PAGE`,
  `LEXER_STUDIO_GUARD_MIN_S`). A chunk that runs past it is stopped, and its unfinished pages are
  converted again in halves, down to single pages. So a slow host costs time, not pages: only a
  page that can't finish on its own fails, with `timeout`. This is separate from the lease.
- **The job's cap spans attempts.** `LEXER_STUDIO_MAX_TIMEOUT_S` (4 h) caps a whole job and only
  stops a runaway. It is set when processing first starts and persisted on the job, so an
  attempt that re-claims a crashed job only gets what is left. Time spent waiting in the queue
  does not count.
- **Devices.** At startup the worker logs the device each model stage actually
  uses, for example `layout: mps, table_structure: cpu` on Apple silicon with
  `LEXER_STUDIO_DEVICE=auto`. Each job's stats record the same under `devices`. Set
  `LEXER_STUDIO_DEVICE=cpu` to measure CPU-only performance.
- **Where each parse ran.** When a result is published, the worker logs it, for example
  `job job_… succeeded: 245 pages, 27.8 s, GPU (NVIDIA A10)`, or `CPU (no GPU in time)` when
  the GPU parse service couldn't take it, or `copied from pr_…` for an identical file. It is
  for operators: the studio doesn't show it.
- **Results.** Each attempt writes under
  `documents/{doc}/parses/{job}/attempt-{n}/`. A result is published only by
  the attempt that still owns the job.
- **Identical files.** A document's first parse copies, instead of parsing, a published
  result of a file with the same SHA256 in the same organization: one that succeeded on
  every page and was made by the current parse version (`lexer_studio/parse/version.py`). The
  converter process copies it under the new attempt's prefix; if the source is deleted
  meanwhile, it parses. The job's stats then hold `reused_from` and no `processing`, so
  copies don't count towards time estimates. A changed parse version (any change in
  `lexer_studio/parse`, the schema, Docling's or RapidOCR's version, the page image scale)
  stops reuse until new results exist. The GPU service reports its own version; a
  service on other code than the worker's makes results that are not reused.
- **One pass with tables.** Every page is read with its table structure; pages whose native
  text is unusable are read again with full-page OCR. Job stats record each chunk
  (`processing.passes`). Until 2026-11-21, documents of 10 pages or more were read text first
  and published a preliminary result; parses no longer do.
- **Using the CPU.** `LEXER_STUDIO_WORKER_THREADS` (default 4; 6 on the VPS) sets the threads each
  model uses, and how many scanned pages are oriented and straightened at a time
  (`LEXER_STUDIO_PREP_THREADS` sets that apart; the GPU service uses all its CPUs).
  `LEXER_STUDIO_TABLE_THREADS` (default 2) sets how many pages get their table structure at
  the same time: TableFormer reads one table at a time and leaves cores idle.
- **Estimated time left.** As each stage starts (preparing, reading, ocr,
  finishing), the converter reports the work left in pages, and the worker stores the stage
  and an estimated finish time (`jobs.stage`, `eta_at`; never past the job's deadline). The
  seconds per page come from the stats of the 50 most recently finished parse jobs, so they
  follow the host the workers run on; defaults apply until there is history
  (`lexer_studio/eta.py`). The API returns them as `stage` and `eta_s`, and Studio shows
  "Reading tables · about 3 min left".
- **Converter process.** The worker claims jobs and keeps the lease; a child process
  (`lexer-studio-converter`) holds the models and does the conversion, writing every artifact.
  When a job is canceled (its document is being deleted), the worker kills that process and
  records that it stopped, then starts a new one (about 10 s to load the models). If the
  worker dies, the converter notices within a second and exits.
- **Parsing on a GPU.** With `LEXER_STUDIO_PARSE_SERVICE` set to the parse service's Modal app
  (`backend/lexer_studio/gpu/parse_app.py`; the worker needs `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`), the
  converter process sends each document there first, whatever its size, and writes what comes
  back under the attempt, so publishing, leases and deletion work as before.
  - The document goes up in an ephemeral Modal Volume and the result comes back in it; both
    are deleted when the call ends. The call itself carries ids and numbers only, because Modal
    keeps a call's inputs and outputs for days. Progress (the time left) comes through an
    ephemeral Queue.
  - A large document's chunks are shared with up to three more containers while they are free
    (`lexer_studio/parse/fanout.py`). Its PDF and their results go through the same Volume and
    Queue, so they are deleted with them. Nothing changes on the worker's side.
  - When the service can't take a document — no GPU within `LEXER_STUDIO_REMOTE_WAIT_S` (600 s),
    a failed call, a crash in the parser — the converter parses it on this host in the same
    attempt. A document the parser rejects (encrypted, too many pages) fails as it would here.
  - A canceled job's converter is stopped as before; stopping it cancels the call and deletes
    the Volume. If it is killed outright, Modal deletes the Volume once its heartbeat stops.
  - The job's stats record the path (`parse_service.path`: `service` or `here`, with the
    reason), the GPU it got (an A10, or an L40S when no A10 is free), the wait for it, start-up
    (`restored` when the container came from a memory snapshot; its restore counts as wait),
    transfer and parsing seconds, and the devices each model ran on.
- **Stopping.** SIGTERM or SIGINT finishes the current job, then exits. A job can take
  up to the 3600 s cap, so give the supervisor a long stop timeout. Otherwise a forced
  kill just means the job is re-claimed after its lease.

## The janitor (deletion cleanup)

`lexer-studio janitor` runs deletions through their stages and revisits the ones waiting for backup
retention. Run one per deployment, next to the workers. It only removes files and rows; it loads
no models.

- **Declare backup retention.** Set `LEXER_STUDIO_BACKUP_RETENTION` to `none`, or to the number of days
  backups keep data. Left at `unknown`, deletions stop at `awaiting_retention` and are never
  reported complete. This dev machine has no backups and runs the janitor with
  `LEXER_STUDIO_BACKUP_RETENTION=none`.
- **Checking a deletion.** Studio only confirms and returns to the list. Progress, receipts and
  failures are JSON for operators: `GET /v1/deletions` (activity) and `GET /v1/deletions/{id}`
  (one receipt), with an API key of that org. To retry a `failed` cleanup, repeat
  `DELETE /v1/documents/{id}`.

  ```bash
  curl -s -H "Authorization: Bearer $LEXER_STUDIO_API_KEY" http://127.0.0.1:8000/v1/deletions
  ```
- **Writer locks.** `LEXER_STUDIO_WRITER_LOCKS` (default `writer-locks/`): each converter process holds
  a lock on its own file there while it may write. A free lock proves a killed worker's converter
  gone, which the janitor needs before it purges when it cannot check the process by pid (another
  container). Give the workers and the janitor the same directory, on local disk (on a network
  filesystem a lock is a lease, which proves nothing). Not backed up or restored. Without it, a
  deletion whose worker was killed mid-parse waits at `stopping_writers` for good.
- **Ledger.** `LEXER_STUDIO_DELETION_LEDGER` (default `ledger/deletions.jsonl`) is an append-only list
  of accepted deletions (ids and times only). Keep it out of the database and storage backups and
  back it up on its own. Restoring an older ledger would forget deletions.
- **Restore procedure.**
  1. Restore Postgres and storage.
  2. Put back the *current* ledger.
  3. Run `lexer-studio apply-deletion-ledger` before starting the API.

  The API, worker and janitor also apply the ledger at startup, so a restored document is never
  served.
- **Logs.** Lexer Studio's own log lines carry ids only; exceptions are logged by type, never by
  message. Keep worker, janitor and API logs on a finite retention (journald
  `MaxRetentionSec=14d`, or logrotate) in case a dependency logs more.

## Keeping it running without an interactive session

A worker started from a terminal or a Claude Code session stops with that session.
Any job it was running is re-claimed later, but nothing parses in the meantime. Run
the worker under a supervisor instead.

### Production (Linux VPS): systemd

`/etc/systemd/system/lexer-studio-worker.service`:

```ini
[Unit]
Description=Lexer Studio parse worker
After=network-online.target postgresql.service

[Service]
User=lexer-studio
WorkingDirectory=/opt/lexer-studio/backend
EnvironmentFile=/etc/lexer-studio/worker.env
ExecStart=/usr/local/bin/uv run --frozen lexer-studio worker
Restart=always
RestartSec=5
KillSignal=SIGTERM
TimeoutStopSec=3700

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now lexer-studio-worker
```

```bash
journalctl -u lexer-studio-worker -f
```

The janitor gets the same unit with `ExecStart=… lexer-studio janitor` (and
`Environment=LEXER_STUDIO_BACKUP_RETENTION=<days>`).

To run more workers, use a template unit (`lexer-studio-worker@.service`, then
`systemctl enable --now lexer-studio-worker@{1..2}`). Each worker holds its own copy of
the models in memory.

With Docker Compose, use `restart: unless-stopped` and `stop_grace_period: 1h` on the
worker service.

### Local development (macOS): launchd

`~/Library/LaunchAgents/com.lexer_studio.worker.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.lexer_studio.worker</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/daotronggiabao/.local/bin/uv</string>
    <string>run</string><string>--directory</string>
    <string>/Users/daotronggiabao/docintel/backend</string>
    <string>lexer-studio</string><string>worker</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict><key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin</string></dict>
  <key>KeepAlive</key><true/>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>/Users/daotronggiabao/docintel/storage/worker.log</string>
  <key>StandardErrorPath</key><string>/Users/daotronggiabao/docintel/storage/worker.log</string>
</dict>
</plist>
```

`PATH` must include `tesseract` (`/opt/homebrew/bin` here), because the worker runs it as a
subprocess. Then:

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.lexer_studio.worker.plist
```

To stop it, use `launchctl bootout gui/$(id -u)/com.lexer_studio.worker`. For a quick
session instead, run `uv run lexer-studio worker` in `tmux` or `screen`.

The dev Postgres (`scripts/dev_db.sh`) must be running first.

Status: the launchd and systemd files above have not been tested yet.
