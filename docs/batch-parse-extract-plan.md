# Batch Parse and Extract implementation plan

Make multi-file input a shared Studio capability. The first release adds it to **Create process → Parse** and **Create process → Extract**. Users configure the process once, submit multiple files and get one result per file. Each process runs a first-in, first-out queue with one active document at a time. For Extract, the current document finishes both Parse and Extract before the next document starts. An Extract batch of 20 invoices produces 20 records with separate source evidence and available confidence scores. A schema with arrays can include line items once the deployed extractor supports them.

## How each process handles multiple files

| Process | Input and output |
| --- | --- |
| Parse | Several files share parse settings. Each file produces its own layout, text and tables. |
| Extract | Several files share one JSON Schema and optional instructions. Each file produces its own structured record with source evidence and available confidence. |
| Index (future) | Several documents become the sources of one searchable collection. Each document retains its own embeddings and citations. Search and Ask can use the selected sources together. |

Reuse the source picker, per-file progress and retry controls in Index when that workflow lands. Index will need its own source selection, index readiness and collection-scoped Ask behaviour. The Parse and Extract implementation reuses the existing document workers. The one-document limit applies to each batch process.

## Studio workflow

1. **Add files.** Accept multi-select and drag-and-drop. Give each row a stable client ID. Show per-file progress and validation errors, with controls to retry or remove a failed upload. Stage the files through successive single-file uploads.
2. **Configure once.** Use the existing parsing options and the Extract template picker or schema editor. Batch Parse and Extract leave automatic RAG indexing disabled. Validate the shared extraction schema and instructions before starting. Enable Start after every retained file uploads successfully.
3. **Start processing.** Save the process and navigate to its URL. Show queued files in submission order, the active file and its stage, and a summary such as **16 complete · 1 extracting · 2 queued · 1 failed**. Make each result available when its document finishes.
4. **Review and export.** Open a file beside its result and source highlights. Download a batch JSON file in submission order. Retry an individual failure from the stage that failed. A retry joins the back of the document queue.

## Implementation sequence

### 1. Persist the process and its document queue

Keep per-job metadata limited to `job_id`. The batch scheduler stores its queue in two internal PostgreSQL tables using the repository's schema setup and migration conventions. Studio reads batch progress through the process endpoint.

| Record | Data |
| --- | --- |
| `processes` | ID, organisation, kind, immutable configuration snapshot, organisation-scoped submission key and fingerprint, active item ID, creation time. |
| `process_items` | ID, process ID, original input position, current queue position, document ID, dispatch state and nullable Parse and Extract job IDs. |

Use the job IDs to read status, stage and errors from `jobs` and find the corresponding rows in `parse_results` and `extractions`. Pin the selected parse result on the existing extraction record. Keep prior attempts in the existing job and extraction histories.

Stage each file through the existing upload endpoint with `?parse=false` and retrieval disabled. Add optional upload idempotency keyed by organisation and the stable client ID so a lost upload response can recover the staged document. Retain the existing type and size validation.

Add `POST /v1/processes` with the kind, ordered document IDs and shared configuration. Validate the submission before enqueueing work. Lock the staged documents in a consistent order, verify ownership and availability, and write the process and its queued items in one transaction. Enqueue the first item's parse job and mark it active in that transaction. A repeat with the same `Idempotency-Key` and inputs returns the original process. Reusing the key with different inputs returns a conflict.

For Extract, run the existing schema compiler once for the batch request and store the validated schema, hash and instructions. Factor shared job-creation logic out of the current endpoint transaction boundaries so both the single-file and batch APIs can use it.

### 2. Dispatch one document at a time

Use the existing job queue to run the active document's current stage. Waiting items live in `process_items` until their turn. The dispatcher locks the process row, checks the active job's committed outcome and updates the active item and job IDs in the same transaction that enqueues the next stage or document. This makes advancing safe if multiple workers check the same process. Run a background reconciliation pass after worker restarts and periodically so progress can resume from persisted state if a worker exits between job completion and dispatch.

| Stage or outcome | Behaviour |
| --- | --- |
| Parse process | A published final parse result completes the document, including when the job reuses an existing result. |
| Extract process | After Parse publishes a usable final result, enqueue Extract for the same document and pin that exact parse result. Keep the document active until Extract finishes. A parse failure skips Extract. |
| Final outcome | On success, a final partial result or a terminal failure, save the outcome and advance to the next queued document. Show partial results with their warnings. For an unavailable source, record that state and reconcile the active job before advancing. |
| Automatic retry | Keep the current document active during backoff, model readiness waits and lease recovery. |
| User-requested retry | Append the failed document to the queue with a new queue position. A parse retry repeats Parse and then Extract if required. An extraction retry reuses the pinned parse result and saved schema. Preserve the original input position for display and export. |

Use the existing worker leases, attempt fencing and model-server readiness checks. Reconcile a lost parse worker with the existing writer-stop checks before releasing the active document. Scope each job and result to its document and organisation. Require the expected failed attempt ID for Retry and lock the process and item before requeueing so repeated requests return the same retry.

### 3. Surface progress, results and export

- Add `GET /v1/processes/{id}` with the saved settings, status counts and paginated item summaries. Read queue state from the process and items. Use the active job to show the current stage. Poll while work remains and resume from the process ID after a refresh.
- Add `POST /v1/processes/{id}/items/{item_id}/retry` and `GET /v1/processes/{id}/export`. Export ordered items with document ID, status, result or error. Stream the existing per-file payloads to keep memory bounded.
- Update [ProcessView](https://github.com/benniedtg/docintel/blob/3b7879053abf3025fd197b9bcfaa8745ee888877/web/components/ProcessView.tsx) for multiple files. Build the Extract batch form on the standalone Extract workspace in `m3-studio-ui`. That workspace needs to be integrated before implementing the Studio portion.
- Reuse existing result viewers and open immutable parse or extraction IDs so citations resolve to the source version used by the batch.
- Apply existing organisation and document-lifecycle checks to process detail, retry and export. Integrate with document deletion so an unavailable item retains its place in the batch while its filename and result are removed from later responses.

## Acceptance checks

| Scenario | Expected result |
| --- | --- |
| Submit 20 invoices with one schema | Twenty independent records appear in input order with source evidence. An array-enabled schema includes the invoice's line items in each record. |
| Submit a long file followed by a short file | The short file stays queued until the long file reaches a terminal outcome. Each result appears as soon as its document finishes. Refreshing resumes the same process view. |
| Run an Extract process with multiple workers | While file A is parsing, extracting or waiting for an automatic retry, file B stays queued. Two dispatcher checks produce only one next job. |
| Stop a worker between finish and dispatch | Reconciliation resumes from the saved outcome and dispatches exactly one next stage or document. |
| Reject an invalid upload | The affected row explains the error. The user can retry it or remove it and submit the other files. |
| Fail a parse and an extraction | Each terminal failure advances the queue and shows the failed stage. A manual retry returns to the end of the queue and runs from the failed stage. |
| Repeat Start or Retry after a lost response | The original process or retry is returned without duplicate jobs. |
| Reparse or delete a source | A reparse leaves the batch's result version pinned. A deleted source is unavailable in the view and subsequent exports. |
| Access a batch from a different organisation | Detail, retry and export give the project's standard not-found response. |
| Inspect per-job metadata in a batch | The metadata contains only `job_id`. The process endpoint supplies the batch order and progress. |
| Run the existing single-file flows | Existing API and Studio behaviour pass their regression checks. |

Use existing PDF and image fixtures for backend coverage. Exercise competing dispatchers, ordering across Parse and Extract workers, worker restarts and mixed success and failure in integration tests. Verify drag-and-drop, refresh, source highlighting, retry and JSON export in Studio.
