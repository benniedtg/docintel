# Batch Parse and Extract implementation plan

Make multi-file input a shared Studio capability. The first release adds it to **Create process → Parse** and **Create process → Extract**. Users configure the batch once and get one result per file. An Extract batch of 20 invoices produces 20 records with separate source evidence and available confidence scores. A schema with arrays can include line items once the deployed extractor supports them.

## How each process handles multiple files

| Process | Input and output |
| --- | --- |
| Parse | Several files share parse settings. Each file produces its own layout, text and tables. |
| Extract | Several files share one JSON Schema and optional instructions. Each file produces its own structured record with source evidence and available confidence. |
| Index (future) | Several documents become the sources of one searchable collection. Each document retains its own embeddings and citations. Search and Ask can use the selected sources together. |

Reuse the source picker, per-file progress and retry controls in Index when that workflow lands. Index will need its own source selection, index readiness and collection-scoped Ask behaviour. The Parse and Extract implementation can ship using the existing document workers.

## Studio workflow

1. **Add files.** Accept multi-select and drag-and-drop. Give each row a stable client ID. Show per-file progress and validation errors, with controls to retry or remove a failed upload. Upload with bounded concurrency.
2. **Configure once.** Use the existing Parse settings and the Extract template picker or schema editor. Validate the shared extraction schema and instructions before starting. Enable Start after every retained file uploads successfully.
3. **Start processing.** Save the process and navigate to its URL. Show the status of each file and a summary such as **18 complete · 1 processing · 1 failed**. Make each result available when its document finishes.
4. **Review and export.** Open a file beside its result and source highlights. Download a batch JSON file in submission order. Retry an individual failure from the stage that failed.

## Implementation sequence

### 1. Persist the batch and submit its jobs

Add PostgreSQL records using the repository's schema setup and migration conventions.

| Record | Data |
| --- | --- |
| `processes` | ID, organisation, kind, immutable configuration snapshot, organisation-scoped submission key and fingerprint, creation time. |
| `process_items` | ID, process ID, input position, document ID, current parse job ID and optional extraction job and result IDs. Keep prior attempts in the existing job and extraction histories. |

Stage each file through the existing upload endpoint with `?parse=false`. Add optional upload idempotency keyed by organisation and the stable client ID so a lost upload response can recover the staged document. Retain the existing type and size validation.

Add `POST /v1/processes` with the kind, ordered document IDs and shared configuration. Validate the submission before enqueueing work. Lock the staged documents in a consistent order, verify ownership and availability, and write the batch, memberships and jobs in one transaction. A repeat with the same `Idempotency-Key` and inputs returns the original process. Reusing the key with different inputs returns a conflict.

For Extract, run the existing schema compiler once for the batch request and store the validated schema, hash and instructions. Factor shared job-creation logic out of the current endpoint transaction boundaries so both the single-file and batch APIs can use it.

### 2. Run one independent pipeline per file

| Stage or outcome | Behaviour |
| --- | --- |
| Parse | Enqueue one parse per file. Record the final result for that job, including a result produced through existing parse reuse. |
| Extract | Enqueue one dependent extraction per item. Reuse the queue's prerequisite handling and wait for the exact parse job's final result. Pin that result before extraction. |
| Parse failure | Surface the failed prerequisite. Retry with a new parse job and, for an Extract batch, a new dependent extraction. |
| Extraction failure | Retry extraction with the completed parse result and saved schema. |
| Partial result | Make the available result viewable with its warnings and count it as partial. |

Use the existing worker leases and model-server readiness checks. Scope each dependency to its document and organisation. A batch extraction only accepts the result of its linked parse job. Require the expected failed attempt ID for Retry and lock the item before scheduling so a repeated request returns the existing retry.

### 3. Surface progress, results and export

- Add `GET /v1/processes/{id}` with the saved settings, status counts and paginated item summaries. Derive state from each item's referenced jobs. Poll while work remains and resume from the process ID after a refresh.
- Add `POST /v1/processes/{id}/items/{item_id}/retry` and `GET /v1/processes/{id}/export`. Export ordered items with document ID, status, result or error. Stream the existing per-file payloads to keep memory bounded.
- Update [ProcessView](https://github.com/benniedtg/docintel/blob/3b7879053abf3025fd197b9bcfaa8745ee888877/web/components/ProcessView.tsx) for multiple files. Build the Extract batch form on the standalone Extract workspace in `m3-studio-ui`. That workspace needs to be integrated before implementing the Studio portion.
- Reuse existing result viewers and open immutable parse or extraction IDs so citations resolve to the source version used by the batch.
- Apply existing organisation and document-lifecycle checks to process detail, retry and export. Integrate with document deletion so an unavailable item retains its place in the batch while its filename and result are removed from later responses.

## Acceptance checks

| Scenario | Expected result |
| --- | --- |
| Submit 20 invoices with one schema | Twenty independent records appear in input order with source evidence. An array-enabled schema includes the invoice's line items in each record. |
| Process a short file and a long file | The short file's result is available when its stages finish. Refreshing resumes the same process view. |
| Reject an invalid upload | The affected row explains the error. The user can retry it or remove it and submit the other files. |
| Fail a parse and an extraction | Each item identifies its failed stage. Retrying targets that stage and preserves successful siblings. |
| Repeat Start or Retry after a lost response | The original process or retry is returned without duplicate jobs. |
| Reparse or delete a source | A reparse leaves the batch's result version pinned. A deleted source is unavailable in the view and subsequent exports. |
| Access a batch from a different organisation | Detail, retry and export give the project's standard not-found response. |
| Run the existing single-file flows | Existing API and Studio behaviour pass their regression checks. |

Use existing PDF and image fixtures for backend coverage. Exercise concurrent submissions, worker restarts and mixed success and failure in integration tests. Verify drag-and-drop, refresh, source highlighting, retry and JSON export in Studio.
