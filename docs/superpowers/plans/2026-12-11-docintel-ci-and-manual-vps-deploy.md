# DocIntel PR checks and manual VPS deployment

**Goal** — See frontend and backend check results on a pull request. Use **Actions → Deploy DocIntel → Run workflow** to ship a tested commit to the existing VPS and know how to restore the prior release.

**Approach** — GitHub-hosted runners run the checks. The manual deployment runs those same checks against the selected release-branch commit, then builds and publishes the two existing Docker images to GitHub Container Registry (GHCR). The VPS pulls the images by digest, which identifies the exact image contents, and applies the Compose file from that commit.

**Assumptions** — `main` is the release branch. The VPS runs m4 `ffb3540` (multi-file batches), which `main` does not contain yet, so the first deploy from the button waits until M4 merges into `main`; the downgrade guard in §3 enforces this. The PR checks (§1) land on `main` first, so the M4 PR reports them. The VPS is a Contabo AMD EPYC host (`linux/amd64`). The repository is public, so branch rulesets, branch-restricted environments and GitHub-hosted runner minutes need no paid plan. Start with one VPS and one manual deploy workflow. Every release starts the new code against the live database (`init_db()` runs at startup and only adds), and the parse service on Modal must run the same parse version as the worker.

## Files to change

| File | Responsibility |
| --- | --- |
| `.github/workflows/ci.yml` | Run the Studio and backend checks on pull requests and expose those jobs through `workflow_call`. |
| `.github/workflows/deploy.yml` | Expose the manual button, run CI, publish both images, check the release against the live one, and apply it over SSH. |
| `compose.yaml` | Accept `DOCINTEL_BACKEND_IMAGE` and `DOCINTEL_WEB_IMAGE` with the current local image names as defaults. |
| `scripts/deploy_vps.sh` | On the VPS: report the live release (`status`), back up the database, apply the schema and a release (`apply`), verify and record it, and restore the previous release (`rollback`). |
| `docs/deploy.md` | Record the one-time setup, button instructions, and rollback procedure. Replace the `push_host.sh` + `docker compose build` update path. |

## 1. Add pull request checks

- [ ] Create `ci.yml` with `pull_request` and `workflow_call` triggers and read-only repository permissions. Name the checks **Studio** and **Backend** so they can be selected in branch protection.
- [ ] **Studio** uses Node 22 and the pnpm version in `web/package.json`. From `web/`, run `pnpm install --frozen-lockfile`, `pnpm lint`, and `pnpm build`.
- [ ] **Backend** uses Python 3.12, uv, and Tesseract. Start a healthy `pgvector/pgvector:pg18` service with a disposable `docintel_test` database. Set `DOCINTEL_DATABASE_URL` explicitly to that service and run `uv sync --locked` and `uv run --locked pytest` from `backend/`. The test fixtures drop and recreate tables, so the job must use its own database. The existing fake model server covers indexing and search without production GPU credentials.
- [ ] Cache `HF_HOME` and the uv cache keyed on `backend/uv.lock`, and run `uv run python -m docintel.parse.figure_classifier` before pytest, otherwise `test_figure_classifier.py` skips without failing. Set a job `timeout-minutes`.
- [ ] This is the suite's first run on Linux x86 CPU; local runs use macOS with MPS (`device: auto`). Expect some parse-output assertions to differ (borderline tables have flipped between machines before). Fix each one on its cause, not by loosening the assertion.
- [ ] **Verify** by landing `ci.yml` in a small PR to `main`, ahead of the M4 PR. Make a temporary lint or test failure in that PR and confirm GitHub reports a failed check. After both jobs pass, require **Studio** and **Backend** on `main` with a branch ruleset.

[DocIntel test setup](../../../README.md#6-tests-and-tools) · [Test database fixture](../../../backend/tests/conftest.py#L8) · [GitHub PostgreSQL services](https://docs.github.com/en/actions/tutorials/use-containerized-services/create-postgresql-service-containers)

## 2. Build tested images from the manual button

- [ ] Create `deploy.yml` with `workflow_dispatch` and one boolean input, `modal_deployed` (default false). Gate the job chain on `refs/heads/main` and run the reusable CI workflow against the exact commit associated with the dispatch. Publish only after both checks pass.
- [ ] Build `backend/Dockerfile` and `web/Dockerfile` for `linux/amd64` with buildx and a layer cache (`type=gha` or a registry cache), since the backend build fetches torch, Docling and the models and runs sample parses (10–15 min cold). Check the backend build fits the runner's free disk. Publish both to GHCR under the commit SHA using `GITHUB_TOKEN` with `packages: write` only in the publish job. From the built backend image, print `parse_version()` as a job output. Pass the commit SHA, the parse version and both registry image references by digest to the deploy job.
- [ ] Land the workflow file on GitHub’s default branch so the button appears. The UI branch selector must point to `main`.
- [ ] **Verify** a manual run for a trusted commit produces two digest references and a parse version. A failed CI job prevents image publishing and deployment. Confirm that an attempted dispatch from a non-release ref reaches neither job.

[Manual workflow runs](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow) · [Reusable workflows](https://docs.github.com/en/actions/how-tos/reuse-automations/reuse-workflows) · [Publishing Docker images](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images)

## 3. Connect the existing VPS and apply releases

- [ ] Before enabling the SSH job, confirm the live Compose project name and install directory, loopback ports, and current service health. Write a baseline release record for the live release: m4 `ffb3540`, the parse version the running worker reports, the live Compose file, and the running app images tagged locally (for example `docintel-backend:ffb3540`, `docintel-web:ffb3540`). Record the database container and existing named volumes so the first rollout can verify persistence.
- [ ] Configure a dedicated SSH deploy key, restricted in `authorized_keys` with `restrict,command="<install dir>/scripts/deploy_vps.sh"`, so it can only run the script; the script takes `status`, `apply` or `rollback` from `SSH_ORIGINAL_COMMAND`. Pin the VPS host key. Put the private key and the pinned host key in a `production` environment limited to `main`. Keep the app's `.env` on the VPS.
- [ ] Choose GHCR visibility. Public packages need no credential on the VPS; first check the licences of the model weights the backend image bundles allow redistribution. Private packages: the deploy job sends its own `GITHUB_TOKEN` (`packages: read`) on stdin to `apply`, which logs in for the pull and logs out after. No long-lived token stays on the VPS.
- [ ] Release guard, in the deploy job before any VPS change: run `status` to read the live SHA and parse version. Fail unless the live SHA is an ancestor of the new SHA (`git merge-base --is-ancestor`, checkout with `fetch-depth: 0`); going back is `rollback`'s job. If the parse version differs from the live one, or `backend/docintel/gpu/` changed between the two commits, fail with the instruction to deploy the Modal apps from the new SHA (`modal deploy -m docintel.gpu.parse_app`, plus `models_app` or `vlmparse_app` when changed) and rerun with `modal_deployed` set.
- [ ] Set the two image variables in Compose with their existing defaults. The deploy job transfers the tested commit’s Compose file and a release manifest containing its SHA, parse version and image digests. `apply` runs in this order, under `flock`, with the confirmed Compose project name and existing `.env`:
  1. Validate with `docker compose config --quiet`.
  2. Pull both images; exit before touching anything if a pull fails.
  3. Back up the database (`pg_dump | gzip` to `~/backups/pre-<sha>.sql.gz`) and check the file is not empty.
  4. Apply the schema with the new image: `docker compose run --rm -T api docintel init-db`.
  5. Write both digest references into the VPS `.env` (`DOCINTEL_BACKEND_IMAGE`, `DOCINTEL_WEB_IMAGE`), so every later manual `docker compose` command uses the live release and never falls back to the old local `docintel-backend` build.
  6. `docker compose up -d --no-build --no-deps api worker worker-models janitor models web`. All five backend services share the backend image; `db` is never recreated.
- [ ] Worker grace: `up` can wait up to 1 h for the worker to finish its current job (`stop_grace_period: 1h`). Meanwhile the new API runs beside the old worker and the parse queue waits. Set the deploy job's `timeout-minutes: 90` and SSH `ServerAliveInterval=30`.
- [ ] Serialize deploys with a GitHub `concurrency` group (`cancel-in-progress: false`) as well as the script's `flock`. After Compose finishes, use bounded retries against:
  - Studio on loopback;
  - an authenticated `GET /v1/documents?limit=1` on the API;
  - `/api/v1/me` through Studio, which proves Studio's API key;
  - all six app services running with no restarts;
  - the worker reporting the manifest's parse version.

  Record the release as current only after those checks succeed. If they fail, leave the release running and unrecorded, and fail the job, printing the rollback command.
- [ ] Rollback reapplies the previous Compose file and image references: it rewrites the two `.env` lines, then runs the same `up`. It restores code only. Schema changes stay, which the previous code tolerates because `init_db()` only adds. Restoring the database from the backup is a separate decision that loses everything written since. Keep the current and previous images, and prune older ones.
- [ ] **Verify** the merged Compose file resolves both image references with the existing project and volumes, and that a plain `docker compose config` on the VPS shows the live digests. Run a pull-failure exercise in a disposable stack and confirm it exits before replacing any container. Confirm the smoke checks fail when the test stack is unavailable. Confirm that dispatching a commit older than the live one fails the downgrade guard, and a commit with a new parse version fails without `modal_deployed`.

[Current deployment runbook](../../deploy.md#updating) · [Compose services and volumes](../../../compose.yaml) · [GitHub deployment environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) · [GHCR pull access](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)

## 4. Practice a release and rollback

- [ ] After M4 merges into `main`, ship it from the button as the first CI release. M4 changes `parse/version.py` and adds `gpu/vlmparse_app.py`, so expect the Modal gate to stop the run: deploy the Modal apps from that SHA, then rerun with `modal_deployed`.
- [ ] Open a PR with a small, visible Studio change. After the checks pass and it is merged to `main`, open **Actions → Deploy DocIntel → Run workflow**. Watch the checks, builds, and VPS rollout in the run log.
- [ ] **Verify the release** through the existing SSH tunnel. Confirm Studio shows the change, an existing document is still available, the VPS is running the recorded image digests, and `~/backups/pre-<sha>.sql.gz` exists. Confirm Postgres kept the same container and named volumes.
- [ ] **Verify rollback** by restoring the M4 release during the practice window; only the Studio change lies between the two, so no schema or parse version is crossed. Confirm the Studio change disappears, the API still serves documents, and the prior image references are active in `.env` and in `docker compose ps`. Document the exact release and rollback steps in `docs/deploy.md`.

The initial setup is complete when both PR checks report results, the manual button deploys a tested release, and the rollback drill passes.
