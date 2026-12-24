"""The GPU parse service on Modal (docs/parse-plan.md): one GPU per container (an A10, or an L40S when no A10 is
free), four converter processes sharing each document's chunks, OCR on the GPU too (lexer_studio/parse/ocr_gpu.py).
A container starts when a document comes, stays up an idle minute after its last one, then stops; at most four run
at once. A large document's chunks are shared with up to three more containers while they are free (helpers, Phase 4;
lexer_studio/parse/fanout.py deals them); a container started to help stops once the document is done. The worker calls it through remote.py. A container's first start, per GPU type and deploy,
saves a memory snapshot with the models on the GPU (Modal's GPU snapshots, in alpha); later starts restore it, about
20 s sooner (docs/parse-plan.md). From backend/:

    .venv/bin/modal deploy -m lexer_studio.gpu.parse_app

The image is built from this backend's lockfile with PyTorch's CUDA build in place of the CPU one, and the layout,
table, OCR, orientation and formula models baked in: nothing is downloaded at run time. The parser runs in that environment, as its own server
process (parse_service.py); this module only starts it and passes requests on, so it never imports the
parser into Modal's own Python.
"""

import time

BOOT = time.time()  # when this container's process started

import io  # noqa: E402
import os  # noqa: E402
import queue as queues  # noqa: E402
import secrets  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
from multiprocessing.connection import Client  # noqa: E402
from pathlib import Path  # noqa: E402

import modal  # noqa: E402
import modal.experimental  # noqa: E402

from lexer_studio.gpu.contract import ORIGINAL, PARSE_APP, RESULT  # noqa: E402

BACKEND = Path(__file__).resolve().parents[2]
PY = "/app/.venv/bin/python"
PROCESSES = 4  # per L4: the 10-K in 23 s, against 59 s in one process (docs/research-parse-speed.md, 5.3)
CPUS = 8
CONTAINERS = 4  # at most, at once
HELPERS = CONTAINERS - 1  # for one document's chunks, while free
HELPER_WAIT_S = 900  # a helper waits this long for the document's PDF (preparing a large scan takes minutes)
HELPER_IDLE_S = 120  # then stops after this long with no word from the document's container
# GPU types in order of preference: Modal tries the first, then falls back. A10 by default; an L40S parses about 30%
# faster for about 1.5x the container's price per hour (docs/parse-plan.md). No L4: often none came for 10 minutes or
# more. Each needs 24 GB or more for four processes on page images (about 15 GB), so not a T4.
GPUS = ["A10", "L40S"]
WARM_UP = "/app/warm_up.pdf"
SOCKET = "/tmp/lexer-studio-parse.sock"
SHARED = "fanout/document.pdf"  # a shared document's PDF, then each chunk's result (fanout/<k>), in the same volume
COORDINATOR = "coordinator"  # the queue partition helpers write to; each reads its own, h<n>
# Bakes in the models engine.converter loads from the Hub (layout, table structure; OCR's ship in its wheel) with
# Docling alone, so the step does not depend on this code. If the engine's models change and this does not, the
# containers fail at start: the Hub is off at run time.
BAKE = (
    "from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions; "
    "from docling.datamodel.base_models import InputFormat; "
    "from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode, TableStructureOptions; "
    "from docling.document_converter import DocumentConverter, PdfFormatOption; "
    "o = PdfPipelineOptions(do_ocr=False, table_structure_options=TableStructureOptions(mode=TableFormerMode.ACCURATE),"
    " accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU)); "
    "DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=o)})"
    ".initialize_pipeline(InputFormat.PDF)"
)
# OCR's PyTorch weights (lexer_studio/parse/ocr_gpu.py, which names the same files), checked against RapidOCR's SHA256
# list as they download, and the recognizer's characters written from the ONNX model the CPU path reads with.
BAKE_OCR = (
    "from pathlib import Path; import onnxruntime, rapidocr; from omegaconf import OmegaConf; "
    "from rapidocr.utils.download_file import DownloadFile, DownloadFileInput; from rapidocr.utils.log import logger; "
    "m = Path(rapidocr.__file__).parent / 'models'; "
    "v6 = OmegaConf.load(m.parent / 'default_models.yaml').torch['PP-OCRv6']; "
    "[DownloadFile.run(DownloadFileInput(file_url=e.model_dir, sha256=e.SHA256, save_path=m / Path(e.model_dir).name,"
    " logger=logger)) for e in (v6.det['multi_PP-OCRv6_det_small'], v6.rec['multi_PP-OCRv6_rec_small'])]; "
    "keys = onnxruntime.InferenceSession(str(m / 'PP-OCRv6_rec_small.onnx')).get_modelmeta()"
    ".custom_metadata_map['character'].splitlines(); "
    "(m / 'PP-OCRv6_rec_small.keys.txt').write_text(''.join(k + chr(10) for k in keys), encoding='utf-8')"
)
# The page orientation model, at the file and commit lexer_studio/parse/orientation.py names (it checks the SHA256).
BAKE_ORIENTATION = (
    "from huggingface_hub import hf_hub_download; "
    "hf_hub_download('PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx', 'inference.onnx',"
    " revision='7330ab7039123e46af2dc03154b9969aa412c61d')"
)

# The formula model, at the commit lexer_studio/parse/engine.py names (it checks the SHA256 when it loads it).
BAKE_FORMULA = (
    "from huggingface_hub import snapshot_download; "
    "snapshot_download('docling-project/CodeFormulaV2', revision='ecedbe111d15c2dc60bfd4a823cbe80127b58af4')"
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("tesseract-ocr", "procps")  # Tesseract only checks pages the orientation model sees turned
    .pip_install("uv==0.13.5")
    .env({"UV_COMPILE_BYTECODE": "1", "UV_LINK_MODE": "copy", "UV_PYTHON_DOWNLOADS": "never", "HF_HOME": "/opt/hf"})
    .add_local_file(BACKEND / "pyproject.toml", "/app/pyproject.toml", copy=True)
    .add_local_file(BACKEND / "uv.lock", "/app/uv.lock", copy=True)
    .run_commands("cd /app && uv sync --frozen --no-dev --no-install-project"
                  " --no-install-package torch --no-install-package torchvision")
    .run_commands(f"uv pip install --python {PY} --index-url https://pypi.org/simple"
                  " torch==2.14.1 'torchvision>=0.29,<0.30'")
    .run_commands(f"{PY} -c {shlex.quote(BAKE)}")
    .run_commands(f"{PY} -c {shlex.quote(BAKE_OCR)}")
    .run_commands(f"{PY} -c {shlex.quote(BAKE_ORIENTATION)}")
    .run_commands(f"{PY} -c {shlex.quote(BAKE_FORMULA)}")
    .add_local_file(BACKEND / "lexer_studio/parse/figure_classifier.py", "/tmp/install_figure_classifier.py", copy=True)
    .run_commands(f"{PY} /tmp/install_figure_classifier.py && rm /tmp/install_figure_classifier.py")
    # Expandable segments: the converter processes' memory, given back between formula batches, fragments less.
    .env({"HF_HUB_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "PYTHONPATH": "/app", "LEXER_STUDIO_STORAGE_DIR": "/tmp/storage",
          "LEXER_STUDIO_DEVICE": "auto", "LEXER_STUDIO_WORKER_THREADS": str(CPUS // PROCESSES),
          "LEXER_STUDIO_PREP_THREADS": str(CPUS)})
    # Last, and added when a container starts rather than built in: changing the code rebuilds nothing.
    .add_local_file(BACKEND / "tests/fixtures/generated/digital.pdf", WARM_UP)
    .add_local_dir(BACKEND / "lexer_studio", "/app/lexer_studio", ignore=["**/__pycache__", "**/*.pyc"])
)
app = modal.App(PARSE_APP)


# One idle minute: with snapshots, Modal starts up to max_containers on a cold call, not one, and each would wait out
# the whole window (docs/parse-plan.md, Phase 3). A restored start takes 12-17 s.
@app.cls(image=image, gpu=GPUS, cpu=float(CPUS), memory=32768, timeout=1800, scaledown_window=60,
         max_containers=CONTAINERS,
         enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})
class Parser:
    @modal.enter(snap=True)
    def start(self):
        """Start the parse server and wait until its converter processes have their models on the GPU; a container
        whose models are not on the GPU fails here, before it takes a document. Runs before the snapshot, so a
        restored container skips it: its server, processes and models come back as they were."""
        self.entered = time.time()
        self.gpu = subprocess.run(  # which of GPUS this container got
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=False
        ).stdout.strip()
        key = secrets.token_hex(16)
        spawned = time.time()
        self.server = subprocess.Popen([PY, "-m", "lexer_studio.gpu.parse_service", SOCKET, str(PROCESSES), WARM_UP],
                                       cwd="/app", env={**os.environ, "LEXER_STUDIO_SERVICE_KEY": key})
        self.conn = None
        while self.conn is None:
            if self.server.poll() is not None:
                raise RuntimeError(f"parse server exited ({self.server.returncode})")
            try:
                self.conn = Client(SOCKET, family="AF_UNIX", authkey=key.encode())
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.2)
        ready = self.conn.recv()
        if "error" in ready:
            raise RuntimeError(f"parse server failed to start: {ready['error']}")
        self.devices, self.timings = ready["ready"], {"spawned": spawned, **ready["timings"]}
        self.ready = time.time()
        self.inputs = 0  # calls this container has taken (after a restore too: the snapshot holds 0)

    @modal.enter(snap=False)
    def restored(self):
        self.restored_at = time.time()  # after a restore; on a start that saved a snapshot, right after start()

    @modal.method()
    def parse(self, volume: modal.Volume, queue: modal.Queue, content_type: str, document_id: str, job_id: str,
              budget_s: float | None = None, elapsed_s: float = 0.0, chunk_pages: int | None = None,
              helpers: int = HELPERS, recipe: bool = False, classify_figures: bool = False) -> dict:
        """Parse the document the caller put in its ephemeral `volume` (ORIGINAL), and put the archive there
        (RESULT); with recipe, it holds how to make normalized.pdf from the upload instead of it (service.parse).
        The call's arguments and result, which Modal keeps for days, hold ids and numbers only.
        `queue` gets {"started"} when the call reaches this container, then each stage as it starts. A large
        document's chunks are shared with up to `helpers` more containers, through the same volume and queue."""
        received = time.time()
        self.inputs += 1
        sharing = None
        try:
            queue.put({"started": received})
            data = b"".join(volume.read_file(ORIGINAL))
            read = time.time()
            rid = secrets.token_hex(8)
            self.conn.send({"id": rid, "data": data, "content_type": content_type, "document_id": document_id,
                            "job_id": job_id, "budget_s": budget_s, "elapsed_s": elapsed_s,
                            "chunk_pages": chunk_pages, "helpers": helpers, "recipe": recipe,
                            "classify_figures": classify_figures})
            del data
            while True:
                reply = self.conn.recv()
                if reply.get("id") != rid:
                    continue  # a canceled call's
                if "progress" in reply:
                    queue.put({"progress": reply["progress"]})
                elif "helpers" in reply:
                    sharing = _Sharing(self.conn, rid, volume, queue, job_id, reply["helpers"], received)
                elif "share" in reply:
                    sharing.share(reply["share"])
                elif "chunk" in reply:
                    queue.put(reply["chunk"], partition=f"h{reply['to']}")
                elif "done" in reply:
                    sharing.stop()
                else:
                    break
            del reply["id"]
            parsed = time.time()
            archive = reply.pop("archive", None)
            if archive is not None:
                with volume.batch_upload() as batch:
                    batch.put_file(io.BytesIO(archive), RESULT)
        except BaseException:
            # Canceled or failed part way, perhaps mid-message to the parser: its connection can't be trusted, so
            # this container ends here rather than hang the next document. Ids only, as in the parser's logs.
            print(f"parse of job {job_id} interrupted; container exiting", flush=True)
            self.server.kill()
            os._exit(1)
        reply["container"] = {"boot": BOOT, "entered": self.entered, "ready": self.ready, "received": received,
                              "read": read, "parsed": parsed, "replied": time.time(), "devices": self.devices,
                              "restored": self.restored_at, "gpu": self.gpu, "startup": self.timings,
                              "helpers": sharing.report() if sharing else None}
        return reply

    @modal.method()
    def help(self, volume: modal.Volume, queue: modal.Queue, helper: int, job_id: str) -> dict:
        """Convert chunks of a document another container is parsing (lexer_studio/parse/fanout.py): fetch its PDF
        from `volume` once that container shares it, ask for a chunk per free process (partition COORDINATOR),
        convert the ones dealt here (partition h<helper>), and put each result in `volume`, until told to stop. A
        container started for this stops after it."""
        received = time.time()
        self.inputs += 1
        mine, rid, chunks = f"h{helper}", secrets.token_hex(8), 0
        pdf = Path(f"/tmp/shared-{rid}.pdf")
        try:
            queue.put({"started": helper, "at": received, "gpu": self.gpu, "inputs": self.inputs},
                      partition=COORDINATOR)
            if "pdf" in _next(queue, mine, HELPER_WAIT_S):
                pdf.write_bytes(b"".join(volume.read_file(SHARED)))
                for _ in range(PROCESSES):
                    queue.put({"want": helper}, partition=COORDINATOR)
                busy, heard = 0, time.monotonic()
                while True:
                    while self.conn.poll(0):
                        done = self.conn.recv()
                        if done.get("id") != rid:
                            continue  # an earlier call's
                        busy -= 1
                        if "result" in done:
                            with volume.batch_upload() as batch:
                                batch.put_file(io.BytesIO(done["data"]), f"fanout/{done['result']}")
                            queue.put({"result": done["result"], "h": helper}, partition=COORDINATOR)
                            chunks += 1
                        else:
                            queue.put({"failed": done["failed"], "h": helper}, partition=COORDINATOR)
                    message = _next(queue, mine, 0.5)
                    if not message:
                        if not busy and time.monotonic() - heard > HELPER_IDLE_S:
                            break  # its container is gone
                        continue
                    heard = time.monotonic()
                    if "stop" in message:
                        break
                    self.conn.send({"id": rid, "chunk": message, "path": str(pdf)})
                    busy += 1
        except BaseException:
            print(f"helping with job {job_id} interrupted; container exiting", flush=True)
            self.server.kill()
            os._exit(1)
        finally:
            pdf.unlink(missing_ok=True)
        if self.inputs == 1:
            modal.experimental.stop_fetching_inputs()  # started for this: no idle window
        return {"chunks": chunks}

    @modal.exit()
    def stop(self):
        if self.conn is not None:
            self.conn.close()
        self.server.terminate()
        self.server.wait(30)


def _next(queue: modal.Queue, partition: str, timeout_s: float) -> dict:
    """The next message in a partition, or {} after timeout_s."""
    try:
        return queue.get(timeout=timeout_s, partition=partition)
    except queues.Empty:
        return {}


class _Sharing:
    """A document's chunks shared with helpers, on the side of the container parsing it: starts the helpers, puts the
    PDF in the caller's volume for them, and passes their messages, and their results from the volume, to the parse
    server. The server deals the chunks (lexer_studio/parse/fanout.py)."""

    def __init__(self, conn, rid: str, volume: modal.Volume, queue: modal.Queue, job_id: str, helpers: int,
                 received: float):
        self.conn, self.rid, self.volume, self.queue, self.job_id = conn, rid, volume, queue, job_id
        self.received = received  # when the document's call reached this container
        self.calls = {h: Parser().help.spawn(volume, queue, h, job_id) for h in range(helpers)}
        self.started: dict[int, dict] = {}  # helper -> seconds after the document's call reached it, its GPU
        self.ended: set[int] = set()
        self.stopping = threading.Event()
        self.relay = threading.Thread(target=self._relay, daemon=True)
        self.relay.start()

    def share(self, path: str) -> None:
        with self.volume.batch_upload() as batch:
            batch.put_file(path, SHARED)
        for h in self.calls:
            self.queue.put({"pdf": True}, partition=f"h{h}")

    def stop(self) -> None:
        """Tell every helper to stop. One still waiting for a container is not canceled: Modal may have started a
        container for it already, which would then sit idle for the scale-down window. It starts, reads this, and
        its container stops (or finds the queue deleted with the caller's call, and exits)."""
        self.stopping.set()
        self.relay.join()
        for h in self.calls:
            self.queue.put({"stop": True}, partition=f"h{h}")

    def report(self) -> dict:
        return {"asked": len(self.calls), "started": [self.started[h] for h in sorted(self.started)]}

    def _relay(self) -> None:
        checked = time.monotonic()
        while not self.stopping.is_set():
            try:
                messages = self.queue.get_many(100, timeout=1, partition=COORDINATOR)
            except queues.Empty:
                messages = []
            for message in messages:
                if "started" in message:
                    self.started[message["started"]] = {"after_s": round(message["at"] - self.received, 1),
                                                        "gpu": message["gpu"], "inputs": message["inputs"]}
                elif "result" in message:
                    data = b"".join(self.volume.read_file(f"fanout/{message['result']}"))
                    self.conn.send({**message, "data": data, "id": self.rid})
                else:  # want, failed
                    self.conn.send({**message, "id": self.rid})
            if time.monotonic() - checked > 5:  # a helper whose call ended or failed before the document did
                checked = time.monotonic()
                for h, call in self.calls.items():
                    if h in self.ended:
                        continue
                    try:
                        call.get(timeout=0)
                    except TimeoutError:  # Python's own: still running, or waiting for a container
                        continue
                    except Exception as e:  # Modal's, the call's: the type only, as everywhere here
                        print(f"helper {h} of job {self.job_id} failed: {type(e).__name__}", flush=True)
                    self.ended.add(h)
                    self.conn.send({"lost": h, "id": self.rid})
