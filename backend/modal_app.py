"""The GPU parse service on Modal (docs/parse-plan.md): one GPU per container (an A10, or an L40S when no A10 is
free), four converter processes sharing each document's chunks, OCR on the GPU too (docintel/parse/ocr_gpu.py).
A container starts when a document comes, stays up 10 idle minutes after its last one, then stops; at most four run
at once. The worker calls it through docintel/parse/remote.py. A container's first start, per GPU type and deploy,
saves a memory snapshot with the models on the GPU (Modal's GPU snapshots, in alpha); later starts restore it, about
20 s sooner (docs/parse-plan.md). From backend/:

    .venv/bin/modal deploy modal_app.py

The image is built from this backend's lockfile with PyTorch's CUDA build in place of the CPU one, and the layout,
table and OCR models baked in: nothing is downloaded at run time. The parser runs in that environment, as its own server
process (docintel/parse/service.py); this module only starts it and passes requests on, so it never imports the
parser into Modal's own Python.
"""

import time

BOOT = time.time()  # when this container's process started

import io  # noqa: E402
import os  # noqa: E402
import secrets  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402
from multiprocessing.connection import Client  # noqa: E402
from pathlib import Path  # noqa: E402

import modal  # noqa: E402

APP = "docintel-parse"
BACKEND = Path(__file__).parent
PY = "/app/.venv/bin/python"
PROCESSES = 4  # per L4: the 10-K in 23 s, against 59 s in one process (docs/research-parse-speed.md, 5.3)
CPUS = 8
# GPU types in order of preference: Modal tries the first, then falls back. A10 by default; an L40S parses about 30%
# faster for about 1.5x the container's price per hour (docs/parse-plan.md). No L4: often none came for 10 minutes or
# more. Each needs 24 GB or more for four processes on page images (about 15 GB), so not a T4.
GPUS = ["A10", "L40S"]
WARM_UP = "/app/warm_up.pdf"
SOCKET = "/tmp/docintel-parse.sock"
ORIGINAL, RESULT = "original", "result.tar"  # in the caller's volume, as docintel/parse/remote.py names them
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
# OCR's PyTorch weights (docintel/parse/ocr_gpu.py, which names the same files), checked against RapidOCR's SHA256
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

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("tesseract-ocr", "procps")  # Tesseract only detects page orientation (ingest.py)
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
    .env({"HF_HUB_OFFLINE": "1", "PYTHONPATH": "/app", "DOCINTEL_STORAGE_DIR": "/tmp/storage",
          "DOCINTEL_DEVICE": "auto", "DOCINTEL_WORKER_THREADS": str(CPUS // PROCESSES),
          "DOCINTEL_PREP_THREADS": str(CPUS)})
    # Last, and added when a container starts rather than built in: changing the code rebuilds nothing.
    .add_local_file(BACKEND / "tests/fixtures/generated/digital.pdf", WARM_UP)
    .add_local_dir(BACKEND / "docintel", "/app/docintel", ignore=["**/__pycache__", "**/*.pyc"])
)
app = modal.App(APP)


@app.cls(image=image, gpu=GPUS, cpu=float(CPUS), memory=32768, timeout=1800, scaledown_window=600, max_containers=4,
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
        self.server = subprocess.Popen([PY, "-m", "docintel.parse.service", SOCKET, str(PROCESSES), WARM_UP],
                                       cwd="/app", env={**os.environ, "DOCINTEL_SERVICE_KEY": key})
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

    @modal.enter(snap=False)
    def restored(self):
        self.restored_at = time.time()  # after a restore; on a start that saved a snapshot, right after start()

    @modal.method()
    def parse(self, volume: modal.Volume, queue: modal.Queue, content_type: str, document_id: str, job_id: str,
              budget_s: float | None = None, elapsed_s: float = 0.0, chunk_pages: int | None = None) -> dict:
        """Parse the document the caller put in its ephemeral `volume` (ORIGINAL), and put the archive there
        (RESULT). The call's arguments and result, which Modal keeps for days, hold ids and numbers only.
        `queue` gets {"started"} when the call reaches this container, then each stage as it starts."""
        received = time.time()
        try:
            queue.put({"started": received})
            data = b"".join(volume.read_file(ORIGINAL))
            read = time.time()
            rid = secrets.token_hex(8)
            self.conn.send({"id": rid, "data": data, "content_type": content_type, "document_id": document_id,
                            "job_id": job_id, "budget_s": budget_s, "elapsed_s": elapsed_s,
                            "chunk_pages": chunk_pages})
            del data
            while True:
                reply = self.conn.recv()
                if reply.get("id") != rid:
                    continue  # a canceled call's
                if "progress" not in reply:
                    break
                queue.put({"progress": reply["progress"]})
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
                              "restored": self.restored_at, "gpu": self.gpu, "startup": self.timings}
        return reply

    @modal.exit()
    def stop(self):
        if self.conn is not None:
            self.conn.close()
        self.server.terminate()
        self.server.wait(30)
