import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pypdfium2 as pdfium
from docling.utils.locks import pypdfium2_lock

from lexer_studio.config import settings

# Lossy WebP keeps scanned pages ~6x smaller than PNG (noise compresses badly) while text stays sharp.
PAGE_IMAGE_QUALITY = 85
# Encoder effort 0-6. 2 encodes about twice as fast as the default 4, at the same size (measured on an
# annual report: 33 vs 61 ms per page, 68 vs 67 KB).
PAGE_IMAGE_METHOD = 2


class PageImages(threading.Thread):
    """Writes pages/<n>.webp (1-indexed, rotation applied) in the background, so Docling starts at once.

    pdfium is not thread-safe, and Docling calls it from its own threads too, so every pdfium call here holds
    Docling's lock. Encoding, nearly all the time (59 of 68 ms a page on the 10-K), runs outside it and outside the
    GIL, on settings.prep_threads threads (worker_threads if 0): with fast conversion, one thread left the result
    waiting for its page images (docs/parse-plan.md, Phase 4). Nothing else may use `pdf` until result().
    """

    def __init__(self, pdf: pdfium.PdfDocument, out_dir: Path, scale: float):
        super().__init__(name="page-images", daemon=True)
        self.pdf, self.out_dir, self.scale = pdf, out_dir, scale
        self.sizes: list[tuple[float, float]] = []
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with pypdfium2_lock:
                n = len(self.pdf)
            threads = max(1, settings.prep_threads or settings.worker_threads)
            with ThreadPoolExecutor(threads, thread_name_prefix="page-images") as pool:
                self.sizes = list(pool.map(self._write, range(n)))  # a page renders when a thread takes it
        except BaseException as e:  # re-raised by result(), in the thread that waits
            self.error = e

    def _write(self, i: int) -> tuple[float, float]:
        with pypdfium2_lock:
            page = self.pdf[i]
            bitmap = page.render(scale=self.scale)
            image = bitmap.to_pil().copy()  # own the pixels: freeing the bitmap is a pdfium call
            bitmap.close()
            page.close()
        image.save(self.out_dir / f"{i + 1}.webp", quality=PAGE_IMAGE_QUALITY, method=PAGE_IMAGE_METHOD)
        return image.width / self.scale, image.height / self.scale

    def result(self) -> list[tuple[float, float]]:
        """Wait until every page is written; each page's display size in points."""
        self.join()
        if self.error is not None:
            raise self.error
        return self.sizes
