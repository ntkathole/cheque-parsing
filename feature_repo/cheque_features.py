"""
Feast feature definitions for the cheque-parsing example.

Data source
───────────
cheque_hf_source   –  RaySource (reader_type="huggingface")

                       Uses RaySource to read the
                       HuggingFace dataset.

                       At feast materialize, RayOfflineStore resolves
                       the descriptor by calling:
                           ray.data.from_huggingface(load_dataset(...))
                       and the resulting Dataset is piped into the
                       RayTransformation UDFs.

                       Each row has the HuggingFace columns:
                         image          {'bytes': JPEG/PNG bytes, 'path': None}
                         ground_truth   str (JSON labels)
                       Plus columns we add:
                         cheque_id      INT64
                         event_timestamp TIMESTAMP

Feature views
─────────────
cheque_features    –  BatchFeatureView + RayTransformation (_DoclingOCRWorker):
                       reads image → Docling OCR → structured fields.

cheque_embeddings  –  BatchFeatureView + RayTransformation (_ChequeImageEmbedder):
                       reads image → CLIP ViT-B/32 → 512-dim embeddings.

Both executed by RayComputeEngine (batch_engine.type: ray.engine) as DAG nodes.
Zero local file storage required.
"""

import inspect
from datetime import timedelta

import ray.data

from feast import Entity, Field
from feast.batch_feature_view import BatchFeatureView
from feast.infra.offline_stores.contrib.ray_offline_store.ray_source import (
    RaySource,
)
from feast.transformation.ray_transformation import RayTransformation
from feast.types import Array, Float32, String
from feast.value_type import ValueType

# ──────────────────────────────────────────────────────────────────
# Entity
# ──────────────────────────────────────────────────────────────────

cheque = Entity(
    name="cheque_id",
    value_type=ValueType.INT64,
    description="Unique integer identifier for a cheque image.",
)

# ── Data source descriptor ────────────────────────────────────────────────────
# RaySource stores ONLY metadata — dataset name, split, no live object.
# RayOfflineStore._resolve_source_dataset() reads these fields and calls:
#   load_dataset(dataset_name, split=split) → ray.data.from_huggingface(...)
# at materialisation time.  No data is loaded when this module is imported.

cheque_hf_source = RaySource(
    name="cheque_hf_source",
    reader_type="huggingface",
    reader_options={
        "dataset_name": "shivalikasingh/cheques_sample_data",
        "split":        "train[:5]",    # smoke-test slice; change to "train" for full run
    },
    timestamp_field="event_timestamp",
    description=(
        "HuggingFace shivalikasingh/cheques_sample_data (test split). "
        "Loaded at feast materialize time via ray.data.from_huggingface(). "
        "Each row: image (bytes dict), ground_truth (JSON str)."
    ),
)

# ──────────────────────────────────────────────────────────────────
# Transformation 1: Docling OCR
#
# Runs on the RayComputeEngine as:
#   RayReadNode(cheque_hf_source)       ← HuggingFace via RaySource
#     → RayTransformationNode(_DoclingOCRWorker)
#     → RayWriteNode(online store)
#
# _DoclingOCRWorker loads the Docling DocumentConverter once per
# Ray worker (stateful class) and processes PIL.Image batches.
# ──────────────────────────────────────────────────────────────────


class _DoclingOCRWorker:
    """
    Stateful Ray worker: load Docling once, process many JPEG/PNG byte batches.

    Settings tuned for printed Indian bank cheques:
    - EasyOCR backend (handles mixed serif/handwriting fonts)
    - 2x image upscale before OCR
    - Table structure detection disabled (cheques are not tabular PDFs)
    """

    KNOWN_BANKS = [
        "AXIS BANK", "HDFC BANK", "ICICI BANK", "SBI",
        "STATE BANK OF INDIA", "KOTAK MAHINDRA BANK",
        "PUNJAB NATIONAL BANK", "BANK OF BARODA",
        "CANARA BANK", "UNION BANK", "YES BANK", "IDBI BANK",
    ]

    def __init__(self):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            EasyOcrOptions,
            PdfPipelineOptions,
        )
        from docling.document_converter import DocumentConverter, ImageFormatOption

        opts = PdfPipelineOptions()
        opts.do_ocr                    = True
        opts.do_table_structure        = False  # cheques have no tables
        opts.images_scale              = 2.0   # 2× upscale improves character detail
        # Disable picture classification: Docling's layout model tends to label
        # the entire cheque as an "image figure" and outputs <!-- image --> instead
        # of applying OCR.  Setting these to False forces every region through the
        # OCR pipeline regardless of the layout classification.
        opts.do_picture_classification = False
        opts.do_picture_description    = False
        opts.ocr_options               = EasyOcrOptions(
            lang=["en"],
            # use_gpu=True lets EasyOCR use MPS (Apple Silicon GPU) for
            # inference, which is significantly faster than CPU on M-series.
            use_gpu=True,
            confidence_threshold=0.2,
        )
        self._converter = DocumentConverter(
            format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts)}
        )

    def _extract(self, text: str) -> dict:
        """Regex field extractor for OCR output."""
        import re

        r: dict = {
            "amt_in_words": "", "amt_in_figures": "",
            "payee_name": "", "bank_name": "", "cheque_date": "",
            "raw_text": text, "extraction_confidence": 0.0,
            "docling_pipeline": "docling-easyocr",
        }
        tl = text.lower()

        for bank in self.KNOWN_BANKS:
            if bank.lower() in tl:
                r["bank_name"] = bank
                break

        m = re.search(r"\b(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})\b", text)
        if m:
            r["cheque_date"] = m.group(1)

        for pat in [
            r"(?:rs\.?\s*|inr\s*|₹\s*)(\d[\d,]{1,7}(?:\.\d{2})?)",
            r"\b(\d{2,6})\b",
        ]:
            for raw_m in re.findall(pat, tl):
                digits = raw_m.replace(",", "")
                if digits.isdigit() and 10 < int(digits) < 1_000_000:
                    r["amt_in_figures"] = digits
                    break
            if r["amt_in_figures"]:
                break

        for pat in [
            r"(?:rupees?|say\s+rupees?)[:\s]+([\w\s]+?)(?:\s+only|\s*$)",
            r"(?:amount\s+in\s+words?)[:\s]+([\w\s]+?)(?:\s+only|\s*$)",
        ]:
            m = re.search(pat, tl)
            if m:
                cleaned = re.sub(r"[^a-zA-Z\s]", "", m.group(1)).strip().title()
                if len(cleaned) > 3:
                    r["amt_in_words"] = cleaned
                    break

        for pat in [
            r"(?:pay\s+to|payee)[:\s]+([A-Z][a-zA-Z\s\.'-]{2,40})",
            r"pay\s+([A-Z][a-zA-Z\s\.'-]{2,35})(?:\s+or\s+bearer)?",
        ]:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                name = m.group(1).strip().rstrip(".,")
                if 2 < len(name) < 50:
                    r["payee_name"] = name
                    break

        fields = ["amt_in_words", "amt_in_figures", "payee_name", "bank_name", "cheque_date"]
        r["extraction_confidence"] = round(sum(1 for f in fields if r[f]) / len(fields), 2)
        return r

    def __call__(self, batch: dict) -> dict:
        """
        batch - dict of arrays produced by ray.data.from_huggingface().

        ray.data delivers the HuggingFace Image column as a struct:
          {'bytes': <JPEG/PNG bytes>, 'path': None}
      

        Columns from HuggingFace: 'image' (struct), 'ground_truth' (str).
        Outputs include 'cheque_id' (enumerated) and 'event_timestamp' (now).
        """
        import io
        from datetime import datetime, timezone

        from docling.datamodel.base_models import DocumentStream

        results: dict = {
            "cheque_id": [], "event_timestamp": [],
            "amt_in_words": [], "amt_in_figures": [],
            "payee_name": [], "bank_name": [], "cheque_date": [],
            "raw_text": [], "extraction_confidence": [], "docling_pipeline": [],
        }

        # HuggingFace columns are 'image' and 'ground_truth' only.
        # cheque_id uses SHA-256 (first 4 bytes → positive int32) so the ID
        # is stable across processes (unlike Python's hash(), which varies with
        # PYTHONHASHSEED).  The same image always produces the same cheque_id,
        # which is required for the OCR and embedding tables to share entity keys.
        # Naive UTC avoids the Ray numpy_support timezone-stripping UserWarning.
        import hashlib
        n = len(batch["image"])
        indices = [
            int.from_bytes(hashlib.sha256(s["bytes"]).digest()[:4], "big") & 0x7FFFFFFF
            for s in batch["image"]
        ]
        timestamps = [datetime.now(timezone.utc).replace(tzinfo=None)] * n

        for cheque_id, event_ts, img_struct in zip(indices, timestamps, batch["image"]):
            try:
                # ray.data.from_huggingface() delivers Image columns as
                # {'bytes': <JPEG/PNG bytes>, 'path': None}.  Extract the
                # bytes and detect JPEG vs PNG from the magic header so
                # Docling picks the right parser — no PIL decode needed.
                raw_bytes = img_struct["bytes"]
                ext = ".jpg" if raw_bytes[:2] == b"\xff\xd8" else ".png"
                src = DocumentStream(
                    name=f"cheque_{cheque_id}{ext}",
                    stream=io.BytesIO(raw_bytes),
                )
                res = self._converter.convert(src)
                fields = self._extract(res.document.export_to_markdown())
            except Exception as exc:
                fields = {
                    "amt_in_words": "", "amt_in_figures": "",
                    "payee_name": "", "bank_name": "", "cheque_date": "",
                    "raw_text": f"ERROR: {exc}", "extraction_confidence": 0.0,
                    "docling_pipeline": "docling-easyocr",
                }

            results["cheque_id"].append(int(cheque_id))
            results["event_timestamp"].append(event_ts)
            for key in ["amt_in_words", "amt_in_figures", "payee_name",
                        "bank_name", "cheque_date", "raw_text",
                        "extraction_confidence", "docling_pipeline"]:
                results[key].append(fields[key])

        return results


def _ocr_transform(ds: ray.data.Dataset) -> ray.data.Dataset:
    """
    RayTransformation UDF: JPEG/PNG bytes → Docling OCR fields.

    Each Ray worker loads the DocumentConverter exactly once via
    the stateful _DoclingOCRWorker class.

    Concurrency tuned for 12-CPU / 36 GB machines:
      concurrency=8  – leaves ~2 CPUs for Ray overhead; each Docling
                       worker holds ~1.5–2 GB RAM (models + image).
      batch_size=1   – one image per batch so each actor stays busy
                       and finishes quickly; avoids one slow image
                       stalling an entire 2-image batch.

    repartition(concurrency) before map_batches is critical: HuggingFace
    datasets arrive as a single block regardless of row count, which
    forces all batches to execute serially in one actor.  Splitting into
    one block per worker lets all actors start immediately.

    concurrency=1: EasyOCR loads a ~500 MB model; MPS (Apple Silicon GPU)
    is a single device so only one worker can use it at a time anyway.
    A single actor processes all batches with the model loaded once,
    keeping total RAM well under 4 GB and avoiding swapping.
    """
    return ds.map_batches(
        _DoclingOCRWorker,
        batch_size=1,
        concurrency=1,
        zero_copy_batch=False,
    )


_ocr_udf_source = inspect.getsource(_ocr_transform)


# ──────────────────────────────────────────────────────────────────
# BatchFeatureView 1: OCR-extracted structured fields
# ──────────────────────────────────────────────────────────────────

cheque_features_view = BatchFeatureView(
    name="cheque_features",
    entities=[cheque],
    online=True,
    ttl=timedelta(days=365),
    schema=[
        Field(name="amt_in_words",          dtype=String,  description="Amount in words"),
        Field(name="amt_in_figures",        dtype=String,  description="Amount in figures"),
        Field(name="payee_name",            dtype=String,  description="Name of payee"),
        Field(name="bank_name",             dtype=String,  description="Issuing bank name"),
        Field(name="cheque_date",           dtype=String,  description="Date on cheque"),
        Field(name="raw_text",              dtype=String,  description="Full OCR text"),
        Field(name="extraction_confidence", dtype=Float32, description="Field fill rate [0,1]"),
        Field(name="docling_pipeline",      dtype=String,  description="OCR backend used"),
    ],
    source=cheque_hf_source,            # ← HuggingFace dataset is the source
    feature_transformation=RayTransformation(
        udf=_ocr_transform,
        udf_string=_ocr_udf_source,
        name="docling_ocr",
        description=(
            "Runs Docling EasyOCR on raw cheque images via RayComputeEngine. "
            "DocumentConverter loaded once per Ray worker (stateful class)."
        ),
    ),
    tags={"team": "data-science", "domain": "banking"},
)


# ──────────────────────────────────────────────────────────────────
# Transformation 2: CLIP ViT-B/32 image embedding
#
# Same source (cheque_hf_source) — read independently of the OCR view.
# ──────────────────────────────────────────────────────────────────


class _ChequeImageEmbedder:
    """
    Stateful Ray worker: load CLIP ViT-B/32 once, embed many batches.

    Embeddings are L2-normalised (512-dim) so cosine similarity
    equals a plain dot product.
    """

    MODEL_ID = "openai/clip-vit-base-patch32"

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if torch.cuda.is_available():
            self._device = "cuda"
        elif torch.backends.mps.is_available():
            # Apple Silicon Metal Performance Shaders
            self._device = "mps"
        else:
            self._device = "cpu"
        self._processor = CLIPProcessor.from_pretrained(self.MODEL_ID)
        self._model = CLIPModel.from_pretrained(self.MODEL_ID).to(self._device)
        self._model.eval()

    def __call__(self, batch: dict) -> dict:
        """
        batch – dict of arrays from ray.data.from_huggingface().

        ray.data delivers the HuggingFace Image column as a struct:
          {'bytes': <JPEG/PNG bytes>, 'path': None}
        CLIPProcessor requires a PIL.Image, so a PIL decode step is necessary
        here (unlike Docling, which can accept raw bytes via DocumentStream).
        """
        import io
        from datetime import datetime, timezone

        import torch
        from PIL import Image as PILImage

        # HuggingFace columns are 'image' and 'ground_truth' only.
        # Same SHA-256-based ID as _DoclingOCRWorker — stable across processes
        # so that OCR and embedding tables always share the same entity keys.
        import hashlib
        n = len(batch["image"])
        indices = [
            int.from_bytes(hashlib.sha256(s["bytes"]).digest()[:4], "big") & 0x7FFFFFFF
            for s in batch["image"]
        ]
        timestamps = [datetime.now(timezone.utc).replace(tzinfo=None)] * n

        embeddings = []
        for img_struct in batch["image"]:
            # ray.data.from_huggingface() delivers Image columns as
            # {'bytes': <JPEG/PNG bytes>, 'path': None}.
            # CLIPProcessor requires PIL.Image, so a decode step is needed.
            pil_img = PILImage.open(io.BytesIO(img_struct["bytes"])).convert("RGB")
            inputs = self._processor(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                feat = self._model.get_image_features(**inputs)
                feat = feat / feat.norm(dim=-1, keepdim=True)
            embeddings.append(feat.squeeze().cpu().tolist())

        return {
            "cheque_id":       [int(i) for i in indices],
            "event_timestamp": list(timestamps),
            "image_embedding": embeddings,
            "embedding_model": [self.MODEL_ID] * len(embeddings),
        }


def _embedding_transform(ds: ray.data.Dataset) -> ray.data.Dataset:
    """
    RayTransformation UDF: JPEG/PNG bytes → PIL → CLIP ViT-B/32 embeddings.

    Concurrency tuned for Apple Silicon (MPS) / 36 GB machines:
      concurrency=4  – MPS inference is sequential (one device), but 4
                       workers pipeline CPU-side pre-processing (PIL
                       decode, CLIPProcessor) ahead of MPS.
      batch_size=1   – one image per batch; matches repartition granularity
                       so every actor gets work immediately.

    repartition(concurrency) mirrors _ocr_transform: the HuggingFace source
    arrives as a single block, so we must split it explicitly.

    concurrency=1: CLIP ViT-B/32 on MPS is a single GPU device; one actor
    holds the model loaded and processes all batches sequentially without
    the overhead of model copies or MPS contention.
    """
    return ds.map_batches(
        _ChequeImageEmbedder,
        batch_size=1,
        concurrency=1,
        zero_copy_batch=False,
    )


_embed_udf_source = inspect.getsource(_embedding_transform)


# ──────────────────────────────────────────────────────────────────
# BatchFeatureView 2: CLIP visual embeddings
# ──────────────────────────────────────────────────────────────────

cheque_embeddings_view = BatchFeatureView(
    name="cheque_embeddings",
    entities=[cheque],
    online=True,
    ttl=timedelta(days=365),
    schema=[
        Field(
            name="image_embedding",
            dtype=Array(Float32),
            description="CLIP ViT-B/32 visual embedding (512-dim, L2-normalised).",
        ),
        Field(
            name="embedding_model",
            dtype=String,
            description="HuggingFace model ID used to generate the embedding.",
        ),
    ],
    source=cheque_hf_source,            # ← same HuggingFace source
    feature_transformation=RayTransformation(
        udf=_embedding_transform,
        udf_string=_embed_udf_source,
        name="clip_image_embedder",
        description=(
            "Distributes CLIP ViT-B/32 inference across Ray workers. "
            "Model loaded once per worker (stateful class pattern)."
        ),
    ),
    tags={"team": "data-science", "domain": "banking", "modality": "vision"},
)
