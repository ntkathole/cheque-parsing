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
        "split":        "train",
    },
    timestamp_field="event_timestamp",
    description=(
        "HuggingFace cheques_sample_data (test split). "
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
        import os

        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            EasyOcrOptions,
            PdfPipelineOptions,
        )
        from docling.document_converter import DocumentConverter, ImageFormatOption

        # FEAST_OCR_DEVICE controls EasyOCR's use_gpu flag.
        # "auto" (default) → use GPU if available (MPS on Apple Silicon, CUDA on NVIDIA).
        # "cpu"            → force CPU; required when running concurrency > 1
        #                    on Apple Silicon (MPS is non-reentrant).
        _device = os.environ.get("FEAST_OCR_DEVICE", "auto").lower()
        _use_gpu = _device != "cpu"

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
            use_gpu=_use_gpu,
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

    concurrency=1: EasyOCR loads a ~500 MB model; MPS (Apple Silicon GPU)
    is a single device so only one worker can use it at a time anyway.
    A single actor processes all batches with the model loaded once,
    keeping total RAM well under 4 GB and avoiding swapping.

    repartition before map_batches is critical for streaming writes.
    HuggingFace datasets arrive as one large block regardless of row
    count.  With concurrency=1, the actor processes all batch_size=1
    mini-batches inside that one block and returns ONE output block at
    the very end — i.e. the downstream write stage gets nothing until
    every single image is OCR'd.  By repartitioning to one block per
    row first, each completed OCR batch immediately produces one output
    block which flows through filter → dedup → write without waiting
    for the remaining images.

    Concurrency is read from FEAST_OCR_CONCURRENCY (injected via
    feature_store.yaml → batch_engine.ray_conf.runtime_env.env_vars).
    Default 1 is correct for MPS (Apple Silicon single GPU).
    Set higher only when FEAST_OCR_DEVICE=cpu on multi-core machines.
    """
    import os

    # One block per row → streaming writes; cap at 9 999 (safe for any dataset size).
    ds = ds.repartition(min(ds.count(), 9999))
    _concurrency = int(os.environ.get("FEAST_OCR_CONCURRENCY", "1"))
    return ds.map_batches(
        _DoclingOCRWorker,
        batch_size=1,
        concurrency=_concurrency,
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
        import os

        import torch
        from transformers import CLIPModel, CLIPProcessor

        # FEAST_EMBED_DEVICE controls the PyTorch device for CLIP inference.
        # "auto" (default) → cuda > mps > cpu priority (standard PyTorch detection).
        # "cpu"            → force CPU; required when running concurrency > 1
        #                    on Apple Silicon (MPS is non-reentrant).
        # "cuda" / "mps"   → explicit device override.
        _device_pref = os.environ.get("FEAST_EMBED_DEVICE", "auto").lower()
        if _device_pref == "auto":
            if torch.cuda.is_available():
                self._device = "cuda"
            elif torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"
        else:
            self._device = _device_pref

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

    concurrency=1 (default): CLIP ViT-B/32 on MPS is a single GPU device;
    one actor holds the model loaded and processes all batches sequentially
    without the overhead of model copies or MPS contention.

    repartition mirrors _ocr_transform — see that function's docstring for
    the full explanation of why this is required for streaming writes.

    Concurrency is read from FEAST_EMBED_CONCURRENCY (injected via
    feature_store.yaml → batch_engine.ray_conf.runtime_env.env_vars).
    Default 1 is correct for MPS (Apple Silicon single GPU).
    Set higher only when FEAST_EMBED_DEVICE=cpu on multi-core machines.
    """
    import os

    ds = ds.repartition(min(ds.count(), 9999))
    _concurrency = int(os.environ.get("FEAST_EMBED_CONCURRENCY", "1"))
    return ds.map_batches(
        _ChequeImageEmbedder,
        batch_size=1,
        concurrency=_concurrency,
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
