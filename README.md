# Cheque Parsing with Feast + Ray + Docling + CLIP

An end-to-end example that reads **2,800 cheque images directly from HuggingFace**
via a `RaySource` descriptor, generates OCR features (Docling + EasyOCR) and
visual embeddings (CLIP ViT-B/32) as `RayTransformation` UDFs executed by
`RayComputeEngine`, and serves them from a Feast online store.

**Zero local file storage** — no Parquet files, no PNG files, no ingestion script.
`RaySource` is a pure metadata descriptor; at `feast materialize`,
`RayOfflineStore` resolves it by calling `ray.data.from_huggingface()` and
pipes the resulting Dataset straight into the transformation DAG.

## Architecture

```
cheque_hf_source = RaySource(
    reader_type    = "huggingface",
    reader_options = {
        "dataset_name": "shivalikasingh/cheques_sample_data",
        "split":        "train",           # 2 800 images
    },
)
          │  feast materialize
          ▼
RayOfflineStore → ray.data.from_huggingface(...)
  Each row: image {'bytes': JPEG/PNG bytes, 'path': None} · ground_truth (JSON)
          │  RayComputeEngine DAG (two independent pipelines)
          ▼
cheque_features (BatchFeatureView)
  RayReadNode(cheque_hf_source)
    → repartition(2 800 blocks)            ← one block per image; enables streaming writes
    → RayTransformationNode(_DoclingOCRWorker)
        bytes → Docling EasyOCR            ← stateful actor, model loaded once
        concurrency controlled by FEAST_OCR_CONCURRENCY (default 1 for MPS)
    → RayFilterNode → RayDedupNode
    → RayWriteNode(write_concurrency=1)    ← SQLite: single writer
      → payee_name, amt_in_figures, bank_name, cheque_date, raw_text …

cheque_embeddings (BatchFeatureView)
  RayReadNode(cheque_hf_source)
    → repartition(2 800 blocks)
    → RayTransformationNode(_ChequeImageEmbedder)
        bytes → PIL → CLIP ViT-B/32        ← stateful actor, model loaded once
        concurrency controlled by FEAST_EMBED_CONCURRENCY (default 1 for MPS)
    → RayFilterNode → RayDedupNode
    → RayWriteNode(write_concurrency=1)
      → image_embedding (512-dim, L2-normalised), embedding_model

          │  online store (SQLite)
          ▼
store.get_online_features(cheque_id=<sha256_id>)
  → OCR fields + 512-dim CLIP embedding

          │  text-to-image semantic search
          ▼
query_online_store.py text-search --query "HDFC bank five thousand"
  → CLIP text encoder → cosine similarity over all stored image embeddings
```

## Ray / Feast integration

| Config key | Value | Role |
|---|---|---|
| `offline_store.type` | `ray` | `RayOfflineStore` — resolves `RaySource`, distributed PIT joins |
| `batch_engine.type` | `ray.engine` | `RayComputeEngine` — executes `RayTransformation` DAG nodes |
| `batch_engine.write_concurrency` | `1` | Serialise SQLite writes; increase for Redis/DynamoDB |
| `batch_engine.ray_conf.runtime_env.env_vars.PYTHONPATH` | feature_repo path | Makes `cheque_features` importable on Ray workers |
| `batch_engine.ray_conf.runtime_env.env_vars.FEAST_OCR_CONCURRENCY` | `"1"` | OCR actors (1 = MPS; set higher with `FEAST_OCR_DEVICE=cpu`) |
| `batch_engine.ray_conf.runtime_env.env_vars.FEAST_EMBED_CONCURRENCY` | `"1"` | Embedding actors (same rule as OCR) |

## Entity ID design

`cheque_id` is a **stable SHA-256-based integer** (first 4 bytes, big-endian, masked to
int32 positive): `int.from_bytes(sha256(image_bytes).digest()[:4], "big") & 0x7FFFFFFF`.

Using the raw image bytes (with HuggingFace `Image(decode=False)`) ensures the same
image always produces the same ID across the materialization workers and the query
script — no PIL re-encoding that would change the bytes and therefore the hash.

## HuggingFace dataset

| Field | Type | Description |
|---|---|---|
| `image` | struct `{'bytes', 'path'}` | Raw JPEG/PNG bytes — decoded inside workers only |
| `ground_truth` | `str` (JSON) | `amt_in_words`, `amt_in_figures`, `payee_name`, `bank_name`, `cheque_date` |

Dataset: [shivalikasingh/cheques_sample_data](https://huggingface.co/datasets/shivalikasingh/cheques_sample_data) ·
4 000 rows total · train 2 800 · validation 800 · test 400

## Docling settings for cheque accuracy

| Option | Value | Reason |
|---|---|---|
| `do_ocr` | `True` | Cheques are scanned images, not born-digital PDFs |
| `do_table_structure` | `False` | No tables — skip for speed |
| `images_scale` | `2.0` | 2× up-scale; finer character detail for small text |
| OCR backend | `EasyOcrOptions(lang=['en'])` | Handles mixed serif/handwriting fonts on Indian cheques |
| `confidence_threshold` | `0.2` | Retains low-confidence tokens for complete text capture |
| `use_gpu` | env-controlled | `True` (auto) for MPS/CUDA; `False` when `FEAST_OCR_DEVICE=cpu` |

## File structure

```
cheque-parsing/
├── README.md
├── requirements.txt
├── cheque_feast_demo.ipynb        ← Interactive walkthrough (start here)
├── feature_repo/
│   ├── feature_store.yaml         ← offline_store: ray + batch_engine: ray.engine + runtime_env
│   ├── cheque_features.py         ← Entity + RaySource + BatchFeatureView × 2 + RayTransformation × 2
│   └── data/                      ← Created at runtime
│       ├── registry.db            ← Feast registry (feast apply)
│       └── online_store.db        ← SQLite feature store (feast materialize)
└── scripts/
    ├── query_online_store.py      ← CLI: list / lookup / search / text-search / filter / sample
    └── evaluate_accuracy.py       ← OCR accuracy against HuggingFace ground truth
```

## Quick start

### 1  Install dependencies

```bash
pip install -r requirements.txt
```

### 2  Start a local Ray cluster

```bash
RAY_ENABLE_MAC_LARGE_OBJECT_STORE=1 \
ray start --head \
  --dashboard-host=0.0.0.0 --dashboard-port=8265 \
  --num-cpus=$(nproc) --object-store-memory=2147483648
```

### 3  Run the notebook

```bash
jupyter lab cheque_feast_demo.ipynb
```

### Or run as scripts

```bash
# Step 1 – register feature definitions (no data loaded)
cd feature_repo
feast apply

# Step 2 – materialize all 2 800 images (~40 min on Apple M-series with MPS)
RAY_ENABLE_MAC_LARGE_OBJECT_STORE=1 TOKENIZERS_PARALLELISM=false \
feast materialize 2020-01-01T00:00:00 2026-12-31T00:00:00
cd ..

# Step 3 – explore the online store
python scripts/query_online_store.py list
python scripts/query_online_store.py sample --n 5
python scripts/query_online_store.py lookup --index 0        # by dataset index
python scripts/query_online_store.py filter --bank "AXIS" --top-k 10

# Step 4 – semantic text-to-image search via CLIP
TOKENIZERS_PARALLELISM=false \
python scripts/query_online_store.py text-search \
  --query "HDFC bank cheque five thousand rupees" --top-k 5

# Step 5 – evaluate OCR accuracy against ground truth
python scripts/evaluate_accuracy.py --split test --num-samples 200
```

## Feature store schema

```
Entity:    cheque_id (int64)   ← SHA-256(image_bytes)[:4] as positive int32

BatchFeatureView: cheque_features      (source: cheque_hf_source / RaySource)
  Transformation: _DoclingOCRWorker    (RayTransformation via RayComputeEngine)
  ├── amt_in_words          String     — amount in words
  ├── amt_in_figures        String     — numeric amount
  ├── payee_name            String     — pay-to name
  ├── bank_name             String     — issuing bank
  ├── cheque_date           String     — date on cheque
  ├── raw_text              String     — full Docling OCR text
  ├── extraction_confidence Float32    — fraction of fields extracted [0, 1]
  └── docling_pipeline      String     — pipeline identifier

BatchFeatureView: cheque_embeddings    (source: cheque_hf_source / RaySource)
  Transformation: _ChequeImageEmbedder (RayTransformation via RayComputeEngine)
  ├── image_embedding       Array(Float32)   ← 512-dim CLIP ViT-B/32, L2-normalised
  └── embedding_model       String           ← "openai/clip-vit-base-patch32"
```

## Streaming materialization design

The pipeline is carefully designed for streaming writes to the online store:

1. **Repartition**: `RaySource` delivers the entire HuggingFace dataset as a single
   large block. Both `_ocr_transform` and `_embedding_transform` call
   `ds.repartition(min(ds.count(), 9999))` before `map_batches` — one block per image —
   so each completed batch immediately flows downstream without waiting for all images.

2. **Streaming dedup**: `RayDedupNode` uses per-block `drop_duplicates` during
   materialization (instead of the global `groupby().map_groups()` that would block
   the full pipeline). Cross-block duplicates are resolved by the online store UPSERT.

3. **Serial writes**: `write_concurrency: 1` in `feature_store.yaml` ensures a single
   Ray actor writes to SQLite, preventing "database is locked" errors.

## Actual OCR accuracy (observed)

On the full train split (2 800 cheques) with EasyOCR + 2× up-scale:

| Metric | Value |
|---|---|
| Cheques with any field extracted | ~3% (≥40% confidence) |
| Average extraction confidence | ~0.20 |
| Bank name exact match | ~3% (only AXIS BANK and SBI reliably detected) |

**Note**: Handwritten Indian bank cheques are extremely challenging for
general-purpose OCR models. Non-standard fonts, stamp overlays, degraded scans,
and mixed handwriting/print cause low extraction rates. The CLIP image embeddings
remain useful for semantic retrieval regardless of OCR quality —
`text-search` uses the visual features and is more reliable for retrieval tasks.

## Running on Red Hat OpenShift AI (RHOAI)

1. Create a Workbench with the **Standard Data Science** notebook image.
2. Clone this repository and open `cheque_feast_demo.ipynb`.
3. In `feature_store.yaml`, set `ray_address: "auto"` (for an existing KubeRay cluster
   accessible on the same network) or specify the GCS address directly:
   ```yaml
   offline_store:
     ray_address: "<gcs-host>:6380"
   batch_engine:
     ray_address: "<gcs-host>:6380"
   ```
4. For multi-node clusters, replace `runtime_env.env_vars.PYTHONPATH` with
   `runtime_env.working_dir` pointing to the feature_repo (Ray will zip and distribute it).
5. Replace SQLite with Redis for multi-replica online serving (`feast[redis]`).
6. For parallel GPU inference: set `FEAST_OCR_DEVICE: "cuda"`, `FEAST_EMBED_DEVICE: "cuda"`,
   and `FEAST_OCR_CONCURRENCY`/`FEAST_EMBED_CONCURRENCY` equal to the number of GPUs.
   Also add `num_gpus: 1` under `batch_engine.worker_task_options`.
