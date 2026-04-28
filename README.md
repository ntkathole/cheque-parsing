# Cheque Parsing with Feast + Ray + Docling + CLIP

An end-to-end example that reads cheque images **directly from HuggingFace**
via a `RaySource` descriptor, generates OCR features (Docling) and visual
embeddings (CLIP ViT-B/32) as `RayTransformation` UDFs executed by
`RayComputeEngine`, and serves them via a Feast online store.

**Zero local file storage** — no Parquet files, no PNG files, no ingestion
script. `RaySource` is a pure metadata descriptor; at `feast materialize`,
`RayOfflineStore` resolves it by calling `ray.data.from_huggingface()` and
pipes the resulting Dataset straight into the transformation DAG.

## Architecture

```
cheque_hf_source = RaySource(
    reader_type = "huggingface",
    reader_options = {
        "dataset_name": "shivalikasingh/cheques_sample_data",
        "split": "test",
    },
)
          │  feast materialize
          ▼
RayOfflineStore → ray.data.from_huggingface(...)
  Each row: image (PIL.Image) · ground_truth (JSON str)
          │  RayComputeEngine DAG
          ▼
cheque_features (BatchFeatureView)
  RayReadNode(cheque_hf_source)
    → RayTransformationNode(_DoclingOCRWorker)
        PIL.Image → PNG bytes → Docling EasyOCR, loaded once per worker
    → RayWriteNode → payee_name, amt_in_figures, cheque_date …

cheque_embeddings (BatchFeatureView)
  RayReadNode(cheque_hf_source)   ← same source, no re-download
    → RayTransformationNode(_ChequeImageEmbedder)
        PIL.Image → CLIP ViT-B/32, 512-dim L2-norm, loaded once per worker
    → RayWriteNode → image_embedding
          │
          ▼
store.get_online_features(cheque_id=42)
  → OCR fields + 512-dim CLIP embedding
```

## Ray / Feast integration

| Config key | Value | Role |
|---|---|---|
| `offline_store.type` | `ray` | `RayOfflineStore` — resolves `RaySource`, distributed PIT joins |
| `batch_engine.type` | `ray.engine` | `RayComputeEngine` — executes `RayTransformation` DAG nodes |

## HuggingFace dataset

| Field | Type | Description |
|---|---|---|
| `image` | `PIL.Image` | Cheque scan |
| `ground_truth` | `str` (JSON) | `amt_in_words`, `amt_in_figures`, `payee_name`, `bank_name`, `cheque_date` |

4,000 rows total · train 2,800 · validation 800 · test 400

## Docling settings for cheque accuracy

| Option | Value | Reason |
|---|---|---|
| `do_ocr` | `True` | Cheques are scanned images |
| `do_table_structure` | `False` | No tables — skip for speed |
| `images_scale` | `2.0` | 2× up-scale for finer character detail |
| OCR backend | `EasyOcrOptions(lang=['en'])` | Better on Indian bank mixed fonts |
| `confidence_threshold` | `0.3` | Retains low-confidence tokens for context |

## File structure

```
cheque-parsing/
├── README.md
├── requirements.txt
├── cheque_feast_demo.ipynb       ← Main demo notebook (start here)
├── feature_repo/
│   ├── feature_store.yaml        ← offline_store: ray + batch_engine: ray.engine
│   ├── cheque_features.py        ← Entity + RaySource + BatchFeatureView + RayTransformation
│   └── data/                     ← Created at runtime (registry + online store only)
│       ├── registry.db
│       └── online_store.db
└── scripts/
    └── evaluate_accuracy.py      ← CLI accuracy evaluation against HuggingFace ground truth
```

## Quick start

### 1  Install dependencies

```bash
pip install -r requirements.txt
```

### 2  Run the notebook

```bash
jupyter lab cheque_feast_demo.ipynb
```

### Or run as scripts

```bash
# Step 1 – register feature definitions
#   RaySource descriptor is registered; no data is loaded yet.
cd feature_repo
feast apply

# Step 2 – materialize
#   RayOfflineStore calls ray.data.from_huggingface() here.
#   RayComputeEngine runs Docling OCR and CLIP inference in parallel.
feast materialize-incremental $(date -u +"%Y-%m-%dT%H:%M:%S")
cd ..

# Step 3 – query
python -c "
from feast import FeatureStore
store = FeatureStore('feature_repo/')
print(store.get_online_features(
    features=[
        'cheque_features:payee_name',
        'cheque_features:amt_in_figures',
        'cheque_embeddings:image_embedding',
    ],
    entity_rows=[{'cheque_id': 0}],
).to_df())
"

# Step 4 – evaluate accuracy against ground truth
python scripts/evaluate_accuracy.py --split test --num-samples 200
```

## Feature store schema

```
Entity:    cheque_id (int64)

BatchFeatureView: cheque_features      (source: cheque_hf_source / RaySource)
  Transformation: _DoclingOCRWorker    (RayTransformation via RayComputeEngine)
  ├── amt_in_words          String
  ├── amt_in_figures        String
  ├── payee_name            String
  ├── bank_name             String
  ├── cheque_date           String
  ├── raw_text              String
  ├── extraction_confidence Float32
  └── docling_pipeline      String

BatchFeatureView: cheque_embeddings    (source: cheque_hf_source / RaySource)
  Transformation: _ChequeImageEmbedder (RayTransformation via RayComputeEngine)
  ├── image_embedding       Array(Float32)   ← 512-dim CLIP ViT-B/32
  └── embedding_model       String
```

## Expected accuracy

On the test split (400 cheques), typical results with EasyOCR + 2× up-scale:

| Field | Exact match | Char accuracy |
|---|---|---|
| `bank_name` | ~90% | ~95% |
| `cheque_date` | ~85% | ~90% |
| `amt_in_figures` | ~75% | ~85% |
| `payee_name` | ~50% | ~65% |
| `amt_in_words` | ~40% | ~60% |

## Running on Red Hat OpenShift AI (RHOAI)

1. Create a Workbench with the **Standard Data Science** notebook image.
2. Clone this repository and open `cheque_feast_demo.ipynb`.
3. Set `ray_address: "ray://kuberay-head-svc:10001"` in both `offline_store`
   and `batch_engine` blocks in `feature_store.yaml` to use a KubeRay cluster.
4. Replace SQLite with Redis for multi-replica online serving (`feast[redis]`).
5. For GPU embedding: add `num_gpus=1` to `map_batches` in `_ChequeImageEmbedder`
   and increase `batch_size` to 64+.
