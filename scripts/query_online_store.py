#!/usr/bin/env python3
"""
Query the cheque-parsing Feast online store.

Subcommands
───────────
  list          Show how many cheques are in each feature view.
  lookup        Retrieve OCR + embedding features for one cheque by index.
  search        Find the N most similar cheques to a query cheque via CLIP embeddings.
  text-search   Semantic search: find cheques matching a free-text description via CLIP.
  filter        Filter cheques by OCR fields (payee, bank, amount, date).
  sample        Pretty-print OCR results for a random sample of cheques.

Usage (from the cheque-parsing root)
──────────────────────────────────────
  python scripts/query_online_store.py list
  python scripts/query_online_store.py lookup --index 42
  python scripts/query_online_store.py search --index 7 --top-k 5
  python scripts/query_online_store.py text-search --query "HDFC bank five thousand" --top-k 5
  python scripts/query_online_store.py filter --bank "HDFC" --top-k 10
  python scripts/query_online_store.py filter --payee "John" --amount "5000"
  python scripts/query_online_store.py sample --n 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
REPO_PATH = ROOT / "feature_repo"
# Both the project root and feature_repo must be on the path:
# - ROOT: so `scripts` package imports work
# - REPO_PATH: so dill can re-import cheque_features when the registry
#   deserializes the RayTransformation UDFs via get_online_features()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO_PATH))


# ── helpers ──────────────────────────────────────────────────────────────────

def _image_bytes(row: dict) -> bytes:
    """Extract raw image bytes from a HuggingFace Image column.

    HuggingFace datasets auto-decode Image columns into PIL.Image objects by
    default.  We disable that via cast_column(decode=False) so the column
    arrives as the same {'bytes': ..., 'path': ...} struct that
    ray.data.from_huggingface() exposes to the transformation workers.
    Without this, JPEG re-encoding from PIL changes the bytes and the
    SHA-256-based cheque_id would differ from what was stored at materialise time.
    """
    img = row["image"]
    if isinstance(img, dict):
        return img["bytes"]
    # Should not reach here after cast_column(decode=False), but keep as fallback
    import io
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _cheque_id(raw_bytes: bytes) -> int:
    """Stable SHA-256-based entity ID (matches the transformation UDFs)."""
    return int.from_bytes(hashlib.sha256(raw_bytes).digest()[:4], "big") & 0x7FFFFFFF


def _load_dataset(split: str = "train"):
    """Load dataset with image decoding disabled so bytes match the materialize worker."""
    import datasets as _ds
    ds = _ds.load_dataset("shivalikasingh/cheques_sample_data", split=split)
    # Disable auto-decode: keep Image column as {'bytes': ..., 'path': ...}
    return ds.cast_column("image", _ds.Image(decode=False))


def _parse_gt(gt_json: str) -> dict:
    """Parse the HuggingFace ground_truth JSON into a flat field dict."""
    try:
        obj = json.loads(gt_json)
        flat: dict = {}
        for item in obj.get("gt_parse", {}).get("cheque_details", []):
            flat.update(item)
        return flat
    except Exception:
        return {}


def _online_features(cheque_ids: list[int]) -> dict[int, dict]:
    """
    Read OCR + embedding features directly from SQLite for the given cheque_ids.

    Reads the store directly to avoid dill-deserialising the RayTransformation
    UDFs (which would require the cheque_features module to be importable under
    its original module path inside the dill pickle).
    """
    from feast.protos.feast.types.Value_pb2 import Value
    from feast.infra.key_encoding_utils import deserialize_entity_key

    db = REPO_PATH / "data" / "online_store.db"
    conn = __import__("sqlite3").connect(db)
    target_ids = set(cheque_ids)

    result: dict[int, dict] = {cid: {} for cid in cheque_ids}
    for tbl in ("cheque_parsing_cheque_features", "cheque_parsing_cheque_embeddings"):
        rows = conn.execute(f"SELECT entity_key, feature_name, value FROM '{tbl}'").fetchall()
        for ek_bytes, fname, val_bytes in rows:
            try:
                ek = deserialize_entity_key(ek_bytes, 3)
                cid = ek.entity_values[0].int64_val
            except Exception:
                continue
            if cid not in target_ids:
                continue
            v = Value()
            v.ParseFromString(val_bytes)
            vtype = v.WhichOneof("val")
            if vtype == "string_val":
                result[cid][fname] = v.string_val
            elif vtype == "float_val":
                result[cid][fname] = round(v.float_val, 4)
            elif vtype == "float_list_val":
                result[cid][fname] = list(v.float_list_val.val)
    conn.close()
    return result


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ── subcommands ───────────────────────────────────────────────────────────────

def cmd_list(_args):
    """Print row counts for each online store table."""
    import sqlite3
    db = REPO_PATH / "data" / "online_store.db"
    if not db.exists():
        sys.exit(f"[ERROR] Online store not found: {db}\nRun `feast materialize` first.")
    conn = sqlite3.connect(db)
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    print("\nOnline store contents")
    print("─" * 40)
    for (tbl,) in tables:
        # Each row is (entity_key, feature_name, value) — entity_keys are unique per feature
        n_entities = conn.execute(
            f"SELECT COUNT(DISTINCT entity_key) FROM '{tbl}'"
        ).fetchone()[0]
        n_rows = conn.execute(f"SELECT COUNT(*) FROM '{tbl}'").fetchone()[0]
        view = tbl.replace("cheque_parsing_", "")
        print(f"  {view:<30}  {n_entities:>5} cheques   ({n_rows} rows)")
    conn.close()
    print()


def cmd_lookup(args):
    """Fetch and print features for one cheque by its dataset index."""
    index: int = args.index
    split: str = args.split

    print(f"\nLoading cheque index={index} from split='{split}' …")
    ds = _load_dataset(split)
    if index >= len(ds):
        sys.exit(f"[ERROR] index {index} out of range (dataset has {len(ds)} rows).")

    row = ds[index]
    raw = _image_bytes(row)
    cid = _cheque_id(raw)
    gt = _parse_gt(row["ground_truth"])

    print(f"cheque_id (SHA-256): {cid}")
    print(f"\nGround truth:")
    for k, v in gt.items():
        print(f"  {k:<20} {v}")

    feat = _online_features([cid]).get(cid, {})

    def _get(name: str):
        return feat.get(name)

    emb = _get("image_embedding")

    print(f"\nOCR features (Docling + EasyOCR via MPS):")
    print(f"  {'payee_name':<22} {_get('payee_name') or '(empty)'}")
    print(f"  {'bank_name':<22} {_get('bank_name') or '(empty)'}")
    print(f"  {'amt_in_figures':<22} {_get('amt_in_figures') or '(empty)'}")
    print(f"  {'amt_in_words':<22} {_get('amt_in_words') or '(empty)'}")
    print(f"  {'cheque_date':<22} {_get('cheque_date') or '(empty)'}")
    print(f"  {'extraction_confidence':<22} {_get('extraction_confidence')}")
    print(f"  {'docling_pipeline':<22} {_get('docling_pipeline')}")

    print(f"\nCLIP embedding ({_get('embedding_model')}):")
    if emb:
        print(f"  dim={len(emb)}, first 8 dims: {[round(x, 4) for x in emb[:8]]}")
    else:
        print("  (not found — run cheque_embeddings materialization)")

    if args.show_text and _get("raw_text"):
        print(f"\nRaw OCR text:\n{'─'*60}")
        print(_get("raw_text"))
        print("─" * 60)


def cmd_search(args):
    """Find the top-k most visually similar cheques using CLIP embeddings."""
    index: int = args.index
    top_k: int = args.top_k
    split: str = args.split

    print(f"\nLoading query cheque index={index} from split='{split}' …")
    ds = _load_dataset(split)
    if index >= len(ds):
        sys.exit(f"[ERROR] index {index} out of range.")

    query_row = ds[index]
    query_id = _cheque_id(_image_bytes(query_row))

    import sqlite3
    db = REPO_PATH / "data" / "online_store.db"
    conn = sqlite3.connect(db)

    # Load ALL embeddings from the online store
    from feast.protos.feast.types.Value_pb2 import Value
    from feast.infra.key_encoding_utils import deserialize_entity_key

    rows = conn.execute(
        "SELECT entity_key, value FROM cheque_parsing_cheque_embeddings "
        "WHERE feature_name='image_embedding'"
    ).fetchall()
    conn.close()

    if not rows:
        sys.exit("[ERROR] No embeddings found. Run `feast materialize` for cheque_embeddings.")

    # Decode embeddings
    all_embeddings: list[tuple[int, list[float]]] = []
    for ek_bytes, val_bytes in rows:
        try:
            ek = deserialize_entity_key(ek_bytes, 3)
            stored_id = ek.entity_values[0].int64_val
        except Exception:
            continue

        v = Value()
        v.ParseFromString(val_bytes)
        if v.WhichOneof("val") == "float_list_val":
            all_embeddings.append((stored_id, list(v.float_list_val.val)))

    if not all_embeddings:
        sys.exit("[ERROR] Could not decode any embeddings from the store.")

    print(f"Loaded {len(all_embeddings)} embeddings from online store.")

    # Get query embedding — reuse the already-loaded all_embeddings list
    query_emb = next((emb for sid, emb in all_embeddings if sid == query_id), None)
    if query_emb is None:
        sys.exit(f"[ERROR] cheque_id={query_id} not found in online store.")

    # Rank by cosine similarity (embeddings are already L2-normalised → dot product)
    scored: list[tuple[float, int]] = []
    for stored_id, emb in all_embeddings:
        if stored_id == query_id:
            continue
        score = _cosine_similarity(query_emb, emb)
        scored.append((score, stored_id))

    scored.sort(reverse=True)
    top = scored[:top_k]

    gt_query = _parse_gt(query_row["ground_truth"])
    print(f"\nQuery cheque #{index}  (cheque_id={query_id})")
    print(f"  bank: {gt_query.get('bank_name', '?')}  "
          f"amount: {gt_query.get('amt_in_figures', '?')}")
    print(f"\nTop-{top_k} most similar cheques:")
    print(f"  {'rank':<5} {'similarity':<12} {'cheque_id'}")
    print("  " + "─" * 35)
    for rank, (score, cid) in enumerate(top, 1):
        print(f"  {rank:<5} {score:.4f}       {cid}")

    # Fetch OCR fields for the results
    result_ids = [cid for _, cid in top]
    if result_ids:
        result_feats = _online_features(result_ids)
        print(f"\n  Extracted fields for top-{top_k}:")
        print(f"  {'rank':<5} {'bank':<22} {'amount':<12} {'payee'}")
        print("  " + "─" * 60)
        for rank, cid in enumerate(result_ids, 1):
            f = result_feats.get(cid, {})
            print(f"  {rank:<5} {(f.get('bank_name') or '?'):<22} "
                  f"{(f.get('amt_in_figures') or '?'):<12} "
                  f"{f.get('payee_name') or '?'}")


def cmd_sample(args):
    """Print OCR results for a random sample of materialized cheques."""
    import sqlite3
    from feast.protos.feast.types.Value_pb2 import Value

    db = REPO_PATH / "data" / "online_store.db"
    conn = sqlite3.connect(db)
    n: int = args.n

    rows = conn.execute(
        "SELECT entity_key, feature_name, value FROM cheque_parsing_cheque_features"
    ).fetchall()
    conn.close()

    from collections import defaultdict
    from feast.infra.key_encoding_utils import deserialize_entity_key

    by_entity: dict[int, dict] = defaultdict(dict)
    for ek_bytes, fname, val_bytes in rows:
        try:
            ek = deserialize_entity_key(ek_bytes, 3)
            cid = ek.entity_values[0].int64_val
        except Exception:
            continue
        v = Value()
        v.ParseFromString(val_bytes)
        vtype = v.WhichOneof("val")
        if vtype == "string_val":
            by_entity[cid][fname] = v.string_val
        elif vtype == "float_val":
            by_entity[cid][fname] = round(v.float_val, 2)

    import random
    sample_ids = random.sample(list(by_entity.keys()), min(n, len(by_entity)))

    print(f"\nRandom sample of {len(sample_ids)} cheques from online store")
    print("═" * 70)
    for i, cid in enumerate(sample_ids, 1):
        f = by_entity[cid]
        conf = f.get("extraction_confidence", 0.0)
        bar = "█" * int(conf * 10) + "░" * (10 - int(conf * 10))
        print(f"\n[{i}/{len(sample_ids)}] cheque_id={cid}  confidence={conf:.0%}  {bar}")
        print(f"  {'Payee':<18} {f.get('payee_name') or '—'}")
        print(f"  {'Bank':<18} {f.get('bank_name') or '—'}")
        print(f"  {'Amount (figures)':<18} {f.get('amt_in_figures') or '—'}")
        print(f"  {'Amount (words)':<18} {f.get('amt_in_words') or '—'}")
        print(f"  {'Date':<18} {f.get('cheque_date') or '—'}")
    print("\n" + "═" * 70)
    total = len(by_entity)
    filled = sum(
        1 for f in by_entity.values()
        if f.get("extraction_confidence", 0) >= 0.4
    )
    print(f"\nStore summary: {total} cheques materialised, "
          f"{filled} ({filled*100//total if total else 0}%) with ≥40% field extraction\n")


# ── text-search helpers ───────────────────────────────────────────────────────

_CLIP_MODEL_ID = "openai/clip-vit-base-patch32"


def _encode_text_query(query: str) -> list[float]:
    """
    Encode a free-text query with the CLIP text encoder.

    Returns a 512-dim L2-normalised vector in the same embedding space as
    the stored CLIP image embeddings, enabling cosine-similarity ranking.
    """
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cpu"  # text encoding is fast on CPU; avoids MPS contention
    processor = CLIPProcessor.from_pretrained(_CLIP_MODEL_ID)
    model = CLIPModel.from_pretrained(_CLIP_MODEL_ID).to(device)
    model.eval()

    inputs = processor(text=[query], return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        feat = model.get_text_features(**inputs)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.squeeze().cpu().tolist()


def _load_all_embeddings() -> list[tuple[int, list[float]]]:
    """Load every (cheque_id, image_embedding) pair from SQLite."""
    import sqlite3
    from feast.protos.feast.types.Value_pb2 import Value
    from feast.infra.key_encoding_utils import deserialize_entity_key

    db = REPO_PATH / "data" / "online_store.db"
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT entity_key, value FROM cheque_parsing_cheque_embeddings "
        "WHERE feature_name='image_embedding'"
    ).fetchall()
    conn.close()

    result: list[tuple[int, list[float]]] = []
    for ek_bytes, val_bytes in rows:
        try:
            ek = deserialize_entity_key(ek_bytes, 3)
            cid = ek.entity_values[0].int64_val
        except Exception:
            continue
        v = Value()
        v.ParseFromString(val_bytes)
        if v.WhichOneof("val") == "float_list_val":
            result.append((cid, list(v.float_list_val.val)))
    return result


def _load_all_ocr_features() -> dict[int, dict]:
    """Load every cheque's OCR feature fields from SQLite."""
    import sqlite3
    from collections import defaultdict
    from feast.protos.feast.types.Value_pb2 import Value
    from feast.infra.key_encoding_utils import deserialize_entity_key

    db = REPO_PATH / "data" / "online_store.db"
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT entity_key, feature_name, value FROM cheque_parsing_cheque_features"
    ).fetchall()
    conn.close()

    by_entity: dict[int, dict] = defaultdict(dict)
    for ek_bytes, fname, val_bytes in rows:
        try:
            ek = deserialize_entity_key(ek_bytes, 3)
            cid = ek.entity_values[0].int64_val
        except Exception:
            continue
        v = Value()
        v.ParseFromString(val_bytes)
        vtype = v.WhichOneof("val")
        if vtype == "string_val":
            by_entity[cid][fname] = v.string_val
        elif vtype == "float_val":
            by_entity[cid][fname] = round(v.float_val, 4)
    return dict(by_entity)


def _print_results_table(
    ranked: list[tuple[float, int]],
    ocr: dict[int, dict],
    score_label: str = "score",
) -> None:
    """Print a formatted results table shared by text-search and filter."""
    print(f"\n  {'#':<4} {score_label:<10} {'bank':<22} {'amount':<12} {'payee':<24} cheque_id")
    print("  " + "─" * 82)
    for rank, (score, cid) in enumerate(ranked, 1):
        f = ocr.get(cid, {})
        score_str = f"{score:.4f}" if isinstance(score, float) else str(score)
        print(
            f"  {rank:<4} {score_str:<10} "
            f"{(f.get('bank_name') or '—'):<22} "
            f"{(f.get('amt_in_figures') or '—'):<12} "
            f"{(f.get('payee_name') or '—'):<24} "
            f"{cid}"
        )


# ── new subcommands ───────────────────────────────────────────────────────────

def cmd_text_search(args):
    """
    Semantic text-to-image search using CLIP.

    Encodes the query string with the CLIP text encoder (same model used to
    produce the stored image embeddings), then ranks all 2 800 cheques by
    cosine similarity.  No image decoding required at query time.
    """
    query: str = args.query
    top_k: int = args.top_k

    print(f"\nEncoding query: \"{query}\" …")
    query_emb = _encode_text_query(query)
    print(f"  Query vector: dim={len(query_emb)}, norm≈{sum(x*x for x in query_emb)**0.5:.4f}")

    print("Loading image embeddings from online store …")
    all_embs = _load_all_embeddings()
    if not all_embs:
        sys.exit("[ERROR] No embeddings found. Run `feast materialize` first.")
    print(f"  Loaded {len(all_embs)} cheque embeddings.")

    # Rank by cosine similarity (embeddings are L2-normalised → dot product suffices)
    scored = sorted(
        ((_cosine_similarity(query_emb, emb), cid) for cid, emb in all_embs),
        reverse=True,
    )
    top = scored[:top_k]

    print(f"\nTop-{top_k} cheques for query: \"{query}\"")
    ocr = _load_all_ocr_features()
    _print_results_table(top, ocr, score_label="similarity")

    if args.show_text:
        print(f"\nRaw OCR text for top-{top_k} results:")
        for rank, (_, cid) in enumerate(top, 1):
            txt = ocr.get(cid, {}).get("raw_text", "(empty)")
            print(f"\n  [{rank}] cheque_id={cid}")
            print(f"  {'─'*60}")
            for line in (txt or "").splitlines():
                print(f"  {line}")
    print()


def cmd_filter(args):
    """
    Filter cheques by OCR field values (fast, no model needed).

    All supplied filters are applied as case-insensitive substring matches.
    Confidence threshold can also be applied.  Results are sorted by
    extraction_confidence descending.
    """
    payee:      str | None = args.payee
    bank:       str | None = args.bank
    amount:     str | None = args.amount
    date:       str | None = args.date
    min_conf:   float      = args.min_confidence
    top_k:      int        = args.top_k

    if not any([payee, bank, amount, date, min_conf > 0]):
        sys.exit("[ERROR] Provide at least one of: --payee, --bank, --amount, --date, --min-confidence")

    print("\nLoading OCR features from online store …")
    ocr = _load_all_ocr_features()
    print(f"  Loaded {len(ocr)} cheques.")

    def _matches(f: dict) -> bool:
        if payee and payee.lower() not in (f.get("payee_name") or "").lower():
            return False
        if bank and bank.lower() not in (f.get("bank_name") or "").lower():
            return False
        if amount and amount not in (f.get("amt_in_figures") or ""):
            return False
        if date and date not in (f.get("cheque_date") or ""):
            return False
        if f.get("extraction_confidence", 0.0) < min_conf:
            return False
        return True

    matched = [
        (f.get("extraction_confidence", 0.0), cid)
        for cid, f in ocr.items()
        if _matches(f)
    ]
    matched.sort(reverse=True)

    filters_desc = "  ".join(filter(None, [
        f"payee~'{payee}'" if payee else None,
        f"bank~'{bank}'" if bank else None,
        f"amount~'{amount}'" if amount else None,
        f"date~'{date}'" if date else None,
        f"confidence≥{min_conf:.0%}" if min_conf > 0 else None,
    ]))
    print(f"\nFilter: {filters_desc}")
    print(f"Matched {len(matched)} cheques (showing top {min(top_k, len(matched))}).")

    _print_results_table(matched[:top_k], ocr, score_label="confidence")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Query the cheque-parsing Feast online store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # list
    sub.add_parser("list", help="Show row counts per feature view.")

    # lookup
    p_lookup = sub.add_parser("lookup", help="Fetch features for a single cheque.")
    p_lookup.add_argument("--index", type=int, default=0,
                          help="Dataset row index (default: 0).")
    p_lookup.add_argument("--split", default="train",
                          help="HuggingFace split (default: train).")
    p_lookup.add_argument("--show-text", action="store_true",
                          help="Also print the full raw OCR text.")

    # search
    p_search = sub.add_parser("search",
                               help="Nearest-neighbour search via CLIP embeddings.")
    p_search.add_argument("--index", type=int, default=0,
                          help="Dataset row index to use as query.")
    p_search.add_argument("--top-k", type=int, default=5,
                          help="Number of results (default: 5).")
    p_search.add_argument("--split", default="train",
                          help="HuggingFace split for the query image.")

    # text-search
    p_tsearch = sub.add_parser(
        "text-search",
        help="Semantic search: rank cheques by similarity to a text description.",
    )
    p_tsearch.add_argument(
        "--query", required=True,
        help='Free-text description, e.g. "HDFC bank five thousand rupees".',
    )
    p_tsearch.add_argument("--top-k", type=int, default=5,
                           help="Number of results (default: 5).")
    p_tsearch.add_argument("--show-text", action="store_true",
                           help="Also print raw OCR text for each result.")

    # filter
    p_filter = sub.add_parser(
        "filter",
        help="Filter cheques by OCR field values (no model needed).",
    )
    p_filter.add_argument("--payee",  default=None,
                          help="Substring match on payee_name (case-insensitive).")
    p_filter.add_argument("--bank",   default=None,
                          help="Substring match on bank_name (case-insensitive).")
    p_filter.add_argument("--amount", default=None,
                          help="Substring match on amt_in_figures.")
    p_filter.add_argument("--date",   default=None,
                          help="Substring match on cheque_date.")
    p_filter.add_argument("--min-confidence", type=float, default=0.0,
                          help="Minimum extraction_confidence threshold (0–1, default: 0).")
    p_filter.add_argument("--top-k", type=int, default=20,
                          help="Max results to show (default: 20).")

    # sample
    p_sample = sub.add_parser("sample",
                               help="Print OCR results for a random sample.")
    p_sample.add_argument("--n", type=int, default=10,
                          help="Number of random cheques to show (default: 10).")

    args = parser.parse_args()
    dispatch = {
        "list": cmd_list,
        "lookup": cmd_lookup,
        "search": cmd_search,
        "text-search": cmd_text_search,
        "filter": cmd_filter,
        "sample": cmd_sample,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
