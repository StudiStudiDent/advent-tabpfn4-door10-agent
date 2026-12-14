"""
TabPFN MCP client — calls TabPFN via the official MCP server at api.priorlabs.ai.

Activated when USE_TABPFN_MCP=1 is set. Auth via PRIORLABS_API_KEY (or TABPFN_TOKEN).

Startup flow:
  1. Upload crop_yield_train.csv → store train_dataset_id (cached for session)
  2. Upload 20% test split → compute held-out accuracy
  3. Run permutation importance (8 MCP calls, same train_dataset_id → KV-cache hit)

Per-prediction flow:
  4. Upload 1-row test CSV → new test_dataset_id
  5. fit_and_predict_from_dataset (train_dataset_id reuse → fast KV-cache hit)
  6. Return probabilities aligned to sorted class labels

The MCP server is stateless per HTTP session; datasets are stored server-side by ID.
KV-cache: TabPFN reuses its in-context key-value state when train_dataset_id is
the same across calls, so only the first fit is expensive.
"""

import asyncio
import concurrent.futures
import json
import os
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MCP_URL = "https://api.priorlabs.ai/mcp/server"
DATA_PATH = Path(__file__).parent.parent / "data" / "crop_yield.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

_train_dataset_id: str | None = None
_classes: list[str] = []


# ---------------------------------------------------------------------------
# Async helpers
# ---------------------------------------------------------------------------

def _token() -> str:
    t = os.environ.get("PRIORLABS_API_KEY", os.environ.get("TABPFN_TOKEN", "")).strip()
    if not t:
        raise EnvironmentError(
            "PRIORLABS_API_KEY (or TABPFN_TOKEN) must be set to use TabPFN MCP."
        )
    return t


def _run_async(coro):
    """Run an async coroutine from sync code, even inside an existing event loop."""
    try:
        asyncio.get_running_loop()
        # Already inside a loop (e.g. Jupyter) — run in a new thread
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


async def _upload_async(csv_bytes: bytes, filename: str) -> str:
    """MCP upload_dataset + PUT to presigned URL. Returns dataset_id."""
    from mcp.client.streamable_http import streamable_http_client
    from mcp import ClientSession

    token = _token()
    async with streamable_http_client(
        MCP_URL,
        headers={"Authorization": f"Bearer {token}"},
    ) as (read, write, _):
        async with ClientSession(read, write) as sess:
            await sess.initialize()
            result = await sess.call_tool("upload_dataset", {"filename": filename})

    data = json.loads(result.content[0].text)
    upload_url: str = data["upload_url"]
    dataset_id: str = data["dataset_id"]

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.put(upload_url, content=csv_bytes)
        resp.raise_for_status()

    return dataset_id


async def _fit_predict_async(train_id: str, test_id: str) -> list[list[float]]:
    """Call fit_and_predict_from_dataset. Returns list of probability vectors."""
    from mcp.client.streamable_http import streamable_http_client
    from mcp import ClientSession

    token = _token()
    async with streamable_http_client(
        MCP_URL,
        headers={"Authorization": f"Bearer {token}"},
    ) as (read, write, _):
        async with ClientSession(read, write) as sess:
            await sess.initialize()
            result = await sess.call_tool(
                "fit_and_predict_from_dataset",
                {
                    "train_dataset_id": train_id,
                    "test_dataset_id": test_id,
                    "target_column": TARGET,
                    "task_type": "classification",
                    "output_type": "probas",
                },
            )

    return json.loads(result.content[0].text)


# ---------------------------------------------------------------------------
# Public API — sync wrappers
# ---------------------------------------------------------------------------

def _csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def _predict_batch(X: np.ndarray, train_id: str, classes: list[str]) -> list[str]:
    """Upload X as test CSV, call fit_and_predict, return predicted class per row."""
    df = pd.DataFrame(X, columns=FEATURES)
    test_id = _run_async(_upload_async(_csv_bytes(df), "batch.csv"))
    probas = _run_async(_fit_predict_async(train_id, test_id))
    return [classes[int(np.argmax(p))] for p in probas]


def startup() -> tuple[float, list[str], list[dict]]:
    """
    Upload training split via MCP and compute accuracy + feature importances.
    Returns (test_accuracy, classes, feature_importances).

    Uses KV-cache: after the first fit_and_predict with this train_dataset_id,
    subsequent calls with the same ID skip the KV-build step on the server.
    """
    global _train_dataset_id, _classes

    df = pd.read_csv(DATA_PATH)
    classes = sorted(df[TARGET].unique().tolist())
    _classes = classes

    X, y = df[FEATURES].values, df[TARGET].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Upload train (cached for entire session) ---
    df_train = pd.DataFrame(X_train, columns=FEATURES)
    df_train[TARGET] = y_train
    _train_dataset_id = _run_async(_upload_async(_csv_bytes(df_train), "train.csv"))

    # --- Test accuracy (single fit_and_predict, cold cache) ---
    df_test_feat = pd.DataFrame(X_test, columns=FEATURES)
    test_id = _run_async(_upload_async(_csv_bytes(df_test_feat), "test.csv"))
    test_probas = _run_async(_fit_predict_async(_train_dataset_id, test_id))
    test_preds = [classes[int(np.argmax(p))] for p in test_probas]
    accuracy = float(np.mean(np.array(test_preds) == y_test))

    # --- Permutation importance (50-row sample, 7 shuffles, warm KV-cache) ---
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_test), size=min(50, len(X_test)), replace=False)
    X_s, y_s = X_test[idx], y_test[idx]

    baseline_preds = _predict_batch(X_s, _train_dataset_id, classes)
    baseline_acc = float(np.mean(np.array(baseline_preds) == y_s))

    importances: list[dict] = []
    for i, feat in enumerate(FEATURES):
        X_shuf = X_s.copy()
        X_shuf[:, i] = rng.permutation(X_shuf[:, i])
        shuf_preds = _predict_batch(X_shuf, _train_dataset_id, classes)
        shuf_acc = float(np.mean(np.array(shuf_preds) == y_s))
        importances.append({"feature": feat, "importance": round(baseline_acc - shuf_acc, 4)})

    importances.sort(key=lambda x: x["importance"], reverse=True)
    return accuracy, classes, importances


def predict(features: dict) -> list[float]:
    """
    Predict class probabilities for one row via MCP.
    Returns probability list aligned to sorted class labels (_classes).
    Requires startup() to have been called first (needs _train_dataset_id).
    """
    if _train_dataset_id is None:
        raise RuntimeError("Call startup() before predict().")

    df = pd.DataFrame([{f: features[f] for f in FEATURES}])
    test_id = _run_async(_upload_async(_csv_bytes(df), "predict.csv"))
    probas = _run_async(_fit_predict_async(_train_dataset_id, test_id))
    return probas[0]
