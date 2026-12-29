# TFM vs GBM benchmark: raw vs engineered features, 4 Kaggle competitions.
# Run in a Kaggle notebook (GPU T4x2, internet on) with these 4 competitions
# added as data: house-prices-advanced-regression-techniques, GiveMeSomeCredit,
# santander-customer-transaction-prediction, porto-seguro-safe-driver-prediction.

import os, sys, time, warnings, traceback, subprocess, gc, contextlib, itertools, queue
import multiprocessing as mp
warnings.filterwarnings("ignore")

# ---- deps ----

def pip_install(spec, timeout=300):
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec],
                        check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[WARN] pip install of '{spec}' timed out after {timeout}s")

for pkg, import_name in [("tabpfn", "tabpfn"), ("tabicl", "tabicl"), ("lightgbm", "lightgbm")]:
    try:
        __import__(import_name)
    except ImportError:
        print(f"Installing {pkg} ...")
        pip_install(pkg)

# TabFM: known flax/jax version mismatch on Kaggle, fails every time, don't retry
TABFM_AVAILABLE = False
if sys.version_info >= (3, 11):
    import importlib
    try:
        importlib.import_module("tabfm")
        TABFM_AVAILABLE = True
    except Exception as e:
        print(f"[WARN] tabfm import failed ({type(e).__name__}: {e}), skipping")
else:
    print("[WARN] Python <3.11, TabFM needs 3.11+, skipping")

print(f"TabFM available: {TABFM_AVAILABLE}")

# TabPFN license token via Kaggle Secrets (Add-ons -> Secrets -> TABPFN_TOKEN)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["TABPFN_TOKEN"] = UserSecretsClient().get_secret("TABPFN_TOKEN")
    print("[INFO] TABPFN_TOKEN loaded from Kaggle Secrets")
except Exception:
    print("[INFO] No TABPFN_TOKEN secret found, TabPFN may fail license check")

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, mean_squared_error
import lightgbm as lgb


def is_categorical_col(series):
    # dtype == "object" isn't reliable across pandas versions, use this instead
    return not pd.api.types.is_numeric_dtype(series)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
GPU_DEVICES = [f"cuda:{i}" for i in range(N_GPUS)] if N_GPUS >= 1 else ["cpu"]
print(f"Device: {DEVICE}, GPUs: {N_GPUS}")


def autocast_ctx(device):
    if str(device).startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


PREDICT_CHUNK_SIZE = 4000  # avoid OOM on large test folds
ERROR_LOG_DIR = "/kaggle/working/error_logs"


def predict_in_chunks(predict_fn, X, chunk_size=PREDICT_CHUNK_SIZE):
    if len(X) <= chunk_size:
        return predict_fn(X)
    parts = []
    for start in range(0, len(X), chunk_size):
        parts.append(predict_fn(X.iloc[start:start + chunk_size]))
    return np.concatenate(parts, axis=0)


def free_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---- dataset config ----
# max_ctx caps rows given as TFM context per fold; wider datasets get smaller caps

DATASETS = [
    {
        "name": "house_prices",
        "dir_keywords": ["house", "prices"],
        "file_candidates": ["train.csv"],
        "target": "SalePrice",
        "drop_cols": ["Id"],
        "task": "regression",
        "metric": "rmse",
        "log_target": True,
        "n_folds": 5,
        "max_ctx_tabpfn": 10_000,
        "max_ctx_tabicl": 10_000,
    },
    {
        "name": "give_me_credit",
        "dir_keywords": ["credit"],
        "file_candidates": ["cs-training.csv", "train.csv"],
        "target": "SeriousDlqin2yrs",
        "drop_cols": ["Unnamed: 0"],
        "task": "classification",
        "metric": "auc",
        "log_target": False,
        "n_folds": 5,
        "max_ctx_tabpfn": 8_000,
        "max_ctx_tabicl": 15_000,
    },
    {
        "name": "santander_transaction",
        "dir_keywords": ["santander"],
        "file_candidates": ["train.csv"],
        "target": "target",
        "drop_cols": ["ID_code"],
        "task": "classification",
        "metric": "auc",
        "log_target": False,
        "n_folds": 3,
        "max_ctx_tabpfn": 6_000,
        "max_ctx_tabicl": 6_000,
    },
    {
        "name": "porto_seguro",
        "dir_keywords": ["porto", "seguro"],
        "file_candidates": ["train.csv"],
        "target": "target",
        "drop_cols": ["id"],
        "task": "classification",
        "metric": "gini",
        "log_target": False,
        "n_folds": 3,
        "max_ctx_tabpfn": 8_000,
        "max_ctx_tabicl": 8_000,
    },
]

MODELS = ["lgbm", "tabpfn", "tabicl"] + (["tabfm"] if TABFM_AVAILABLE else [])
VARIANTS = ["raw", "engineered"]


def resolve_dataset_path(cfg, input_root="/kaggle/input"):
    # Kaggle nests data under competitions/ or notebooks/<user>/<dataset>/, walk
    # the whole tree and match by keyword rather than assume a fixed layout
    if not os.path.isdir(input_root):
        print(f"[WARN] {input_root} not found, is this running on Kaggle?")
        return None

    matches = []
    for dirpath, dirnames, filenames in os.walk(input_root):
        base = os.path.basename(dirpath).lower()
        if not all(kw.lower() in base for kw in cfg["dir_keywords"]):
            continue
        for fname in cfg["file_candidates"]:
            if fname in filenames:
                full_path = os.path.join(dirpath, fname)
                matches.append((f"{os.sep}competitions{os.sep}" in full_path, full_path))

    matches.sort(key=lambda t: t[0], reverse=True)
    for is_comp, path in matches:
        try:
            cols = pd.read_csv(path, nrows=1).columns
        except Exception as e:
            print(f"[WARN] couldn't read {path}: {e}")
            continue
        if cfg["target"] in cols:
            return path
        print(f"[WARN] {path} has no '{cfg['target']}' column, wrong file, skipping")

    available = [os.path.join(dp, f) for dp, _, fs in os.walk(input_root) for f in fs if f.endswith(".csv")]
    print(f"[SKIP] {cfg['name']}: no match for {cfg['dir_keywords']} / {cfg['file_candidates']}")
    print(f"       CSVs visible under {input_root}:")
    for p in available[:30]:
        print(f"         {p}")
    return None


# ---- preprocessing ----

def load_data(path):
    return pd.read_csv(path)


def raw_preprocess(df, cfg):
    df = df.copy()
    y = df[cfg["target"]]
    X = df.drop(columns=[cfg["target"]] + cfg.get("drop_cols", []), errors="ignore")

    cat_cols = [c for c in X.columns if is_categorical_col(X[c])]
    for c in cat_cols:
        X[c] = X[c].astype(str)
    if cat_cols:
        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[cat_cols] = oe.fit_transform(X[cat_cols])
        X[cat_cols] = X[cat_cols].fillna(-1)

    num_cols = [c for c in X.columns if c not in cat_cols]
    if num_cols:
        X[num_cols] = SimpleImputer(strategy="median").fit_transform(X[num_cols])

    return X.astype(float), y


def engineered_preprocess(df, cfg):
    # missing indicators + frequency encoding + log1p of skewed numerics
    X, y = raw_preprocess(df, cfg)
    orig = df.drop(columns=[cfg["target"]] + cfg.get("drop_cols", []), errors="ignore")

    for c in orig.columns:
        if orig[c].isna().any():
            X[f"{c}_was_missing"] = orig[c].isna().astype(int)

    cat_cols = [c for c in orig.columns if is_categorical_col(orig[c])]
    for c in cat_cols:
        freq = orig[c].astype(str).value_counts(normalize=True)
        X[f"{c}_freq"] = orig[c].astype(str).map(freq).fillna(0)

    num_cols = [c for c in orig.columns if c not in cat_cols]
    for c in num_cols:
        col = pd.to_numeric(orig[c], errors="coerce")
        if col.dropna().shape[0] == 0:
            continue
        if col.min(skipna=True) >= 0 and col.skew(skipna=True) > 1:
            X[f"{c}_log1p"] = np.log1p(col.fillna(col.median()))

    return X.astype(float), y


def subsample_context(X, y, max_rows, task, seed=42):
    if len(X) <= max_rows:
        return X, y
    if task == "classification":
        idx, _ = train_test_split(np.arange(len(X)), train_size=max_rows, stratify=y, random_state=seed)
    else:
        idx = np.random.RandomState(seed).choice(len(X), size=max_rows, replace=False)
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def compute_metric(y_true, y_pred, metric):
    if metric == "auc":
        return float(roc_auc_score(y_true, y_pred))
    elif metric == "gini":
        return float(2 * roc_auc_score(y_true, y_pred) - 1)
    elif metric == "rmse":
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
    raise ValueError(f"Unknown metric: {metric}")


# ---- model runners ----

def run_lgbm(Xtr, ytr, Xte, task):
    if task == "classification":
        model = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=63,
                                    class_weight="balanced", verbosity=-1, random_state=42)
        model.fit(Xtr, ytr)
        return model.predict_proba(Xte)[:, 1]
    model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=63,
                               verbosity=-1, random_state=42)
    model.fit(Xtr, ytr)
    return model.predict(Xte)


def run_tabpfn(Xtr, ytr, Xte, task, max_ctx, device=None):
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    device = device or DEVICE
    Xtr_s, ytr_s = subsample_context(Xtr, ytr, max_ctx, task)
    model = None
    try:
        # no autocast here: TabPFN's SVD preprocessing step needs fp32,
        # torch's CUDA QR decomposition has no fp16 kernel
        if task == "classification":
            model = TabPFNClassifier(device=device)
            model.fit(Xtr_s.values, ytr_s.values)
            return predict_in_chunks(lambda X: model.predict_proba(X.values)[:, 1], Xte)
        model = TabPFNRegressor(device=device)
        model.fit(Xtr_s.values, ytr_s.values)
        return predict_in_chunks(lambda X: model.predict(X.values), Xte)
    finally:
        del model
        free_gpu_memory()


def run_tabicl(Xtr, ytr, Xte, task, max_ctx, device=None):
    from tabicl import TabICLClassifier
    device = device or DEVICE
    Xtr_s, ytr_s = subsample_context(Xtr, ytr, max_ctx, task)
    model = None
    try:
        with autocast_ctx(device):
            if task == "classification":
                model = TabICLClassifier(device=device)
                model.fit(Xtr_s.values, ytr_s.values)
                return predict_in_chunks(lambda X: model.predict_proba(X.values)[:, 1], Xte)
            try:
                from tabicl import TabICLRegressor
            except ImportError:
                raise RuntimeError("Installed tabicl version has no regressor")
            model = TabICLRegressor(device=device)
            model.fit(Xtr_s.values, ytr_s.values)
            return predict_in_chunks(lambda X: model.predict(X.values), Xte)
    finally:
        del model
        free_gpu_memory()


def run_tabfm(Xtr, ytr, Xte, task, device=None):
    from tabfm import TabFMClassifier, TabFMRegressor, tabfm_v1_0_0_pytorch as tabfm_v1
    device = device or DEVICE
    model = None
    try:
        with autocast_ctx(device):
            if task == "classification":
                base = tabfm_v1.load(model_type="classification")
                model = TabFMClassifier(model=base)
                model.fit(Xtr.values, ytr.values)
                return predict_in_chunks(lambda X: model.predict_proba(X.values)[:, 1], Xte)
            base = tabfm_v1.load(model_type="regression")
            model = TabFMRegressor(model=base)
            model.fit(Xtr.values, ytr.values)
            return predict_in_chunks(lambda X: model.predict(X.values), Xte)
    finally:
        del model
        free_gpu_memory()


def run_model(model_name, Xtr, ytr, Xte, task, cfg, device=None):
    if model_name == "lgbm":
        return run_lgbm(Xtr, ytr, Xte, task)
    elif model_name == "tabpfn":
        return run_tabpfn(Xtr, ytr, Xte, task, cfg["max_ctx_tabpfn"], device=device)
    elif model_name == "tabicl":
        return run_tabicl(Xtr, ytr, Xte, task, cfg["max_ctx_tabicl"], device=device)
    elif model_name == "tabfm":
        return run_tabfm(Xtr, ytr, Xte, task, device=device)
    raise ValueError(f"Unknown model: {model_name}")


def run_full_model_job(model_name, dataset_name, variant, cfg, X, y_fit, task, fold_indices,
                        device, tabpfn_token=None):
    # top-level function so it can run in a subprocess; token passed explicitly
    # since env var inheritance across processes isn't reliable
    if tabpfn_token:
        os.environ["TABPFN_TOKEN"] = tabpfn_token

    # pin this worker to one GPU, set before any CUDA call
    if isinstance(device, str) and device.startswith("cuda:"):
        os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
        device = "cuda:0"

    fold_scores, fold_times = [], []
    try:
        for fold_i, (tr_idx, te_idx) in enumerate(fold_indices):
            Xtr = X.iloc[tr_idx].reset_index(drop=True)
            Xte = X.iloc[te_idx].reset_index(drop=True)
            ytr = y_fit.iloc[tr_idx].reset_index(drop=True)
            yte = y_fit.iloc[te_idx].reset_index(drop=True)

            t0 = time.time()
            preds = run_model(model_name, Xtr, ytr, Xte, task, cfg, device=device)
            elapsed = time.time() - t0

            if np.isnan(preds).any():
                raise RuntimeError(f"{model_name} produced NaN predictions")

            score = compute_metric(yte, preds, cfg["metric"])
            fold_scores.append(score)
            fold_times.append(elapsed)
            print(f"  [{dataset_name}/{variant}/{model_name} @ {device}] "
                  f"fold {fold_i}: {cfg['metric']}={score:.5f}  ({elapsed:.1f}s)")

        return {
            "dataset": dataset_name,
            "variant": variant,
            "model": model_name,
            "metric": cfg["metric"],
            "score_mean": float(np.mean(fold_scores)),
            "score_std": float(np.std(fold_scores)),
            "time_mean_s": float(np.mean(fold_times)),
            "n_folds": cfg["n_folds"],
        }, None
    except Exception as e:
        extra = ""
        if type(e).__name__ == "TabPFNLicenseError":
            extra = " Check that you've accepted the license at ux.priorlabs.ai, not just generated a key."

        short_msg = f"[ERROR] {dataset_name}/{variant}/{model_name} failed: {type(e).__name__}: {e}{extra}"
        try:
            os.makedirs(ERROR_LOG_DIR, exist_ok=True)
            log_path = os.path.join(ERROR_LOG_DIR, f"{dataset_name}_{variant}_{model_name}.log")
            with open(log_path, "w") as f:
                f.write(short_msg + "\n\n" + traceback.format_exc())
            short_msg += f"  (traceback: {log_path})"
        except Exception:
            pass

        return None, short_msg


def _worker_entry(model_name, dataset_name, variant, cfg, X, y_fit, task, fold_indices,
                   device, tabpfn_token, result_queue):
    result, err = run_full_model_job(model_name, dataset_name, variant, cfg, X, y_fit, task,
                                      fold_indices, device, tabpfn_token)
    result_queue.put((model_name, result, err))


def run_gpu_models_with_timeout(gpu_models, cfg, dataset_name, variant, X, y_fit, task,
                                 fold_indices, gpu_devices, tabpfn_token, timeout_seconds=1800):
    # bare Process (not ProcessPoolExecutor) so a hung worker can be killed
    # individually; fork (not spawn) so this works from a notebook cell
    ctx = mp.get_context("fork")
    result_q = ctx.Queue()
    device_cycle = itertools.cycle(gpu_devices)

    procs = {}
    for model_name in gpu_models:
        device = next(device_cycle)
        p = ctx.Process(target=_worker_entry, args=(model_name, dataset_name, variant, cfg, X,
                                                      y_fit, task, fold_indices, device,
                                                      tabpfn_token, result_q))
        p.start()
        procs[model_name] = (p, time.time() + timeout_seconds)

    collected = {}
    while len(collected) < len(procs):
        try:
            model_name, result, err = result_q.get(timeout=5)
            collected[model_name] = (result, err)
        except queue.Empty:
            pass

        now = time.time()
        for model_name, (p, deadline) in list(procs.items()):
            if model_name in collected:
                continue
            if now > deadline and p.is_alive():
                print(f"[WARN] {dataset_name}/{variant}/{model_name} exceeded {timeout_seconds}s, killing")
                p.terminate()
                p.join(timeout=15)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=15)
                collected[model_name] = (None, f"[ERROR] {dataset_name}/{variant}/{model_name} "
                                                f"timed out after {timeout_seconds}s")

    for p, _ in procs.values():
        if p.is_alive():
            p.join(timeout=10)

    return collected


GPU_JOB_TIMEOUT_SECONDS = 1800

# concurrent dispatch across 2 GPUs hit a repeatable fork/CUDA hang in testing;
# default to sequential, flip to False to retry concurrent
FORCE_SEQUENTIAL = True


# ---- main loop ----

RESULTS = []
ERRORS = []

for cfg in DATASETS:
    resolved_path = resolve_dataset_path(cfg)
    if resolved_path is None:
        ERRORS.append(f"[SKIP] {cfg['name']}: dataset not found")
        continue

    print(f"\n{'='*70}\nDATASET: {cfg['name']}  ({resolved_path})\n{'='*70}")
    df = load_data(resolved_path)

    for variant in VARIANTS:
        prep_fn = raw_preprocess if variant == "raw" else engineered_preprocess
        try:
            X, y = prep_fn(df, cfg)
        except Exception as e:
            msg = f"[ERROR] preprocessing failed for {cfg['name']}/{variant}: {type(e).__name__}: {e}"
            print(msg)
            ERRORS.append(msg)
            continue

        y_fit = np.log1p(y) if (cfg["task"] == "regression" and cfg.get("log_target")) else y

        splitter = (StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=42)
                    if cfg["task"] == "classification"
                    else KFold(n_splits=cfg["n_folds"], shuffle=True, random_state=42))
        split_arg = y if cfg["task"] == "classification" else None
        fold_indices = list(splitter.split(X, split_arg))

        if "lgbm" in MODELS:
            result, err = run_full_model_job("lgbm", cfg["name"], variant, cfg, X, y_fit, cfg["task"],
                                              fold_indices, device="cpu")
            if result:
                RESULTS.append(result)
            else:
                print(err)
                ERRORS.append(err)

        gpu_models = [m for m in MODELS if m != "lgbm"]
        if not gpu_models:
            continue

        if N_GPUS >= 2 and len(gpu_models) >= 2 and not FORCE_SEQUENTIAL:
            collected = run_gpu_models_with_timeout(
                gpu_models, cfg, cfg["name"], variant, X, y_fit, cfg["task"],
                fold_indices, GPU_DEVICES, os.environ.get("TABPFN_TOKEN"),
                timeout_seconds=GPU_JOB_TIMEOUT_SECONDS,
            )
            for model_name, (result, err) in collected.items():
                if result:
                    RESULTS.append(result)
                else:
                    print(err)
                    ERRORS.append(err)
        else:
            for model_name in gpu_models:
                result, err = run_full_model_job(model_name, cfg["name"], variant, cfg, X, y_fit,
                                                  cfg["task"], fold_indices, device=DEVICE,
                                                  tabpfn_token=os.environ.get("TABPFN_TOKEN"))
                if result:
                    RESULTS.append(result)
                else:
                    print(err)
                    ERRORS.append(err)


# ---- results ----

results_df = pd.DataFrame(RESULTS)
results_df.to_csv("/kaggle/working/tfm_vs_gbm_results.csv", index=False)
print("\nSaved results to /kaggle/working/tfm_vs_gbm_results.csv")

print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
if not results_df.empty:
    print(results_df.pivot_table(index=["dataset", "variant"], columns="model", values="score_mean"))

    print(f"\n{'='*70}\nRAW -> ENGINEERED DELTA\n{'='*70}")
    for ds in results_df["dataset"].unique():
        print(f"\n-- {ds} ({results_df[results_df.dataset==ds]['metric'].iloc[0]}) --")
        for model_name in MODELS:
            sub = results_df[(results_df.dataset == ds) & (results_df.model == model_name)]
            raw_row = sub[sub.variant == "raw"]
            eng_row = sub[sub.variant == "engineered"]
            if len(raw_row) and len(eng_row):
                r, e = raw_row["score_mean"].iloc[0], eng_row["score_mean"].iloc[0]
                print(f"  {model_name:8s}: raw={r:.5f}  engineered={e:.5f}  delta={e - r:+.5f}")
            else:
                print(f"  {model_name:8s}: incomplete")
else:
    print("No results produced, see errors below")

print(f"\n{'='*70}\nERRORS ({len(ERRORS)})\n{'='*70}")
for e in ERRORS:
    print(e)

expected_max = len(DATASETS) * len(VARIANTS) * len(MODELS)
print(f"\nResult rows: {len(RESULTS)} / {expected_max} possible")
if not results_df.empty and results_df["score_mean"].isna().any():
    print("[WARNING] NaN scores present, check errors above")
