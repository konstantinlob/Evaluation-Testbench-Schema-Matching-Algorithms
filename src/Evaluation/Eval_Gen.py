import os
import re

import numpy as np
import unicodedata
import pandas as pd

GROUND_TRUTH_FILE_REGEX = r".*\.csv$"
MATCHES_FILE_REGEX = r".*\.csv$"

def strip_bom_and_nonprintable(text: str) -> str:
    if not isinstance(text, str):
        return text
    text = text.replace("\ufeff", "")  # BOM
    text = "".join(ch for ch in text if (unicodedata.category(ch)[0] != "C" or ch in ("\t", "\n", "\r")))
    return text.strip()

def normalize_colname(name: str) -> str:
    if not isinstance(name, str):
        return name
    name = strip_bom_and_nonprintable(name)
    low = re.sub(r"[^A-Za-z0-9]+", "_", name.strip().lower())
    low = re.sub(r"_+", "_", low).strip("_")

    mapping = {
        "source_table_name": "source_table",
        "source_table": "source_table",
        "src_table": "source_table",
        "source_column": "source_column",
        "src_column": "source_column",

        "target_table_name": "target_table",
        "target_table": "target_table",
        "tgt_table": "target_table",
        "target_column": "target_column",
        "tgt_column": "target_column",

        "match": "match",
        "confidence": "confidence",
    }
    return mapping.get(low, low)

def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [normalize_colname(c) for c in df.columns]
    return df

def coerce_to_str(s):
    return s.astype(str).map(strip_bom_and_nonprintable)

def safe_read_csv(path: str) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "latin-1"]:
        try:
            df = pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False)
            return df
        except Exception as e:
            last_err = e
    raise last_err

def list_csvs(root_dir: str, file_regex: str | None) -> list[str]:
    if not os.path.isdir(root_dir):
        return []
    pattern = re.compile(file_regex) if file_regex else None
    paths = []
    for base, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(".csv"):
                full = os.path.join(base, f)
                if pattern is None or pattern.match(f):
                    paths.append(full)
    return sorted(paths)

def infer_algorithm(path: str, root_dir: str) -> str:
    rel = os.path.relpath(path, root_dir)
    parts = rel.replace("\\", "/").split("/")
    if len(parts) >= 2:
        return parts[-2]

    fname = os.path.basename(path)
    return os.path.splitext(fname)[0]


def load_ground_truths(ground_truth_dir: str, file_regex: str | None = GROUND_TRUTH_FILE_REGEX) -> pd.DataFrame:
    paths = list_csvs(ground_truth_dir, file_regex)
    frames = []
    for p in paths:
        raw = safe_read_csv(p)
        raw = clean_columns(raw)

        for col in ["source_table", "source_column", "target_table", "target_column", "match"]:
            if col not in raw.columns:
                raise ValueError(f"[Ground Truth] Missing required column '{col}' in file: {p}\nFound columns: {list(raw.columns)}")

        gt = raw[["source_table", "source_column", "target_table", "target_column", "match"]].copy()
        gt["source_table"] = coerce_to_str(gt["source_table"])
        gt["source_column"] = coerce_to_str(gt["source_column"])
        gt["target_table"] = coerce_to_str(gt["target_table"])
        gt["target_column"] = coerce_to_str(gt["target_column"])

        def to01(x):
            xs = strip_bom_and_nonprintable(str(x)).lower()
            return 1 if xs in ("1", "true", "yes", "y", "t") else 0
        gt["match"] = gt["match"].map(to01).astype(int)

        gt["algorithm"] = infer_algorithm(p, ground_truth_dir)
        frames.append(gt)

    if not frames:
        return pd.DataFrame(columns=["algorithm", "source_table", "source_column", "target_table", "target_column", "match"])

    gt_all = pd.concat(frames, ignore_index=True)
    gt_all = gt_all[["algorithm", "source_table", "source_column", "target_table", "target_column", "match"]]
    return gt_all

def load_matches(matches_dir: str, run_type: str, file_regex: str | None = MATCHES_FILE_REGEX) -> pd.DataFrame:
    assert run_type in ("with_labels", "without_labels"), "run_type must be 'with_labels' or 'without_labels'"
    paths = list_csvs(matches_dir, file_regex)
    frames = []
    for p in paths:
        raw = safe_read_csv(p)
        raw = clean_columns(raw)

        canonical_required = ["source_table", "source_column", "target_table", "target_column", "confidence"]

        missing = [c for c in canonical_required if c not in raw.columns]
        if missing:
            raise ValueError(f"[Matches {run_type}] Missing required columns {missing} in file: {p}\nFound columns: {list(raw.columns)}")

        m = raw[canonical_required].copy()

        for c in ["source_table", "source_column", "target_table", "target_column"]:
            m[c] = coerce_to_str(m[c])

        def to_float(x):
            xs = strip_bom_and_nonprintable(str(x)).replace(",", ".")
            try:
                return float(xs)
            except:
                return float("nan")
        m["confidence"] = m["confidence"].map(to_float)

        m["algorithm"] = infer_algorithm(p, matches_dir)
        m["run_type"] = run_type

        frames.append(m)

    if not frames:
        return pd.DataFrame(columns=[
            "algorithm","run_type","source_table","source_column","target_table","target_column","confidence"
        ])

    m_all = pd.concat(frames, ignore_index=True)
    m_all = m_all[["algorithm","run_type","source_table","source_column","target_table","target_column","confidence"]]
    return m_all


def strip_bom_and_nonprintable(text: str) -> str:
    if not isinstance(text, str):
        return text
    text = text.replace("\ufeff", "")  # BOM
    text = "".join(ch for ch in text if (unicodedata.category(ch)[0] != "C" or ch in ("\t", "\n", "\r")))
    return text.strip()


def norm_str(x: str) -> str:
    """Normalize strings for matching: lowercase, strip, remove BOM/nonprintable."""
    if pd.isna(x):
        return ""
    return strip_bom_and_nonprintable(str(x)).strip().lower()


def build_match_key(source_table: str, source_column: str, target_table: str, target_column: str) -> str:
    return "||".join([
        norm_str(source_table),
        norm_str(source_column),
        norm_str(target_table),
        norm_str(target_column),
    ])


def _prepare_gt(gt_df: pd.DataFrame) -> pd.DataFrame:
    required = ["algorithm", "source_table", "source_column", "target_table", "target_column", "match"]
    missing = [c for c in required if c not in gt_df.columns]
    if missing:
        raise ValueError(f"gt_df is missing required columns: {missing}")

    gt = gt_df.copy()
    for c in ["algorithm", "source_table", "source_column", "target_table", "target_column"]:
        gt[c] = gt[c].astype(str).map(norm_str)
    gt["match"] = gt["match"].map(lambda x: 1 if str(x).strip().lower() in ("1", "true", "yes", "y", "t") else 0).astype(int)

    gt = gt[gt["match"] == 1].copy()

    gt["match_key"] = gt.apply(lambda r: build_match_key(r["source_table"], r["source_column"], r["target_table"], r["target_column"]), axis=1)
    return gt


def _prepare_matches(matches_df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "algorithm", "run_type",
        "source_table", "source_column",
        "target_table", "target_column",
        "confidence"
    ]
    missing = [c for c in required if c not in matches_df.columns]
    if missing:
        raise ValueError(f"matches_df is missing required columns: {missing}")

    m = matches_df.copy()
    # normalize string columns
    for c in ["algorithm", "run_type", "source_table", "source_column", "target_table", "target_column"]:
        m[c] = m[c].astype(str).map(norm_str)

    # numeric confidence
    def to_float(x):
        xs = strip_bom_and_nonprintable(str(x)).replace(",", ".").strip()
        try:
            return float(xs)
        except:
            return np.nan
    m["confidence"] = m["confidence"].map(to_float)

    # Build match key ignoring DB names (since GT has no DB fields)
    m["match_key"] = m.apply(lambda r: build_match_key(r["source_table"], r["source_column"], r["target_table"], r["target_column"]), axis=1)

    # Deduplicate: For each algorithm/run_type/match_key, keep max confidence
    m = (m
         .groupby(["algorithm", "run_type", "match_key"], as_index=False)
         .agg(confidence=("confidence", "max")))

    return m


def evaluate_per_gt(gt_df: pd.DataFrame, matches_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate which algorithms found each ground-truth pair, for both run types.
    Returns (eval_long_df, gt_rollup_df).
    """
    gt = _prepare_gt(gt_df)
    m = _prepare_matches(matches_df)

    # Pivot matches to have columns per run_type
    pivot = (m
             .pivot_table(index=["algorithm", "match_key"], columns="run_type", values="confidence", aggfunc="max")
             .reset_index())
    # Ensure columns exist even if a run type is missing altogether
    for col in ["with_labels", "without_labels"]:
        if col not in pivot.columns:
            pivot[col] = np.nan

    # Expand GT to all algorithms (outer join on match_key to each algorithm present in matches)
    algorithms = sorted(m["algorithm"].unique().tolist())
    if len(algorithms) == 0:
        # No matches at all -> create empty eval with GT rows and no algorithms
        eval_long_df = gt[["algorithm", "source_table", "source_column", "target_table", "target_column", "match_key"]].copy()
        eval_long_df["algorithm"] = ""
        eval_long_df["found_with_labels"] = False
        eval_long_df["confidence_with_labels"] = np.nan
        eval_long_df["found_without_labels"] = False
        eval_long_df["confidence_without_labels"] = np.nan
        eval_long_df["delta_found"] = 0  # -1 lost, +1 improved, 0 same
        # Rollup: empty lists
        gt_rollup_df = (gt
                        .assign(algorithms_with_labels=[[]]*len(gt),
                                algorithms_without_labels=[[]]*len(gt),
                                n_algorithms_with_labels=0,
                                n_algorithms_without_labels=0,
                                improved_algorithms=[[]]*len(gt),
                                lost_algorithms=[[]]*len(gt))
                        [["algorithm", "source_table", "source_column", "target_table", "target_column",
                          "algorithms_with_labels", "algorithms_without_labels",
                          "n_algorithms_with_labels", "n_algorithms_without_labels",
                          "improved_algorithms", "lost_algorithms"]])
        return eval_long_df, gt_rollup_df

    # Create a cartesian product of GT pairs × algorithms, then left-join pivot
    gt_pairs = gt[["algorithm", "source_table", "source_column", "target_table", "target_column", "match_key"]].copy()
    alg_df = pd.DataFrame({"algorithm": algorithms})
    gt_pairs["key"] = 1
    alg_df["key"] = 1
    cartesian = gt_pairs.merge(alg_df, on="key").drop(columns=["key"])

    # Join with pivot by (algorithm, match_key)
    joined = cartesian.merge(pivot, on=["algorithm", "match_key"], how="left")

    joined["found_with_labels"] = joined["with_labels"].notna()
    joined["found_without_labels"] = joined["without_labels"].notna()
    joined["confidence_with_labels"] = joined["with_labels"]
    joined["confidence_without_labels"] = joined["without_labels"]

    def delta_fn(row):
        # +1 if improved (not found with, found without)
        # -1 if lost (found with, not found without)
        # 0 otherwise (same or neither)
        if (not row["found_with_labels"]) and row["found_without_labels"]:
            return 1
        if row["found_with_labels"] and (not row["found_without_labels"]):
            return -1
        return 0

    joined["delta_found"] = joined.apply(delta_fn, axis=1)

    eval_long_df = joined[[
        "algorithm", "source_table", "source_column", "target_table", "target_column",
        "algorithm",
        "found_with_labels", "confidence_with_labels",
        "found_without_labels", "confidence_without_labels",
        "delta_found"
    ]].copy()

    def collect_by_flag(df: pd.DataFrame, flag_col: str) -> List[List[str]]:
        return (df
                .groupby(["match_key"])  # group by GT pair
                .apply(lambda g: sorted(g.loc[g[flag_col], "algorithm"].tolist()))
                .reindex(gt_pairs["match_key"])  # keep original order
                .tolist())

    with_list = collect_by_flag(joined, "found_with_labels")
    without_list = collect_by_flag(joined, "found_without_labels")

    # Improved = in without_list but not in with_list; Lost = in with_list but not in without_list
    improved = [sorted(list(set(b).difference(set(a)))) for a, b in zip(with_list, without_list)]
    lost = [sorted(list(set(a).difference(set(b)))) for a, b in zip(with_list, without_list)]

    gt_rollup_df = gt_pairs.copy()
    gt_rollup_df["algorithms_with_labels"] = with_list
    gt_rollup_df["algorithms_without_labels"] = without_list
    gt_rollup_df["n_algorithms_with_labels"] = [len(x) for x in with_list]
    gt_rollup_df["n_algorithms_without_labels"] = [len(x) for x in without_list]
    gt_rollup_df["improved_algorithms"] = improved
    gt_rollup_df["lost_algorithms"] = lost

    gt_rollup_df = gt_rollup_df[[
        "algorithm", "source_table", "source_column", "target_table", "target_column",
        "algorithms_with_labels", "algorithms_without_labels",
        "n_algorithms_with_labels", "n_algorithms_without_labels",
        "improved_algorithms", "lost_algorithms"
    ]]

    return eval_long_df, gt_rollup_df

def summarize_algorithms(eval_long_df: pd.DataFrame) -> pd.DataFrame:
    """Return per-algorithm summary counts of found_with / found_without and net improvement/loss."""
    agg = (eval_long_df
           .groupby("algorithm")
           .agg(
               gt_found_with=("found_with_labels", "sum"),
               gt_found_without=("found_without_labels", "sum"),
               improved_count=("delta_found", lambda s: int((s == 1).sum())),
               lost_count=("delta_found", lambda s: int((s == -1).sum())),
           )
           .reset_index())
    return agg



def main():

    ground_truth_df = load_ground_truths(GROUND_TRUTH_DIR, GROUND_TRUTH_FILE_REGEX)
    matches_with_df = load_matches(MATCHES_WITH_LABELS_DIR, run_type="with_labels", file_regex=MATCHES_FILE_REGEX)
    matches_without_df = load_matches(MATCHES_WITHOUT_LABELS_DIR, run_type="without_labels", file_regex=MATCHES_FILE_REGEX)

    matches_df = pd.concat([matches_with_df, matches_without_df], ignore_index=True, sort=False)

    print("\n=== Loaded DataFrames ===")
    print(f"Ground Truth: {ground_truth_df.shape}")
    print(ground_truth_df.head(10).to_string(index=False))

    print("\nMatches (combined):", matches_df.shape)
    print(matches_df.head(10).to_string(index=False))

    return ground_truth_df, matches_df

if __name__ == "__main__":
    gt_df, m_df = main()

    eval_long_df, gt_rollup_df = evaluate_per_gt(gt_df, m_df)

    print("Evaluation (long):")
    print(eval_long_df.head(20))

    print("\nPer-GT rollup:")
    print(gt_rollup_df.head(20))

    algo_summary = summarize_algorithms(eval_long_df)
    print("\nPer-algorithm summary:")
    print(algo_summary.sort_values('gt_found_with', ascending=False).head(20))
