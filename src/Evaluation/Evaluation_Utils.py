from typing import Tuple, List
import numpy as np
import pandas as pd
import Loading_Utils as load_util

def _norm_str(x: str) -> str:
    if pd.isna(x):
        return ""
    return load_util.strip_bom_and_nonprintable(str(x)).strip().lower()


def build_match_key(source_table: str, source_column: str, target_table: str, target_column: str) -> str:
    """Match key is a normalized identifier per (source_table, source_column, target_table, target_column)."""
    return "||".join([
        _norm_str(source_table),
        _norm_str(source_column),
        _norm_str(target_table),
        _norm_str(target_column),
    ])


def _prepare_gt(gt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize GT dataframe and keep only positive matches.
    Requires columns: [category, source_table, source_column, target_table, target_column, match]
    """
    required = ["category", "source_table", "source_column", "target_table", "target_column", "match"]
    missing = [c for c in required if c not in gt_df.columns]
    if missing:
        raise ValueError(f"gt_df is missing required columns: {missing}")

    gt = gt_df.copy()
    for c in ["category", "source_table", "source_column", "target_table", "target_column"]:
        gt[c] = gt[c].astype(str).map(_norm_str)

    gt["match"] = gt["match"].map(lambda x: 1 if str(x).strip().lower() in ("1", "true", "yes", "y", "t") else 0).astype(int)
    gt = gt[gt["match"] == 1].copy()

    gt["match_key"] = gt.apply(
        lambda r: build_match_key(r["source_table"], r["source_column"], r["target_table"], r["target_column"]), axis=1
    )
    return gt


def _prepare_matches(matches_df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize matches dataframe.
    Requires columns: [algorithm, run_type, source_table, source_column, target_table, target_column, confidence]
    """
    required = ["algorithm", "run_type", "source_table", "source_column", "target_table", "target_column", "confidence"]
    missing = [c for c in required if c not in matches_df.columns]
    if missing:
        raise ValueError(f"matches_df is missing required columns: {missing}")

    m = matches_df.copy()
    for c in ["algorithm", "run_type", "source_table", "source_column", "target_table", "target_column"]:
        m[c] = m[c].astype(str).map(_norm_str)

    def to_float(x):
        xs = load_util.strip_bom_and_nonprintable(str(x)).replace(",", ".").strip()
        try:
            return float(xs)
        except Exception:
            return np.nan

    m["confidence"] = m["confidence"].map(to_float)
    m["match_key"] = m.apply(
        lambda r: build_match_key(r["source_table"], r["source_column"], r["target_table"], r["target_column"]), axis=1
    )

    m = (
        m.groupby(["algorithm", "run_type", "match_key"], as_index=False)
         .agg(confidence=("confidence", "max"))
    )
    return m


def evaluate_per_gt(gt_df: pd.DataFrame, matches_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For every GT match, report which algorithms picked it up in with_labels and without_labels runs.
    Returns:
      - eval_long_df (one row per GT pair x algorithm) with found flags and confidences
      - gt_rollup_df (one row per GT pair) with lists of algorithms per run type & diffs
    """
    gt = _prepare_gt(gt_df)
    m = _prepare_matches(matches_df)

    pivot = (
        m.pivot_table(index=["algorithm", "match_key"], columns="run_type", values="confidence", aggfunc="max")
         .reset_index()
    )
    for col in ["with_labels", "without_labels"]:
        if col not in pivot.columns:
            pivot[col] = np.nan

    gt_pairs = gt[["category", "source_table", "source_column", "target_table", "target_column", "match_key"]].copy()

    algorithms = sorted(m["algorithm"].unique().tolist())

    if len(algorithms) == 0:
        eval_long_df = gt_pairs.copy()
        eval_long_df["algorithm"] = ""
        eval_long_df["found_with_labels"] = False
        eval_long_df["confidence_with_labels"] = np.nan
        eval_long_df["found_without_labels"] = False
        eval_long_df["confidence_without_labels"] = np.nan
        eval_long_df["delta_found"] = 0

        gt_rollup_df = (
            gt_pairs.assign(
                algorithms_with_labels=[[]] * len(gt_pairs),
                algorithms_without_labels=[[]] * len(gt_pairs),
                n_algorithms_with_labels=0,
                n_algorithms_without_labels=0,
                improved_algorithms=[[]] * len(gt_pairs),
                lost_algorithms=[[]] * len(gt_pairs),
            )[[
                "category", "source_table", "source_column", "target_table", "target_column",
                "algorithms_with_labels", "algorithms_without_labels",
                "n_algorithms_with_labels", "n_algorithms_without_labels",
                "improved_algorithms", "lost_algorithms"
            ]]
        )
        return eval_long_df, gt_rollup_df

    # Cross-join GT pairs × algorithms
    alg_df = pd.DataFrame({"algorithm": algorithms})
    cartesian = (
        gt_pairs.assign(_tmp=1)
        .merge(alg_df.assign(_tmp=1), on="_tmp")
        .drop(columns="_tmp")
    )

    joined = cartesian.merge(pivot, on=["algorithm", "match_key"], how="left")

    joined["found_with_labels"] = joined["with_labels"].notna()
    joined["found_without_labels"] = joined["without_labels"].notna()
    joined["confidence_with_labels"] = joined["with_labels"]
    joined["confidence_without_labels"] = joined["without_labels"]

    def delta_fn(row):
        # +1 improved (found only in without_labels),
        # -1 lost (found only in with_labels),
        #  0 same or neither
        if (not row["found_with_labels"]) and row["found_without_labels"]:
            return 1
        if row["found_with_labels"] and (not row["found_without_labels"]):
            return -1
        return 0

    joined["delta_found"] = joined.apply(delta_fn, axis=1)

    eval_long_df = joined[[
        "category", "source_table", "source_column", "target_table", "target_column",
        "algorithm",
        "found_with_labels", "confidence_with_labels",
        "found_without_labels", "confidence_without_labels",
        "delta_found"
    ]].copy()

    def collect_by_flag(df: pd.DataFrame, flag_col: str) -> List[List[str]]:
        return (
            df.groupby(["match_key"])
              .apply(lambda g: sorted(g.loc[g[flag_col], "algorithm"].tolist()))
              .reindex(gt_pairs["match_key"])
              .tolist()
        )

    with_list = collect_by_flag(joined, "found_with_labels")
    without_list = collect_by_flag(joined, "found_without_labels")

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
        "category", "source_table", "source_column", "target_table", "target_column",
        "algorithms_with_labels", "algorithms_without_labels",
        "n_algorithms_with_labels", "n_algorithms_without_labels",
        "improved_algorithms", "lost_algorithms"
    ]]

    return eval_long_df, gt_rollup_df

def summarize_algorithms(eval_long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-algorithm summary:
      - how many GT pairs found with labels
      - how many GT pairs found without labels
      - how many improved (found only without labels)
      - how many lost (found only with labels)
    """
    agg = (
        eval_long_df
        .groupby("algorithm")
        .agg(
            gt_found_with=("found_with_labels", "sum"),
            gt_found_without=("found_without_labels", "sum"),
            improved_count=("delta_found", lambda s: int((s == 1).sum())),
            lost_count=("delta_found", lambda s: int((s == -1).sum())),
        )
        .reset_index()
    )
    return agg
