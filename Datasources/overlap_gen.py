import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple

DATASOURCES_DIR = Path("Paper_new/")
MATCHES_DIR = Path("../src/Evaluation/Matches/")
OUTPUT_DIR = Path("../Overlap_Datasources_Label/")
OVERLAP_THRESHOLDS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def load_match_files(matches_dir: Path) -> pd.DataFrame:
    if not matches_dir.exists():
        raise FileNotFoundError(f"Matches directory not found: {matches_dir.resolve()}")

    files = sorted(matches_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV match files found under: {matches_dir.resolve()}")

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            raise RuntimeError(f"Failed to read match file '{f}': {e}") from e

        df["__source_file"] = f.name
        dfs.append(df)

    matches = pd.concat(dfs, ignore_index=True)

    required_cols = [
        "Source-Table-Name",
        "Source-Key",
        "Target-Table-Name",
        "Target-Key",
        "Match",
    ]
    missing_cols = [c for c in required_cols if c not in matches.columns]
    if missing_cols:
        raise ValueError(
            f"Match file(s) missing required columns: {missing_cols}\n"
            f"Columns present: {list(matches.columns)}"
        )

    matches = matches[matches["Match"] == 1]

    key_missing_mask = (
        matches["Source-Key"].isna()
        | matches["Target-Key"].isna()
        | (matches["Source-Key"].astype(str).str.strip() == "")
        | (matches["Target-Key"].astype(str).str.strip() == "")
    )
    skipped = matches[key_missing_mask]
    for _, r in skipped.iterrows():
        print(
            f"[SKIP] Match row missing key(s): "
            f"{r.get('Source-Table-Name', '?')} ↔ {r.get('Target-Table-Name', '?')} "
            f"(file={r['__source_file']})"
        )

    matches = matches[~key_missing_mask].copy()
    matches["pair_key"] = matches["Source-Table-Name"] + "__" + matches["Target-Table-Name"]
    matches = matches.drop_duplicates(subset=["pair_key"], keep="first").copy()

    return matches


class TableLoader:
    def __init__(self, root: Path, verbose: bool = False):
        self.root = root
        self.verbose = verbose
        self.cache: Dict[str, pd.DataFrame] = {}

        if not self.root.exists():
            raise FileNotFoundError(f"Datasources root not found: {self.root.resolve()}")

    def load(self, table_name: str) -> pd.DataFrame:
        if table_name in self.cache:
            return self.cache[table_name]

        matches = list(self.root.rglob(f"{table_name}.csv"))

        path = matches[0]
        if self.verbose:
            print(f"[LOAD] {table_name} -> {path}")

        df = pd.read_csv(path)

        self.cache[table_name] = df
        return df


def compute_matching_keys(src_df: pd.DataFrame, tgt_df: pd.DataFrame, src_key: str, tgt_key: str) -> pd.Series:
    if src_key not in src_df.columns:
        raise KeyError(f"Source key column '{src_key}' not found in source table columns: {list(src_df.columns)}")
    if tgt_key not in tgt_df.columns:
        raise KeyError(f"Target key column '{tgt_key}' not found in target table columns: {list(tgt_df.columns)}")

    src_unique = pd.DataFrame({src_key: pd.unique(src_df[src_key].dropna())})
    tgt_unique = pd.DataFrame({tgt_key: pd.unique(tgt_df[tgt_key].dropna())})

    inter = src_unique.merge(tgt_unique, left_on=src_key, right_on=tgt_key, how="inner")
    return inter[src_key]


def filter_tables_by_keys(
    src_df: pd.DataFrame, tgt_df: pd.DataFrame, src_key: str, tgt_key: str, matching_keys: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    key_set = set(matching_keys.tolist())
    src_filtered = src_df[src_df[src_key].isin(key_set)].copy()
    tgt_filtered = tgt_df[tgt_df[tgt_key].isin(key_set)].copy()
    return src_filtered, tgt_filtered


def count_row_matches(src_df: pd.DataFrame, tgt_df: pd.DataFrame, src_key: str, tgt_key: str) -> int:
    tgt_keys = set(tgt_df[tgt_key].dropna().tolist())
    src_keys = set(src_df[src_key].dropna().tolist())

    src_rows_matched = int((src_df[src_key].isin(tgt_keys)).sum())
    tgt_rows_matched = int((tgt_df[tgt_key].isin(src_keys)).sum())

    return (src_rows_matched + tgt_rows_matched)


def actual_overlap_row_based(src_filt: pd.DataFrame, tgt_filt: pd.DataFrame, src_key: str, tgt_key: str) -> float:
    denom = len(src_filt) + len(tgt_filt)
    if denom == 0:
        return 0.0
    matched_rows = count_row_matches(src_filt, tgt_filt, src_key, tgt_key)
    return (matched_rows / denom) * 100

def main():
    import math

    matches = load_match_files(MATCHES_DIR)
    loader = TableLoader(DATASOURCES_DIR)
    summary_rows: List[dict] = []

    for _, row in matches.iterrows():
        src_table = row["Source-Table-Name"]
        tgt_table = row["Target-Table-Name"]
        src_key = row["Source-Key"]
        tgt_key = row["Target-Key"]
        pair_dir_name = f"{src_table}__{tgt_table}"

        try:
            src_df = loader.load(src_table)
            tgt_df = loader.load(tgt_table)
        except Exception as e:
            print(f"[ERROR] ({pair_dir_name}) Loading tables failed: {e}")
            summary_rows.append(
                dict(
                    source_table=src_table,
                    target_table=tgt_table,
                    source_key=src_key,
                    target_key=tgt_key,
                    source_rows=None,
                    target_rows=None,
                    natural_overlap_pct=None,
                    note=f"Load error: {e}",
                )
            )
            continue

        S = len(src_df)
        T = len(tgt_df)
        D0 = min(S, T)


        matching_keys = compute_matching_keys(src_df, tgt_df, src_key, tgt_key)

        matching_keys = matching_keys.dropna().drop_duplicates().sort_values()

        src_matched_all = src_df[src_df[src_key].isin(matching_keys)]
        tgt_matched_all = tgt_df[tgt_df[tgt_key].isin(matching_keys)]
        src_unmatched_all = src_df[~src_df[src_key].isin(matching_keys)]
        tgt_unmatched_all = tgt_df[~tgt_df[tgt_key].isin(matching_keys)]

        M_rows_natural = count_row_matches(src_df, tgt_df, src_key, tgt_key)
        natural_overlap_pct = (M_rows_natural / (S+T)) * 100

        U_s = len(src_unmatched_all)
        U_t = len(tgt_unmatched_all)
        U_min = min(U_s, U_t)

        print(
            f"[PAIR] {src_table} ↔ {tgt_table}\n"
            f"       - source rows: {S}\n"
            f"       - target rows: {T}\n"
            f"       - matched rows (row-based, natural): {M_rows_natural}\n"
            f"       - natural overlap: {natural_overlap_pct:.2f}%\n"
            f"       - unmatched rows: src={U_s}, tgt={U_t}, min={U_min}\n"
        )


        for thr in sorted(set(OVERLAP_THRESHOLDS)):
            p = thr / 100.0

            if D0 == 0:
                print(f"[SKIP] {pair_dir_name} @ {thr}% → one table is empty.")
                continue

            # -------- CASE A: target >= natural → increase overlap by removing UNMATCHED rows --------
            if thr >= natural_overlap_pct and p > 0.0:
                M_total = M_rows_natural
                N_total = S + T

                target_den = max(M_total, int(math.ceil((M_total * 100.0) / thr)))
                drop_total = max(0, min(U_s + U_t, N_total - target_den))

                if (U_s + U_t) == 0 or drop_total == 0:
                    src_keep_df = src_df.copy()
                    tgt_keep_df = tgt_df.copy()
                else:
                    s_drop = int(round(drop_total * (U_s / (U_s + U_t)))) if (U_s + U_t) > 0 else 0
                    s_drop = min(s_drop, U_s)
                    t_drop = drop_total - s_drop
                    if t_drop > U_t:
                        t_drop = U_t
                        s_drop = drop_total - t_drop
                    s_drop = min(s_drop, U_s)

                    s_unmatched_keep_n = max(0, U_s - s_drop)
                    t_unmatched_keep_n = max(0, U_t - t_drop)

                    src_unmatched_keep = (
                        src_unmatched_all.sample(n=s_unmatched_keep_n, random_state=42)
                        if s_unmatched_keep_n > 0 else src_unmatched_all.iloc[0:0]
                    )
                    tgt_unmatched_keep = (
                        tgt_unmatched_all.sample(n=t_unmatched_keep_n, random_state=42)
                        if t_unmatched_keep_n > 0 else tgt_unmatched_all.iloc[0:0]
                    )

                    src_keep_df = pd.concat([src_matched_all, src_unmatched_keep], ignore_index=False)
                    tgt_keep_df = pd.concat([tgt_matched_all, tgt_unmatched_keep], ignore_index=False)

                achieved = actual_overlap_row_based(src_keep_df, tgt_keep_df, src_key, tgt_key)

                outdir_src = (OUTPUT_DIR / f"{thr}%" / pair_dir_name / src_table)
                outdir_tgt = (OUTPUT_DIR / f"{thr}%" / pair_dir_name / tgt_table)
                outdir_src.mkdir(parents=True, exist_ok=True)
                outdir_tgt.mkdir(parents=True, exist_ok=True)
                src_out = outdir_src / f"{src_table}.csv"
                tgt_out = outdir_tgt / f"{tgt_table}.csv"
                src_keep_df.to_csv(src_out, index=False)
                tgt_keep_df.to_csv(tgt_out, index=False)

                summary_rows.append({
                    "source_table": src_table,
                    "target_table": tgt_table,
                    "source_key": src_key,
                    "target_key": tgt_key,
                    "threshold_pct": thr,
                    "source_rows": int(len(src_keep_df)),
                    "target_rows": int(len(tgt_keep_df)),
                    "achieved_overlap_pct": round(achieved, 2),
                    "strategy": "drop_unmatched",
                    "dropped_source_rows": int(S - len(src_keep_df)),
                    "dropped_target_rows": int(T - len(tgt_keep_df)),
                    "note": ""
                })

                achieved = actual_overlap_row_based(src_keep_df, tgt_keep_df, src_key, tgt_key)

                print(
                    f"[THRESHOLD] {pair_dir_name} @ {thr}% | "
                    f"goal={thr:.2f}% | achieved={achieved:.2f}% | "
                    f"S'={len(src_keep_df)}, T'={len(tgt_keep_df)}"
                )

            # -------- CASE B: target < natural OR p == 0.0 → reduce overlap by removing MATCHED rows --------
            else:
                M_total = M_rows_natural
                N_total = S + T

                if p <= 0.0:
                    src_keep_df = src_unmatched_all.copy()
                    tgt_keep_df = tgt_unmatched_all.copy()
                    strategy = "drop_all_matched"
                else:
                    X_needed = int(math.ceil((M_total - p * N_total) / (1.0 - p)))
                    X_needed = max(0, min(M_total, X_needed))

                    M_s = int(len(src_matched_all))
                    M_t = int(len(tgt_matched_all))

                    if M_total == 0 or X_needed == 0:
                        src_keep_df = src_df.copy()
                        tgt_keep_df = tgt_df.copy()
                    else:
                        s_drop = int(round(X_needed * (M_s / M_total))) if M_total > 0 else 0
                        s_drop = min(s_drop, M_s)
                        t_drop = X_needed - s_drop
                        if t_drop > M_t:
                            t_drop = M_t
                            s_drop = X_needed - t_drop
                        s_drop = min(s_drop, M_s)

                        s_matched_keep_n = max(0, M_s - s_drop)
                        t_matched_keep_n = max(0, M_t - t_drop)

                        src_matched_keep = (
                            src_matched_all.sample(n=s_matched_keep_n, random_state=42)
                            if s_matched_keep_n > 0 else src_matched_all.iloc[0:0]
                        )
                        tgt_matched_keep = (
                            tgt_matched_all.sample(n=t_matched_keep_n, random_state=42)
                            if t_matched_keep_n > 0 else tgt_matched_all.iloc[0:0]
                        )

                        src_keep_df = pd.concat([src_matched_keep, src_unmatched_all], ignore_index=False)
                        tgt_keep_df = pd.concat([tgt_matched_keep, tgt_unmatched_all], ignore_index=False)

                    strategy = "drop_matched"

                achieved = actual_overlap_row_based(src_keep_df, tgt_keep_df, src_key, tgt_key)

                outdir_src = (OUTPUT_DIR / f"{thr}%" / pair_dir_name / src_table)
                outdir_tgt = (OUTPUT_DIR / f"{thr}%" / pair_dir_name / tgt_table)
                outdir_src.mkdir(parents=True, exist_ok=True)
                outdir_tgt.mkdir(parents=True, exist_ok=True)
                src_out = outdir_src / f"{src_table}.csv"
                tgt_out = outdir_tgt / f"{tgt_table}.csv"
                src_keep_df.to_csv(src_out, index=False)
                tgt_keep_df.to_csv(tgt_out, index=False)

                summary_rows.append({
                    "source_table": src_table,
                    "target_table": tgt_table,
                    "source_key": src_key,
                    "target_key": tgt_key,
                    "threshold_pct": thr,
                    "source_rows": int(len(src_keep_df)),
                    "target_rows": int(len(tgt_keep_df)),
                    "achieved_overlap_pct": round(achieved, 2),
                    "strategy": strategy,
                    "dropped_source_rows": int(S - len(src_keep_df)),
                    "dropped_target_rows": int(T - len(tgt_keep_df)),
                    "note": ""
                })

                achieved = actual_overlap_row_based(src_keep_df, tgt_keep_df, src_key, tgt_key)

                print(
                    f"[THRESHOLD] {pair_dir_name} @ {thr}% | "
                    f"goal={thr:.2f}% | achieved={achieved:.2f}% | "
                    f"S'={len(src_keep_df)}, T'={len(tgt_keep_df)}"
                )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows)
    summary_path = OUTPUT_DIR / "overlap_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[DONE] Summary written to: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
