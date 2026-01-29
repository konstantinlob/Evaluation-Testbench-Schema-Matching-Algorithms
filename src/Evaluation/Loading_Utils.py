import os
import re
import unicodedata
import pandas as pd
from pathlib import Path
from functools import lru_cache
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, List, Union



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
        # GT columns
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

        # Matches columns
        "confidence": "confidence",
        "run_type": "run_type",
        "algorithm": "algorithm",
    }
    return mapping.get(low, low)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [normalize_colname(c) for c in df.columns]
    return df


def coerce_to_str(s: pd.Series) -> pd.Series:
    return s.astype(str).map(strip_bom_and_nonprintable)


def safe_read_csv(path: str) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "latin-1"]:
        try:
            return pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False)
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
                if pattern is None or pattern.match(f):
                    paths.append(os.path.join(base, f))
    return sorted(paths)


def infer_category(path: str, root_dir: str) -> str:
    rel = os.path.relpath(path, root_dir)
    parts = rel.replace("\\", "/").split("/")
    if len(parts) >= 2:
        return parts[-2]
    fname = os.path.basename(path)
    return os.path.splitext(fname)[0]

def infer_overlap(path: str, root_dir: str) -> int:
    rel = Path(path).relative_to(root_dir)
    return int(rel.parent.parent.parent.parent.parent.name.strip("%"))

def infer_algorithm(path: str, root_dir: str) -> str:
    rel = Path(path).relative_to(root_dir)
    return rel.parent.parent.name


def load_ground_truths(ground_truth_dir: str, file_regex: str) -> pd.DataFrame:
    paths = list_csvs(ground_truth_dir, file_regex)
    frames = []
    for p in paths:
        raw = clean_columns(safe_read_csv(p))

        required = ["source_table", "source_column", "target_table", "target_column", "match"]
        missing = [c for c in required if c not in raw.columns]
        if missing:
            raise ValueError(f"[Ground Truth] Missing required column(s) {missing} in file: {p}\nFound: {list(raw.columns)}")

        gt = raw[required].copy()
        for c in ["source_table", "source_column", "target_table", "target_column"]:
            gt[c] = coerce_to_str(gt[c])

        def to01(x):
            xs = strip_bom_and_nonprintable(str(x)).lower()
            return 1 if xs in ("1", "true", "yes", "y", "t") else 0

        gt["match"] = gt["match"].map(to01).astype(int)

        gt["category"] = infer_category(p, ground_truth_dir)
        frames.append(gt)

    if not frames:
        return pd.DataFrame(columns=["category", "source_table", "source_column", "target_table", "target_column", "match"])

    gt_all = pd.concat(frames, ignore_index=True)
    return gt_all[["category", "source_table", "source_column", "target_table", "target_column", "match"]]

class SchemaLookupError(Exception):
    pass

@lru_cache(maxsize=1024)
def find_table_columns(
        table_name: str,
        base_dir: Union[str, Path],
        *,
        case_insensitive: bool = True,
) -> List[str]:
    base_dir = Path(base_dir)
    if not base_dir.exists():
        raise SchemaLookupError(f"Base directory does not exist: {base_dir}")

    def name_match(stem: str, target: str) -> bool:
        return stem.lower() == target.lower() if case_insensitive else stem == target

    candidate_files: List[Path] = []

    for root, _, files in os.walk(base_dir):
        for fname in files:
            p = Path(root) / fname
            if name_match(p.stem, table_name):
                candidate_files.append(p)

    if not candidate_files:
        raise SchemaLookupError(
            f"No file found for table '{table_name}' in '{base_dir}' "
        )

    table_file = candidate_files[0]

    try:
        df = pd.read_csv(table_file, nrows=0)
        cols = list(df.columns)
    except Exception as e:
        raise SchemaLookupError(f"Failed to read columns from {table_file}: {e}")

    if not cols:
        raise SchemaLookupError(f"No columns discovered in {table_file}")
    return cols


def resolve_numeric_columns(
        row: Mapping[str, Any],
        *,
        schema_dir: Union[str, Path],
        index_base: int = 1,
        keys_to_resolve: Sequence[str] = ("source_column", "target_column"),
        case_insensitive: bool = True,
        on_missing: str = "leave",  # "leave" | "error" | "none"
) -> Dict[str, Any]:
    table_keys_for = {"source_column": "source_table", "target_column": "target_table"}

    out = dict(row)

    for col_key in keys_to_resolve:
        raw_val = row.get(col_key, None)
        if raw_val is None:
            continue

        if isinstance(raw_val, int):
            idx = raw_val
        elif isinstance(raw_val, str) and raw_val.strip().isdigit():
            idx = int(raw_val.strip())
        else:
            out[col_key] = raw_val
            continue

        adjusted_idx = idx - index_base
        if adjusted_idx < 0:
            if on_missing == "error":
                raise SchemaLookupError(
                    f"Index {idx} with index_base={index_base} results in negative position for key '{col_key}'"
                )
            elif on_missing == "none":
                out[col_key] = None
            continue

        table_key = table_keys_for.get(col_key)
        table_name = row.get(table_key)
        if not table_key or not table_name or not isinstance(table_name, str):
            if on_missing == "error":
                raise SchemaLookupError(
                    f"Cannot resolve '{col_key}'={raw_val}: missing or invalid '{table_key}' in row."
                )
            elif on_missing == "none":
                out[col_key] = None
            continue

        try:
            cols = find_table_columns(
                table_name=table_name,
                base_dir=schema_dir,
                case_insensitive=case_insensitive,
            )
        except SchemaLookupError:
            if on_missing == "error":
                raise
            elif on_missing == "none":
                out[col_key] = None
            continue

        if adjusted_idx >= len(cols):
            if on_missing == "error":
                raise SchemaLookupError(
                    f"Index {idx} (adjusted {adjusted_idx}) out of range for table '{table_name}' (columns: {len(cols)})"
                )
            elif on_missing == "none":
                out[col_key] = None
            continue

        out[col_key] = str(cols[adjusted_idx])

    return out


def load_matches(
        matches_dir: str,
        schema_dir: str,
        run_type: str,
        file_regex: str,
        index_base: int = 1,
        on_missing: str = "leave",  # "leave" | "error" | "none"
) -> pd.DataFrame:
    assert run_type in ("with_labels", "without_labels")

    paths = list_csvs(matches_dir, file_regex)
    frames = []
    for p in paths:
        raw = clean_columns(safe_read_csv(p))

        required = ["source_table", "source_column", "target_table", "target_column", "confidence"]
        missing = [c for c in required if c not in raw.columns]
        if missing:
            raise ValueError(
                f"[Matches {run_type}] Missing required column(s) {missing} in file: {p}\nFound: {list(raw.columns)}")

        m = raw[required].copy()
        for c in ["source_table", "source_column", "target_table", "target_column"]:
            m[c] = coerce_to_str(m[c])

        if run_type == "without_labels":
            def _resolve_row(row):
                resolved = resolve_numeric_columns(
                    row=row.to_dict(),
                    schema_dir=schema_dir,
                    index_base=index_base,
                    keys_to_resolve=("source_column", "target_column"),
                    on_missing=on_missing,
                )
                if resolved is None:
                    return pd.Series({"source_column": None, "target_column": None})
                return pd.Series({
                    "source_column": resolved.get("source_column"),
                    "target_column": resolved.get("target_column")
                })

            result = m.apply(_resolve_row, axis=1)
            m["source_column"] = result["source_column"]
            m["target_column"] = result["target_column"]

        # Confidence to float
        def to_float(x):
            xs = strip_bom_and_nonprintable(str(x)).replace(",", ".")
            try:
                return float(xs)
            except Exception:
                return float("nan")

        m["confidence"] = m["confidence"].map(to_float)

        m["algorithm"] = infer_algorithm(p, matches_dir)
        m["overlap"] = infer_overlap(p, matches_dir)
        m["run_type"] = run_type

        frames.append(m)

    if not frames:
        return pd.DataFrame(columns=[
            "algorithm", "run_type", "source_table", "source_column", "target_table", "target_column", "confidence"
        ])

    m_all = pd.concat(frames, ignore_index=True)
    return m_all[
        ["overlap", "algorithm", "run_type", "source_table", "source_column", "target_table", "target_column", "confidence"]]
