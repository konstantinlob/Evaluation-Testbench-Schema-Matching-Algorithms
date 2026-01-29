import os
import typing as t
from pathlib import Path
from ..utils import run_bdi_matcher, hf_model_setup

def compare_tables(
        tables: t.Optional[t.List[Path]] = None,
        table_pairs: t.Optional[t.List[t.Tuple[Path, Path]]] = None,
        nrows: int = None
):
    #hf_model_setup("sentence-transformers/all-mpnet-base-v2")
    if tables is None and table_pairs is None:
        raise ValueError("Either `tables` or `table_pairs` must be provided")

    matches = run_bdi_matcher(
        tables=tables,
        table_pairs=table_pairs,
        matcher_name="max_val_sim",
        nrows=nrows,
        parallel=True
    )
    yield from matches