import nltk
import typing as t
from pathlib import Path
from ..utils import run_bdi_matcher

def compare_tables(
        tables: t.Optional[t.List[Path]] = None,
        table_pairs: t.Optional[t.List[t.Tuple[Path, Path]]] = None,
        nrows: int = None
):
    nltk.download('wordnet')
    if tables is None and table_pairs is None:
        raise ValueError("Either `tables` or `table_pairs` must be provided")

    matches = run_bdi_matcher(
        tables=tables,
        table_pairs=table_pairs,
        matcher_name="cupid",
        nrows=nrows,
        parallel=False
    )
    yield from matches
