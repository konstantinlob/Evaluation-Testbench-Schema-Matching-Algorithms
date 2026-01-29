import typing as t
from pathlib import Path
from ..utils import run_bdi_matcher


def compare_tables(tables: t.List[Path], nrows: int = None):

    matches = run_bdi_matcher(tables= tables, matcher="magneto_zs_llm", nrows=nrows)

    yield from matches
