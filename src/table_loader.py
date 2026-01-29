import pandas as pd
from pathlib import Path
from os import PathLike

def load_table(file: PathLike, nrows: int = None, encoding: str = "latin1") -> pd.DataFrame:
    path = Path(file)
    df = pd.read_csv(
        path,
        encoding=encoding,
        delimiter=",",
        engine='python',
        on_bad_lines='skip'
    )
    if nrows is not None:
        df = df.head(nrows)
    df.name = path.stem
    return df
