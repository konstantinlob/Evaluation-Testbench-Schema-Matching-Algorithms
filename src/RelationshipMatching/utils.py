import os
import pandas as pd
import bdikit as bdi
from bdikit.schema_matching.contrastivelearning import ContrastiveLearning
from tqdm import tqdm
from pathlib import Path
from itertools import combinations
from table_loader import load_table
from typing import List, Tuple, Optional
from bdikit.schema_matching.twophase import TwoPhase
from huggingface_hub.errors import LocalEntryNotFoundError
from huggingface_hub import snapshot_download, hf_hub_download
from concurrent.futures import ThreadPoolExecutor, as_completed
from bdikit.schema_matching.magneto import MagnetoZSBP, MagnetoFTBP, Magneto_Lib
from bdikit.schema_matching.maxvalsim import MaxValSim


def iter_table_pairs(tables, nrows: int = None):
    for i, table1_path in enumerate(tables):
        for table2_path in tables[i+1:]:
            yield table1_path, table2_path, nrows


def hf_model_setup(repo_id: str, filename: str = "config.json"):
    try:
        model_path = hf_hub_download(repo_id=repo_id, filename=filename, token=os.environ.get("HF_TOKEN"))
        local_dir = os.path.dirname(model_path)
        print(f"Found cached model. {local_dir}")
    except LocalEntryNotFoundError:
        print(f"Model not found locally, downloading: {repo_id}")
        local_dir = snapshot_download(
            repo_id=repo_id,
            token=os.environ.get("HF_TOKEN"),
            local_dir=f"./local_models/{repo_id}",
            local_dir_use_symlinks=False
        )
        print("Model downloaded successfully.")

    # Set environment variables for offline usage
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = local_dir


def matcher_factory(matcher_name: str):
    matcher_name = matcher_name.lower()

    if matcher_name == "coma":
        matcher = "coma"
        return matcher

    elif matcher_name == "cupid":
        matcher = "cupid"
        return matcher

    elif matcher_name == "max_val_sim":
        matcher = MaxValSim()
        matcher.magneto = Magneto_Lib(model_path="./local_models/sentence-transformers/all-mpnet-base-v2",
                                      model_name=None)
        return matcher

    elif matcher_name == "distribution_based":
        matcher = "distribution_based"
        return matcher


    elif matcher_name == "ct_learning":
        matcher = ContrastiveLearning()
        matcher.magneto = MagnetoZSBP()
        matcher.magneto.magneto = Magneto_Lib(model_path="./local_models/sentence-transformers/all-mpnet-base-v2",
                                              model_name=None)
        return matcher

    elif matcher_name == "jaccard_distance":
        matcher = "jaccard_distance"
        return matcher

    elif matcher_name == "magneto_ft_bp":
        matcher = MagnetoFTBP()
        matcher.magneto = Magneto_Lib(model_path="./local_models/sentence-transformers/all-mpnet-base-v2",
                                      model_name=None)
        return matcher

    elif matcher_name == "magneto_zs_bp":
        matcher = MagnetoZSBP(
        )
        matcher.magneto = Magneto_Lib(model_path="./local_models/sentence-transformers/all-mpnet-base-v2",
                                      model_name=None)
        return matcher

    elif matcher_name == "two_phase":
        matcher = TwoPhase()
        matcher.magneto = MagnetoZSBP()
        matcher.magneto.magneto = Magneto_Lib(model_path="./local_models/sentence-transformers/all-mpnet-base-v2",
                                      model_name=None)
        return matcher

    elif matcher_name == "similarity_flooding":
        matcher = "similarity_flooding"
        return matcher

    else:
        raise ValueError(f"Unknown matcher name: {matcher_name}")


TablePair = Tuple[Path, Path]

from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from tqdm import tqdm

def run_bdi_matcher(
    tables: Optional[List[Path]] = None,
    table_pairs: Optional[List[tuple]] = None,
    matcher_name: str = "",
    nrows: Optional[int] = None,
    parallel: bool = False
):
    """
    Flexible BDI matcher.
    - tables: List of tables → all pairwise combinations are matched.
    - table_pairs: Explicit list of table pairs to match.
    - parallel: If True, uses ThreadPoolExecutor.
    """
    if table_pairs is None:
        if tables is None:
            raise ValueError("Either `tables` or `table_pairs` must be provided")
        table_pairs = list(combinations(tables, 2))

    total_pairs = len(table_pairs)

    def match_pair(t1: Path, t2: Path) -> dict:
        try:
            matcher = matcher_factory(matcher_name)
            table1 = load_table(file=t1, nrows=nrows)
            table2 = load_table(file=t2, nrows=nrows)

            matches_df = bdi.match_schema(source=table1, target=table2, method=matcher)

            return {
                ((table1.name, row["source_attribute"]),
                 (table2.name, row["target_attribute"])): row["similarity"]
                for _, row in matches_df.iterrows()
                if not pd.isna(row["source_attribute"]) and not pd.isna(row["target_attribute"])
            }
        except Exception as e:
            print(f"[ERROR] Matching failed for {t1.name} and {t2.name}: {e}")
            import better_exceptions
            print('\n'.join(better_exceptions.format_exception(type(e), e, e.__traceback__)))
            return {}

    if parallel:
        from multiprocessing import set_start_method
        set_start_method("spawn", force=True)

        with ThreadPoolExecutor() as executor:
            futures = {executor.submit(match_pair, t1, t2): (t1, t2) for t1, t2 in table_pairs}
            with tqdm(total=total_pairs, desc=f"Matching tables ({matcher_name})") as pbar:
                for future in as_completed(futures):
                    yield future.result()
                    pbar.update(1)
    else:
        with tqdm(total=total_pairs, desc=f"Matching tables ({matcher_name})") as pbar:
            for t1, t2 in table_pairs:
                yield match_pair(t1, t2)
                pbar.update(1)
