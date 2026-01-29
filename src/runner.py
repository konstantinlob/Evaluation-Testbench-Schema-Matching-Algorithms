import csv
import os
import re
import time
import json
import psutil
import threading
import importlib
import importlib.util
from pathlib import Path
import dask.dataframe as dd
from itertools import combinations
from collections import defaultdict
from importlib import import_module
from config_parser import RuntimeConfiguration

class MemorySampler:
    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples = []
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self.process = psutil.Process()

    def _sample(self):
        while not self._stop_event.is_set():
            rss_gb = self.process.memory_info().rss / (1024 ** 3)  # in GB
            self.samples.append(rss_gb)
            time.sleep(self.interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join()

    def stats(self):
        if not self.samples:
            return 0, 0
        avg = sum(self.samples) / len(self.samples)
        return avg, max(self.samples)


def write_matches_to_csv(csv_path: Path, all_matches, source_db_name: str, target_db_name: str):
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow((
            'Source-Database-Name', 'Source-Table-Name', 'Source-Column',
            'Target-Database-Name', 'Target-Table-Name', 'Target-Column', 'Confidence'
        ))

        for matches in all_matches:
            for ((table1_name, table1_column), (table2_name, table2_column)), confidence in matches.items():
                row = (
                    source_db_name, table1_name, table1_column,
                    target_db_name, table2_name, table2_column,
                    confidence
                )
                writer.writerow(map(str, row))

def load_matches_from_csv(csv_path: Path):
    match_dict = defaultdict(dict)
    source_db = None
    target_db = None

    with open(csv_path, 'r', newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            src_db = row['Source-Database-Name']
            tgt_db = row['Target-Database-Name']
            src_table = row['Source-Table-Name']
            src_col = row['Source-Column']
            tgt_table = row['Target-Table-Name']
            tgt_col = row['Target-Column']
            confidence = float(row['Confidence'])

            if source_db is None:
                source_db = src_db
            if target_db is None:
                target_db = tgt_db

            match_dict[(src_table, src_col), (tgt_table, tgt_col)] = confidence

    return [dict(match_dict)], source_db, target_db



def filter_matches(output_root: Path, eval_algos_dir: Path):
    print("filtering matches...")
    print(output_root.rglob("*matches"))
    for match_file in output_root.rglob("matches.csv"):
        print(match_file)
        if match_file.is_file():
            print(f"Processing: {match_file}")
        print(match_file)
        all_matches, source_db, target_db = load_matches_from_csv(match_file)

        eval_dir = match_file.parent / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)

        for eval_script in eval_algos_dir.glob("*.py"):
            evaluation_metric = eval_script.stem

            spec = importlib.util.spec_from_file_location(evaluation_metric, eval_script)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            filtered_matches = module.filter_matches(all_matches)

            eval_csv_path = eval_dir / f"{match_file.stem}_{evaluation_metric}.csv"

            write_matches_to_csv(eval_csv_path, filtered_matches,
                                 source_db_name=source_db, target_db_name=target_db)

def run_config(config):
    assert config.input_root.is_dir(), config.input_root.absolute()
    config.output_root.mkdir(parents=True, exist_ok=True)
    assert config.output_root.is_dir(), config.output_root.absolute()

    for subconfig in config.config:
        if not subconfig.enabled:
            continue
        run_subconfig(subconfig, config.input_root, config.output_root)

def run_subconfig(subconfig, input_root, output_root):
    config_input_root = input_root / subconfig.source
    assert config_input_root.is_dir(), config_input_root.absolute()

    if subconfig.mode == "rel":
        for db in subconfig.dbs:
            db_dir = config_input_root / db.name
            assert db_dir.is_dir(), db_dir.absolute()

            tables = prepare_tables(db_dir, db.limit)
            file_name = build_filename(subconfig.rows, db.limit)

            run_algorithms_sequential(
                subconfig=subconfig,
                db=db,
                tables=tables,
                file_name=file_name,
                output_root=output_root
            )

    elif subconfig.mode == "schema":
        db_tables_list = []
        for db in subconfig.dbs:
            db_dir = config_input_root / db.name
            assert db_dir.is_dir(), db_dir.absolute()
            tables = prepare_tables(db_dir, db.limit)
            db_tables_list.append((db.name, tables))

        file_name = build_filename(subconfig.rows, None)
        run_schema_algorithms(subconfig, db_tables_list, file_name, output_root)



def run_schema_algorithms(subconfig, db_tables_list, file_name, output_root):
    all_tables = [t for _, tables in db_tables_list for t in tables]
    table_pairs = [
        (t1, t2) for t1, t2 in combinations(all_tables, 2)
        if os.path.dirname(t1) != os.path.dirname(t2)
    ]

    for algo_name in subconfig.algo:
        base_dir = output_root / subconfig.source / "schemamatching" / algo_name
        logs_dir = base_dir / "logs"
        matches_dir = base_dir / "matches"
        base_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        matches_dir.mkdir(parents=True, exist_ok=True)

        try:
            relationship_module = importlib.import_module(f"RelationshipMatching.algos.{algo_name}")
        except ModuleNotFoundError:
            print(f"[WARN] RelationshipMatching algorithm '{algo_name}' not found.")
            continue

        for (t1, t2) in table_pairs:
            left_table = Path(t1).stem
            right_table = Path(t2).stem
            source_db_name = Path(t1).parent.name
            target_db_name = Path(t2).parent.name

            sampler = MemorySampler(interval=1.0)
            sampler.start()
            start_time = time.time()

            error_msg = None
            matches_count = 0
            pair_matches = []

            left_rows = left_cols = right_rows = right_cols = None
            try:
                df1 = dd.read_csv(t1, dtype=str, assume_missing=True, encoding='latin1')
                df2 = dd.read_csv(t2, dtype=str, assume_missing=True, encoding='latin1')
                left_rows = df1.shape[0].compute()
                right_rows = df2.shape[0].compute()
                left_cols = len(df1.columns)
                right_cols = len(df2.columns)
            except Exception as e:
                error_msg = f"Failed to read CSVs: {e}"

            if error_msg is None:
                try:
                    for m in relationship_module.compare_tables(
                        table_pairs=[(t1, t2)],
                        nrows=subconfig.rows
                    ):
                        matches_count += 1
                        pair_matches.append(m)
                except Exception as e:
                    error_msg = f"Matching failed: {e}"

            sampler.stop()
            runtime = time.time() - start_time
            avg_ram_gb, max_ram_gb = sampler.stats()

            try:
                safe_pair_name = re.sub(
                    r'[^A-Za-z0-9._-]+', '_',
                    f"{file_name}{source_db_name}.{left_table}__vs__{target_db_name}.{right_table}_matches.csv"
                )
                pair_csv_path = matches_dir / safe_pair_name
                if pair_matches:
                    write_matches_to_csv(
                        pair_csv_path,
                        pair_matches,
                        source_db_name=source_db_name,
                        target_db_name=target_db_name
                    )
                else:
                    write_matches_to_csv(
                        pair_csv_path,
                        [],
                        source_db_name=source_db_name,
                        target_db_name=target_db_name
                    )
            except Exception as e:
                print(f"[WARN] Failed to write matches CSV for {left_table} vs {right_table}: {e}")

            pair_log = {
                "algorithm": algo_name,
                "pair": {
                    "left":  {"table": left_table,  "columns": left_cols,  "rows": left_rows},
                    "right": {"table": right_table, "columns": right_cols, "rows": right_rows}
                },
                "runtime_seconds": round(runtime, 2),
                "average_ram_gb": round(avg_ram_gb, 2) if avg_ram_gb else 0,
                "max_ram_gb": round(max_ram_gb, 2) if max_ram_gb else 0,
                "matches_count": matches_count
            }

            safe_log_name = re.sub(
                r'[^A-Za-z0-9._-]+', '_',
                f"log_{file_name}{source_db_name}.{left_table}__vs__{target_db_name}.{right_table}.json"
            )
            log_path = logs_dir / safe_log_name

            try:
                with open(log_path, "w", encoding="utf-8") as f:
                    json.dump(pair_log, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"[WARN] Failed to write log for {left_table} vs {right_table}: {e}")

            print(
                f"[PAIR] {algo_name}: {source_db_name}.{left_table} vs {target_db_name}.{right_table} | "
                f"rows {left_rows}/{right_rows}, cols {left_cols}/{right_cols} | "
                f"matches {matches_count} | runtime {runtime:.2f}s | "
                f"avgRAM {avg_ram_gb:.2f}GB maxRAM {max_ram_gb:.2f}GB | "
                f"error: {error_msg or 'None'}"
            )



def prepare_tables(db_dir: Path, limit: int = None):
    tables = [f for f in db_dir.iterdir() if f.suffix == ".csv"]
    tables.sort(key=lambda f: f.stem)
    if limit is not None:
        tables = tables[:limit]
    return tables

def build_filename(rows, limit):
    parts = []
    if rows is not None:
        parts.append(f"rows-{rows}")
    if limit is not None:
        parts.append(f"limit-{limit}")
    file_name = "-".join(parts)
    return f"{file_name}-" if file_name else ""

def run_algorithms_sequential(subconfig, db, tables, file_name, output_root):
    for algo in subconfig.algo:
        try:
            relationship_module = import_module(f"RelationshipMatching.algos.{algo}")
        except ModuleNotFoundError:
            print(f"[WARN] RelationshipMatching algorithm '{algo}' not found.")
            continue

        run_algorithm_on_tables(
            algo=algo,
            relationship_module=relationship_module,
            subconfig=subconfig,
            db=db,
            tables=tables,
            file_name=file_name,
            output_root=output_root
        )

def run_algorithm_on_tables(algo, relationship_module, subconfig, db, tables, file_name, output_root):
    csv_path = output_root / subconfig.source / db.name / algo / f"{file_name}matches.csv"
    log_path = output_root / subconfig.source / db.name / algo / f"log_{file_name}matches.json"

    if csv_path.exists():
        print(f"[SKIP] Matches already exist for {algo} on {db.name} with this config, skipping.")
        return

    total_columns = 0
    total_elements = 0

    for table_path in tables:
        df = dd.read_csv(table_path, dtype=str, assume_missing=True, encoding='latin1')

        total_columns += len(df.columns)
        calc_rows = df.shape[0].compute()
        conf_rows = subconfig.rows if subconfig.rows is not None else calc_rows
        rows = min(calc_rows, conf_rows)
        total_elements += rows * len(df.columns)

    sampler = MemorySampler(interval=1.0)
    sampler.start()
    start_time = time.time()

    all_matches = []
    for match_dict in relationship_module.compare_tables(tables=tables, nrows=subconfig.rows):
        all_matches.append(match_dict)

    sampler.stop()
    end_time = time.time()

    runtime = end_time - start_time
    avg_ram, max_ram = sampler.stats()

    write_matches_to_csv(csv_path, all_matches, target_db_name=db.name, source_db_name=db.name)

    log_data = {
        "algorithm": algo,
        "database": db.name,
        "runtime_seconds": round(runtime, 2),
        "average_ram_gb": round(avg_ram, 2),
        "max_ram_gb": round(max_ram, 2),
        "num_tables": len(tables),
        "total_columns": total_columns,
        "total_elements": total_elements
    }

    with open(log_path, "w") as log_file:
        json.dump(log_data, log_file, indent=4)

    print(f"[STATS] Algo: {algo}, DB: {db.name}, Runtime: {runtime:.2f}s, "
          f"Avg RAM: {avg_ram:.2f} GB, Max RAM: {max_ram:.2f} GB, "
          f"Tables: {len(tables)}, Columns: {total_columns}, Elements: {total_elements}")

def run_eval(config: RuntimeConfiguration):
    try:
        assert config.input_root.is_dir(), config.input_root.absolute()
        assert config.output_root.is_dir(), config.output_root.absolute()
        print("run eval")

        filter_matches(config.output_root, Path("src/RelationshipMatching/eval/algos"))

    except AssertionError:
        "Input or Output dir do not exist"
