import os
import csv
from tqdm import tqdm

def open_with_fallbacks(path: str):
    fh = open(path, 'r', encoding='utf-8', errors='strict', newline='')
    fh.peek = fh.read(4096)
    fh.seek(0)
    return fh, 'utf-8'

def analyze_csv(path: str, show_progress: bool = True) -> dict:
    result = {
        'table': os.path.basename(path),
        'rows': None,
        'cols': None
    }

    fh, enc = open_with_fallbacks(path)

    fh.seek(0)
    reader = csv.reader(fh)

    try:
        first_row = next(reader, None)
    except csv.Error as e:
        raise RuntimeError(f"CSV parsing error in first row: {e}")

    if first_row is None:
        result['rows'] = 0
        result['cols'] = 0
        fh.close()
        return result

    cols = len(first_row)
    result['cols'] = cols

    row_count = 0
    iterator = reader
    if show_progress:
        iterator = tqdm(reader,
                        desc=f"Reading {os.path.basename(path)}",
                        unit="row",
                        leave=False)

    for _ in iterator:
        row_count += 1

    result['rows'] = row_count
    fh.close()
    return result


def walk_and_analyze(root_dir: str):
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.lower().endswith('.csv'):
                yield analyze_csv(os.path.join(dirpath, fn))
                print("done")

def write_summary(results, out_path: str):
    fieldnames = ['table', 'rows', 'cols']
    with open(out_path, 'w', encoding='utf-8', newline='') as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

def main():
    dir= "../../DataSources/Paper_new"
    output="./output/csv_summary.csv"
    results = list(walk_and_analyze(dir))
    write_summary(results, output)

    total = len(results)
    print(f"Analyzed {total} CSV file(s).")

if __name__ == "__main__":
    main()
