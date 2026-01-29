import os
import re
import pandas as pd

def parse_filename(filename):
    """
    Extrahiert algorithmus, row_limit, db_name und table_limit aus dem Dateinamen.
    """
    pattern = r"^matches-(.+)-(\d+)-db-(.+)-(\d+)\.csv$"
    match = re.match(pattern, filename)
    if match:
        algorithm, row_limit, db_name, table_limit = match.groups()
        return algorithm, int(row_limit), db_name, int(table_limit)
    return None

def find_matches_and_tables():
    results = []
    outputs_dir="Outputs"
    datasources_dir = "Datasources"

    for root, _, files in os.walk(outputs_dir):
        for file in files:
            print(file)
            if file.startswith("matches-") and file.endswith(".csv"):
                parsed = parse_filename(file)
                if parsed:
                    algorithm, row_limit, db_name, table_limit = parsed
                    match_path = os.path.join(root, file)

                    rel_path = os.path.relpath(root, outputs_dir)
                    print("rel_path", rel_path)
                    data_path = os.path.join(datasources_dir, rel_path)
                    print(data_path)

                    try:
                        match_df = pd.read_csv(match_path)
                        print("boop")
                    except Exception as e:
                        print(f"Fehler beim Laden von {match_path}: {e}")
                        continue

                    tables = {}
                    if os.path.exists(data_path):
                        for table_file in os.listdir(data_path):
                            if table_file.endswith(".csv"):
                                table_path = os.path.join(data_path, table_file)
                                try:
                                    tables[table_file] = pd.read_csv(table_path)
                                except Exception as e:
                                    print(f"Fehler beim Laden von {table_path}: {e}")
                    else:
                        print(f"⚠️ Kein entsprechender DataSources-Pfad gefunden: {data_path}")

                    results.append({
                        "match_file": match_path,
                        "algorithm": algorithm,
                        "row_limit": row_limit,
                        "db_name": db_name,
                        "table_limit": table_limit,
                        "match_df": match_df,
                        "tables": tables
                    })

    return results

# Beispielnutzung
if __name__ == "__main__":

    data = find_matches_and_tables()

    print(data)

