# import typing as t
# from pathlib import Path
# from valentine.algorithms import Coma
# from RelationshipMatching.utils import run_schema_matching_on_tables
#
#
#
# def compare_tables_with_schema_matching(tables: t.List[Path], nrows: int = None):
#     matches = run_schema_matching_on_tables(tables=tables, nrows=nrows)
#     yield from matches
#
# if __name__ == '__main__':
#
#     base_path = Path(__file__).resolve().parent
#     table_paths = [
#         base_path / "../../../DataSources/Chinook/Chinook/Invoice.csv",
#         base_path / "../../../DataSources/Chinook/Chinook/Customer.csv"
#     ]
#
#     for match in compare_tables_with_schema_matching(table_paths):
#         print(f"Comparing: {match['table1']} vs {match['table2']}")
#         print("Predicted Pairs:")
#         for pair in match["predicted_pairs"]:
#             print(f"  {pair}")
#         print("\nPredicted Labels:")
#         print(match["df_pred_labels"])
#         print("\nPrediction DataFrame:")
#         print(match["df_pred"])
#         print("-" * 40)
