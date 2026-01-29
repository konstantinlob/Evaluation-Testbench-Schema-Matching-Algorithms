import os
import csv
import hashlib
import subprocess
from collections import defaultdict

def pastel_color_from_name(name):
    hash_code = int(hashlib.md5(name.encode()).hexdigest(), 16)
    r = (hash_code & 0xFF0000) >> 16
    g = (hash_code & 0x00FF00) >> 8
    b = hash_code & 0x0000FF
    r = (r + 255) // 1
    g = (g + 255) // 1
    b = (b + 255) // 1
    return f'#{r:02x}{g:02x}{b:02x}'

def generate_dot_file(relationship_csv_path, tables_directory, output_dot_path):
    relationships = []
    with open(relationship_csv_path, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            relationships.append(row)

    table_columns = {}
    for filename in os.listdir(tables_directory):
        if filename.endswith(".csv"):
            table_name = os.path.splitext(filename)[0]
            with open(os.path.join(tables_directory, filename), newline='', encoding='utf-8') as f:
                reader = csv.reader(f)
                headers = next(reader)
                table_columns[table_name] = headers

    db_table_map = defaultdict(set)
    for rel in relationships:
        db_table_map[rel['Source-Database-Name']].add(rel['Source-Table-Name'])
        db_table_map[rel['Target-Database-Name']].add(rel['Target-Table-Name'])

    dot_lines = [
        'digraph g {',
        'graph [splines=true, overlap=false, rankdir=LR];',
        'node [shape=record, style=filled];',
        ''
    ]

    for db_name, tables in db_table_map.items():
        cluster_color = pastel_color_from_name(db_name)
        dot_lines.append(f'  subgraph cluster_{db_name} {{')
        dot_lines.append(f'    label = "{db_name}";')
        dot_lines.append(f'    style = "filled";')
        for table in tables:
            if table in table_columns:
                columns = table_columns[table]
                label = f'<<table border="0" cellborder="1" cellspacing="0"><tr><td><b>{table}</b></td></tr>'
                for col in columns:
                    label += f'<tr><td><u>{col}</u></td></tr>'
                label += '</table>>'
                node_color = pastel_color_from_name(table)
                dot_lines.append(f'    "{table}" [shape="record" fillcolor="{node_color}" label={label}];')
        dot_lines.append('  }')

    for rel in relationships:
        src_table = rel['Source-Table-Name']
        tgt_table = rel['Target-Table-Name']
        src_col = rel['Source-Column']
        dot_lines.append(f'  "{src_table}" -> "{tgt_table}" [label="{src_col}"];')

    dot_lines.append('}')

    with open(output_dot_path, 'w', encoding='utf-8') as f:
        f.writelines('\n'.join(dot_lines))

    print(f"DOT file generated at: {output_dot_path}")

    svg_path = os.path.splitext(output_dot_path)[0] + '.svg'
    try:
        subprocess.run(['dot', '-Tsvg', output_dot_path, '-o', svg_path], check=True)
        print(f"SVG file generated at: {svg_path}")
    except Exception as e:
        print(f"Failed to generate SVG: {e}")

def main():
    relationship_csv_path = "relationships.csv"  # Replace with your actual path
    tables_directory = "./tables"               # Replace with your actual directory
    output_dot_path = "output.dot"              # Replace with your desired output path

    generate_dot_file(relationship_csv_path, tables_directory, output_dot_path)

if __name__ == "__main__":
    main()
