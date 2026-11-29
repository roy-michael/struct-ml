from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml


def arrow_type_to_sqlite(dtype: pa.DataType) -> str:
    if pa.types.is_integer(dtype) or pa.types.is_boolean(dtype):
        return "INTEGER"
    if pa.types.is_floating(dtype) or pa.types.is_decimal(dtype):
        return "REAL"
    if pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype):
        return "BLOB"
    return "TEXT"


def topological_table_order(tables_cfg: dict) -> list[str]:
    """Order tables so every referenced parent table is created and populated before its children."""
    ordered: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visited:
            return
        if name in visiting:
            raise ValueError(f"Cycle detected in foreign key dependencies involving '{name}'")
        visiting.add(name)
        fkeys = tables_cfg[name].get("fkeys") or {}
        for parent in fkeys.values():
            if parent not in tables_cfg:
                raise KeyError(f"Table '{name}' references unknown parent table '{parent}'")
            visit(parent)
        visiting.remove(name)
        visited.add(name)
        ordered.append(name)

    for tname in tables_cfg:
        visit(tname)
    return ordered


def format_arrow_column(arr: pa.Array, dtype: pa.DataType) -> list:
    if pa.types.is_timestamp(dtype):
        return pc.strftime(arr, format="%Y-%m-%d %H:%M:%S").to_pylist()
    if pa.types.is_date(dtype):
        return pc.strftime(arr, format="%Y-%m-%d").to_pylist()
    return arr.to_pylist()


def import_parquet_to_sqlite(
    dataset_dir: Path,
    db_path: Path,
    batch_size: int = 50_000,
    include_tasks: bool = False,
) -> None:
    manifest_path = dataset_dir / "manifest.yaml"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.yaml not found at {manifest_path}")

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    tables_cfg: dict = manifest["tables"]
    ordered_tables = topological_table_order(tables_cfg)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)

    t0 = time.perf_counter()
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA foreign_keys = ON;")
        con.execute("PRAGMA journal_mode = WAL;")
        con.execute("PRAGMA synchronous = NORMAL;")
        con.execute("PRAGMA temp_store = MEMORY;")
        con.execute("PRAGMA cache_size = -131072;")  # ~128 MiB cache

        for tname in ordered_tables:
            t_start = time.perf_counter()
            pq_path = dataset_dir / "db" / f"{tname}.parquet"
            if not pq_path.exists():
                raise FileNotFoundError(f"Parquet file not found: {pq_path}")

            meta = tables_cfg[tname]
            pkey: str | None = meta.get("pkey")
            fkeys: dict[str, str] = meta.get("fkeys") or {}

            pf = pq.ParquetFile(pq_path)
            schema = pf.schema_arrow

            col_defs: list[str] = []
            for field in schema:
                sql_type = arrow_type_to_sqlite(field.type)
                if field.name == pkey:
                    col_defs.append(f'"{field.name}" {sql_type} PRIMARY KEY')
                else:
                    col_defs.append(f'"{field.name}" {sql_type}')

            for fk_col, parent_table in fkeys.items():
                parent_pkey = tables_cfg[parent_table]["pkey"]
                col_defs.append(
                    f'FOREIGN KEY ("{fk_col}") REFERENCES "{parent_table}" ("{parent_pkey}")'
                )

            ddl = f'CREATE TABLE "{tname}" (\n    ' + ",\n    ".join(col_defs) + "\n);"
            con.execute(ddl)

            col_names = schema.names
            col_types = [schema.field(i).type for i in range(len(col_names))]
            placeholders = ", ".join(["?"] * len(col_names))
            quoted_cols = ", ".join(f'"{c}"' for c in col_names)
            insert_sql = f'INSERT INTO "{tname}" ({quoted_cols}) VALUES ({placeholders})'

            total_rows = 0
            with con:
                for batch in pf.iter_batches(batch_size=batch_size):
                    py_cols = [
                        format_arrow_column(batch.column(i), col_types[i])
                        for i in range(len(col_names))
                    ]
                    con.executemany(insert_sql, zip(*py_cols))
                    total_rows += batch.num_rows

            for fk_col in fkeys:
                con.execute(
                    f'CREATE INDEX "idx_{tname}_{fk_col}" ON "{tname}" ("{fk_col}");'
                )

            dt = time.perf_counter() - t_start
            fk_desc = ", ".join(f"{k}->{v}" for k, v in fkeys.items()) or "none"
            print(f"  {tname:16s} | {total_rows:>10,} rows | PK: {pkey} | FK: {fk_desc} ({dt:.2f}s)")

        if include_tasks and (dataset_dir / "tasks").exists():
            for task_dir in sorted((dataset_dir / "tasks").iterdir()):
                task_manifest_path = task_dir / "manifest.yaml"
                if not task_manifest_path.exists():
                    continue
                t_meta = yaml.safe_load(task_manifest_path.read_text(encoding="utf-8"))
                ent_table = t_meta["entity_table"]
                ent_col = t_meta["entity_col"]
                ent_pkey = tables_cfg[ent_table]["pkey"]
                task_slug = task_dir.name.replace("-", "_")

                for split in ("train", "val", "test"):
                    split_pq = task_dir / f"{split}.parquet"
                    if not split_pq.exists():
                        continue
                    tbl_name = f"task_{task_slug}_{split}"
                    pf = pq.ParquetFile(split_pq)
                    schema = pf.schema_arrow
                    col_defs = [
                        f'"{f.name}" {arrow_type_to_sqlite(f.type)}' for f in schema
                    ]
                    col_defs.append(
                        f'FOREIGN KEY ("{ent_col}") REFERENCES "{ent_table}" ("{ent_pkey}")'
                    )
                    con.execute(
                        f'CREATE TABLE "{tbl_name}" (\n    ' + ",\n    ".join(col_defs) + "\n);"
                    )
                    col_names = schema.names
                    col_types = [schema.field(i).type for i in range(len(col_names))]
                    placeholders = ", ".join(["?"] * len(col_names))
                    quoted_cols = ", ".join(f'"{c}"' for c in col_names)
                    insert_sql = f'INSERT INTO "{tbl_name}" ({quoted_cols}) VALUES ({placeholders})'
                    total_rows = 0
                    with con:
                        for batch in pf.iter_batches(batch_size=batch_size):
                            py_cols = [
                                format_arrow_column(batch.column(i), col_types[i])
                                for i in range(len(col_names))
                            ]
                            con.executemany(insert_sql, zip(*py_cols))
                            total_rows += batch.num_rows
                    con.execute(
                        f'CREATE INDEX "idx_{tbl_name}_{ent_col}" ON "{tbl_name}" ("{ent_col}");'
                    )
                    print(f"  {tbl_name:24s} | {total_rows:>10,} rows | FK: {ent_col}->{ent_table}")

        fk_violations = con.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise RuntimeError(f"Foreign key violations detected: {fk_violations[:10]}")

        # Switch back to DELETE journal mode so the database is a single self-contained file
        con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        con.execute("PRAGMA journal_mode = DELETE;")
    finally:
        con.close()

    total_dt = time.perf_counter() - t0
    size_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"\nCreated SQLite database at: {db_path} ({size_mb:.1f} MB) in {total_dt:.2f}s")
    print("PRAGMA foreign_key_check passed with 0 violations.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import RelBench NOAA Parquet tables (with PKs and FKs) into a SQLite database."
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("hw-1/output"),
        help="Path to RelBench output directory containing manifest.yaml and db/*.parquet.",
    )
    parser.add_argument(
        "--out_db",
        type=Path,
        default=None,
        help="Output SQLite file path (default: <dataset_dir>/rel_noaa_storms.sqlite).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=50_000,
        help="Parquet streaming batch size.",
    )
    parser.add_argument(
        "--include_tasks",
        action="store_true",
        help="Also import tasks/*/{train,val,test}.parquet with FK to entity_table.",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    db_path = args.out_db.resolve() if args.out_db else (dataset_dir / "rel_noaa_storms.sqlite")

    print(f"Importing Parquet tables from: {dataset_dir}")
    import_parquet_to_sqlite(
        dataset_dir=dataset_dir,
        db_path=db_path,
        batch_size=args.batch_size,
        include_tasks=args.include_tasks,
    )


if __name__ == "__main__":
    main()
