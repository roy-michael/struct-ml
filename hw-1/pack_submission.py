"""Pack all required Homework 1 submission files into a verified ZIP archive.

Follows the Homework 1 submission specification:
  1. RelBench dataset files (`output/manifest.yaml`, `output/db/*.parquet`,
     `output/tasks/<task>/manifest.yaml`, and `{train,val,test}.parquet`),
     verified with RelBench (`load_dataset`, `get_db`, `load_task`).
  2. All project code (`prepare_data.py`, `test_xgboost.py`, `hw-1.ipynb`,
     `generate_schema_svg.py`, `load_example.py`), verifying `prepare_data.py`
     exposes `--raw_dir` and `--out_dir`.
  3. Final report (`report.pdf` at archive root) and LaTeX / SVG schema sources
     under `report/` (`report.tex`, `references.bib`, `arxiv.sty`, `schema.svg`,
     `schema.pdf`).

Usage:
    python pack_submission.py
    python pack_submission.py --out_zip hw1_submission_038789244.zip
    python pack_submission.py --no-latex-src
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import zipfile

import yaml


HW1_DIR = Path(__file__).resolve().parent
DEFAULT_ZIP = HW1_DIR / "hw1_submission_038789244.zip"
TASK_NAME = "zone-damage"

CODE_FILES = [
    "prepare_data.py",
    "test_xgboost.py",
    "hw-1.ipynb",
    "generate_schema_svg.py",
    "load_example.py",
]

REPORT_PDF = Path("report/report.pdf")
REPORT_SRC_FILES = [
    "report/report.tex",
    "report/references.bib",
    "report/arxiv.sty",
    "report/schema.svg",
    "report/schema.pdf",
]


def collect_submission_entries(
    base_dir: Path,
    task_name: str,
    include_latex_src: bool = True,
) -> list[tuple[Path, str]]:
    """Return a list of (source_path, archive_arcname) pairs for the submission."""
    entries: list[tuple[Path, str]] = []

    # 1. RelBench dataset & task files (driven by manifest.yaml)
    out_dir = base_dir / "output"
    db_manifest_path = out_dir / "manifest.yaml"
    if not db_manifest_path.is_file():
        raise FileNotFoundError(f"Missing RelBench manifest: {db_manifest_path}")
    entries.append((db_manifest_path, "output/manifest.yaml"))

    with open(db_manifest_path, encoding="utf-8") as f:
        db_manifest = yaml.safe_load(f)

    for table_name in db_manifest["tables"]:
        parquet_path = out_dir / "db" / f"{table_name}.parquet"
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Missing table Parquet file: {parquet_path}")
        entries.append((parquet_path, f"output/db/{table_name}.parquet"))

    task_dir = out_dir / "tasks" / task_name
    for rel in ("manifest.yaml", "train.parquet", "val.parquet", "test.parquet"):
        p = task_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing task file: {p}")
        entries.append((p, f"output/tasks/{task_name}/{rel}"))

    # 2. All submission code files
    for rel in CODE_FILES:
        p = base_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing code file: {p}")
        entries.append((p, rel))

    # 3. Report PDF (at archive root) + SVG schema & optional LaTeX sources
    pdf_path = base_dir / REPORT_PDF
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Missing compiled report PDF: {pdf_path}")
    entries.append((pdf_path, "report.pdf"))

    if include_latex_src:
        for rel in REPORT_SRC_FILES:
            p = base_dir / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing report source file: {p}")
            entries.append((p, rel))
    else:
        svg_path = base_dir / "report/schema.svg"
        if not svg_path.is_file():
            raise FileNotFoundError(f"Missing schema SVG: {svg_path}")
        entries.append((svg_path, "report/schema.svg"))

    return entries


def verify_submission(base_dir: Path, task_name: str) -> None:
    """Run pre-flight checks on RelBench loading and prepare_data.py CLI."""
    print("Running pre-flight submission checks...")

    # Check 1: Supplied load_example.py loads dataset & task cleanly
    load_script = base_dir / "load_example.py"
    dataset_dir = base_dir / "output"
    proc = subprocess.run(
        [sys.executable, str(load_script), str(dataset_dir), task_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"load_example.py failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    if "test columns: ['timestamp', 'zone_id']" not in proc.stdout:
        raise RuntimeError(
            f"Unexpected load_example.py output (test masking check failed):\n{proc.stdout}"
        )
    print("  [OK] load_example.py loaded dataset, tables, and masked test task cleanly.")

    # Check 2: prepare_data.py exposes --raw_dir and --out_dir CLI flags
    prep_script = base_dir / "prepare_data.py"
    help_proc = subprocess.run(
        [sys.executable, str(prep_script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    if help_proc.returncode != 0 or "--raw_dir" not in help_proc.stdout or "--out_dir" not in help_proc.stdout:
        raise RuntimeError(
            f"prepare_data.py CLI check failed:\n{help_proc.stdout}\n{help_proc.stderr}"
        )
    print("  [OK] prepare_data.py supports --raw_dir and --out_dir.")


def pack_zip(entries: list[tuple[Path, str]], out_zip: Path) -> None:
    """Write entries to a ZIP archive (STORE pre-compressed .parquet, DEFLATE everything else)."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, mode="w", allowZip64=True) as zf:
        for src_path, arcname in entries:
            compress_type = (
                zipfile.ZIP_STORED
                if src_path.suffix.lower() in {".parquet", ".pdf", ".png"}
                else zipfile.ZIP_DEFLATED
            )
            zf.write(src_path, arcname=arcname, compress_type=compress_type)

    # Verify ZIP integrity
    with zipfile.ZipFile(out_zip, mode="r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupted ZIP entry detected: {bad}")
        infos = zf.infolist()

    print(f"\nPacked {len(infos)} files into {out_zip} ({out_zip.stat().st_size / (1024 ** 2):.2f} MB):")
    for info in infos:
        size_mb = info.file_size / (1024 ** 2)
        print(f"  {info.filename:45s} {size_mb:7.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack Homework 1 submission files into a verified ZIP.")
    parser.add_argument(
        "--out_zip",
        type=Path,
        default=DEFAULT_ZIP,
        help=f"Destination ZIP archive path (default: {DEFAULT_ZIP.name}).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=TASK_NAME,
        help=f"RelBench task name under output/tasks/ (default: {TASK_NAME}).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip pre-flight RelBench and CLI checks.",
    )
    parser.add_argument(
        "--no-latex-src",
        action="store_true",
        help="Pack only report.pdf and report/schema.svg (omit .tex/.bib/.sty/.pdf sources).",
    )
    args = parser.parse_args()

    entries = collect_submission_entries(
        base_dir=HW1_DIR,
        task_name=args.task,
        include_latex_src=not args.no_latex_src,
    )
    if not args.no_verify:
        verify_submission(base_dir=HW1_DIR, task_name=args.task)
    pack_zip(entries=entries, out_zip=args.out_zip)


if __name__ == "__main__":
    main()
