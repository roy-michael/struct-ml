"""Generate RelBench-style ER diagram (schema.svg) directly from manifest.yaml and db/*.parquet."""

from __future__ import annotations

import argparse
import html
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

# Palette matching relbench.schema
HEADER_BG = "#5273A6"
HEADER_TXT = "#FFFFFF"
PK_BG = "#FCEFC7"
TIME_BG = "#DFF1E1"
FK_BG = "#DEE8F6"
FEAT_BG = "#EDEFF2"
BORDER = "#C8D0DC"
EDGE_COLOR = "#6E7B8B"
PK_TAG = "#B0791A"
FK_TAG = "#3C5F96"
TIME_TAG = "#2F855A"
TYPE_TXT = "#5F6B7A"

DTYPE_RANK = {"float": 3, "int": 4, "str": 5}


def short_type(arrow_type: pa.DataType) -> str:
    if pa.types.is_boolean(arrow_type):
        return "bool"
    if pa.types.is_integer(arrow_type):
        return "int"
    if pa.types.is_floating(arrow_type) or pa.types.is_decimal(arrow_type):
        return "float"
    if pa.types.is_date(arrow_type):
        return "date"
    if pa.types.is_timestamp(arrow_type):
        return "datetime"
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return "str"
    return str(arrow_type)


def fmt_count(n: int) -> str:
    if n < 1_000:
        return f"{n} rows"
    if n < 1_000_000:
        return f"{n / 1e3:.1f}K rows" if n < 10_000 else f"{round(n / 1e3)}K rows"
    return f"{n / 1e6:.2f}M rows"


def read_table_meta(manifest_tables: dict, db_dir: Path) -> dict[str, dict]:
    info: dict[str, dict] = {}
    for tname, spec in manifest_tables.items():
        pq_path = db_dir / f"{tname}.parquet"
        schema = pq.read_schema(pq_path)
        nrows = pq.read_metadata(pq_path).num_rows
        pkey = spec.get("pkey")
        tcol = spec.get("time_col")
        fkeys = spec.get("fkeys") or {}

        cols = [(f.name, short_type(f.type)) for f in schema]

        def rank_fn(item: tuple[str, str]) -> tuple[int, str]:
            cname, ctype = item
            if cname == pkey:
                return (0, cname)
            if cname in fkeys:
                return (1, cname)
            if cname == tcol:
                return (2, cname)
            return (DTYPE_RANK.get(ctype, 6), cname)

        cols.sort(key=rank_fn)
        info[tname] = {
            "pkey": pkey,
            "time_col": tcol,
            "fkeys": fkeys,
            "cols": cols,
            "nrows": nrows,
        }
    return info


def build_svg(manifest_path: Path, db_dir: Path) -> tuple[str, int, int]:
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    tables = read_table_meta(manifest["tables"], db_dir)

    row_h = 20
    hdr_h = 25
    card_w = 212
    col_gap = 68
    margin_x = 24
    margin_y = 22

    # 4-column topological layout tailored for clear, non-overlapping edges:
    # Col 0: states (top), places (bottom-ish? no, places depends on zones -> put places in Col 2!)
    # Col 0: states
    # Col 1: episodes, zones
    # Col 2: episode_zones, places
    # Col 3: events
    # Col 4: event_locations, fatalities
    # Let's check exact coordinates (x, y) in 5 columns for crystal-clear DAG flow:
    positions_col_row = {
        "states":          (0, 120),
        "episodes":        (1, 22),
        "zones":           (1, 170),
        "episode_zones":   (2, 22),
        "places":          (2, 240),
        "events":          (3, 22),
        "fatalities":      (4, 22),
        "event_locations": (4, 150),
    }

    card_geom: dict[str, dict] = {}
    max_x = 0
    max_y = 0
    for tname, meta in tables.items():
        col_idx, y0 = positions_col_row[tname]
        x0 = margin_x + col_idx * (card_w + col_gap)
        y0 = margin_y + y0 - 22
        h = hdr_h + len(meta["cols"]) * row_h
        row_y = {cname: y0 + hdr_h + i * row_h + row_h / 2 for i, (cname, _) in enumerate(meta["cols"])}
        card_geom[tname] = {"x": x0, "y": y0, "w": card_w, "h": h, "row_y": row_y}
        max_x = max(max_x, x0 + card_w)
        max_y = max(max_y, y0 + h)

    svg_w = max_x + margin_x
    svg_h = max_y + margin_y + 18

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}" font-family="Helvetica, Arial, sans-serif">',
        "<defs>",
        "  <style>",
        "    .tbl-title { font-size: 11.5px; font-weight: 700; fill: #FFFFFF; }",
        "    .tbl-count { font-size: 10px; font-style: italic; fill: #E9EFF7; }",
        "    .col-name  { font-size: 10.5px; fill: #1F2937; }",
        "    .col-key   { font-size: 10.5px; font-style: italic; font-weight: 600; fill: #111827; }",
        "    .badge     { font-size: 9.5px; font-weight: 700; font-style: italic; }",
        "    .dtype     { font-size: 10px; font-style: italic; fill: #5F6B7A; }",
        "  </style>",
        "</defs>",
    ]

    # Draw FK edges first (underneath cards or crisp around cards)
    # Using smooth cubic Bezier curves from parent PK (right edge) to child FK (left edge)
    # with ER crow's-foot at child FK and single perpendicular bar at parent PK.
    edge_parts: list[str] = ['<g id="edges">']
    for child_name, meta in tables.items():
        cg = card_geom[child_name]
        for fk_col, parent_name in meta["fkeys"].items():
            pg = card_geom[parent_name]
            pk_col = tables[parent_name]["pkey"]

            # Parent PK right side -> Child FK left side
            px = pg["x"] + pg["w"]
            py = pg["row_y"][pk_col]
            cx = cg["x"]
            cy = cg["row_y"][fk_col]

            # Route around intermediate cards if skipping columns (e.g. places -> event_locations)
            if child_name == "event_locations" and parent_name == "places":
                # places is in col 2 (y~240), event_locations is in col 4 (y~150); events card ends around y~347 in col 3!
                # Route cleanly below events card!
                mid_y = max(card_geom["events"]["y"] + card_geom["events"]["h"] + 26, py + 14)
                c1x = px + 40
                c2x = cx - 40
                path_d = (
                    f"M {px:.1f} {py:.1f} "
                    f"C {c1x:.1f} {py:.1f}, {px + 18:.1f} {mid_y:.1f}, {(px + cx) / 2:.1f} {mid_y:.1f} "
                    f"S {c2x:.1f} {cy:.1f}, {cx:.1f} {cy:.1f}"
                )
            else:
                dx = max(abs(cx - px) * 0.45, 24)
                path_d = (
                    f"M {px:.1f} {py:.1f} "
                    f"C {px + dx:.1f} {py:.1f}, {cx - dx:.1f} {cy:.1f}, {cx:.1f} {cy:.1f}"
                )

            edge_parts.append(
                f'  <path d="{path_d}" fill="none" stroke="{EDGE_COLOR}" stroke-width="1.35"/>'
            )
            # Parent "one" tick mark at (px + 6, py)
            edge_parts.append(
                f'  <line x1="{px + 6:.1f}" y1="{py - 5:.1f}" x2="{px + 6:.1f}" y2="{py + 5:.1f}" '
                f'stroke="{EDGE_COLOR}" stroke-width="1.4"/>'
            )
            # Child "many" crow's foot at (cx, cy)
            edge_parts.append(
                f'  <path d="M {cx - 9:.1f} {cy:.1f} L {cx:.1f} {cy - 4.5:.1f} '
                f'M {cx - 9:.1f} {cy:.1f} L {cx:.1f} {cy + 4.5:.1f}" '
                f'fill="none" stroke="{EDGE_COLOR}" stroke-width="1.35"/>'
            )
    edge_parts.append("</g>")
    parts.extend(edge_parts)

    # Draw table cards
    parts.append('<g id="tables">')
    for tname, meta in tables.items():
        g = card_geom[tname]
        x, y, w, h = g["x"], g["y"], g["w"], g["h"]
        pkey = meta["pkey"]
        tcol = meta["time_col"]
        fkeys = meta["fkeys"]
        nrows_txt = fmt_count(meta["nrows"])

        parts.append(f'  <g id="table-{html.escape(tname)}">')
        # Outer card clip/border
        parts.append(
            f'    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" ry="4" '
            f'fill="{FEAT_BG}" stroke="{BORDER}" stroke-width="1.2"/>'
        )
        # Header
        parts.append(
            f'    <path d="M {x} {y + 4} Q {x} {y} {x + 4} {y} L {x + w - 4} {y} '
            f'Q {x + w} {y} {x + w} {y + 4} L {x + w} {y + hdr_h} L {x} {y + hdr_h} Z" '
            f'fill="{HEADER_BG}"/>'
        )
        parts.append(
            f'    <text x="{x + 8}" y="{y + 16.5}" class="tbl-title">{html.escape(tname)}</text>'
        )
        parts.append(
            f'    <text x="{x + w - 8}" y="{y + 16.5}" text-anchor="end" class="tbl-count">'
            f"{html.escape(nrows_txt)}</text>"
        )

        # Rows
        for idx, (cname, ctype) in enumerate(meta["cols"]):
            ry = y + hdr_h + idx * row_h
            is_pk = cname == pkey
            is_fk = cname in fkeys
            is_t = cname == tcol
            bg = PK_BG if is_pk else (TIME_BG if is_t else (FK_BG if is_fk else FEAT_BG))

            if idx == len(meta["cols"]) - 1:
                parts.append(
                    f'    <path d="M {x + 0.6} {ry} L {x + w - 0.6} {ry} L {x + w - 0.6} {ry + row_h - 3.4} '
                    f'Q {x + w - 0.6} {ry + row_h - 0.6} {x + w - 3.4} {ry + row_h - 0.6} '
                    f'L {x + 3.4} {ry + row_h - 0.6} Q {x + 0.6} {ry + row_h - 0.6} {x + 0.6} {ry + row_h - 3.4} Z" '
                    f'fill="{bg}"/>'
                )
            else:
                parts.append(
                    f'    <rect x="{x + 0.6}" y="{ry}" width="{w - 1.2}" height="{row_h}" fill="{bg}"/>'
                )
            parts.append(
                f'    <line x1="{x}" y1="{ry}" x2="{x + w}" y2="{ry}" stroke="{BORDER}" stroke-width="0.7"/>'
            )

            cls = "col-key" if (is_pk or is_fk) else "col-name"
            parts.append(
                f'    <text x="{x + 8}" y="{ry + 13.5}" class="{cls}">{html.escape(cname)}</text>'
            )

            if is_pk:
                right_el = f'<text x="{x + w - 8}" y="{ry + 13.5}" text-anchor="end" class="badge" fill="{PK_TAG}">PK</text>'
            elif is_fk:
                right_el = f'<text x="{x + w - 8}" y="{ry + 13.5}" text-anchor="end" class="badge" fill="{FK_TAG}">FK</text>'
            elif is_t:
                right_el = f'<text x="{x + w - 8}" y="{ry + 13.5}" text-anchor="end" class="badge" fill="{TIME_TAG}">TIME</text>'
            else:
                right_el = f'<text x="{x + w - 8}" y="{ry + 13.5}" text-anchor="end" class="dtype">{html.escape(ctype)}</text>'
            parts.append(f"    {right_el}")

        parts.append("  </g>")
    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts), svg_w, svg_h


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=Path, default=Path("hw-1/output"))
    parser.add_argument(
        "--out",
        type=Path,
        nargs="+",
        default=[Path("hw-1/output/schema.svg"), Path("hw-1/report/schema.svg")],
    )
    args = parser.parse_args()
    svg_text, w, h = build_svg(args.dataset_dir / "manifest.yaml", args.dataset_dir / "db")
    for p in args.out:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(svg_text, encoding="utf-8")
        print(f"Wrote {p} ({w}x{h})")


if __name__ == "__main__":
    main()
