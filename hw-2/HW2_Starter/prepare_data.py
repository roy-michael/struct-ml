from pathlib import Path

import duckdb
import pandas as pd
from relbench import load_dataset

MANUAL_FEATURES_SQL = """
WITH anchors AS (
    SELECT DISTINCT
        a.zone_id,
        z.state_id,
        a.timestamp,
        EXTRACT(year FROM a.timestamp)::INT AS man_year,
        EXTRACT(quarter FROM a.timestamp)::INT AS man_quarter
    FROM task_anchors a
    JOIN zones z ON z.zone_id = a.zone_id
),
ev_zq AS (
    SELECT
        ez.zone_id,
        z.state_id,
        DATE_TRUNC('quarter', e.begin_date_time) AS q_ts,
        EXTRACT(quarter FROM e.begin_date_time)::INT AS q_num,
        COUNT(*) AS n_events,
        COUNT(*) FILTER (WHERE e.total_damage_usd > 0) AS n_dmg_events,
        MAX((e.total_damage_usd > 0)::INT) AS had_dmg,
        COUNT(*) FILTER (WHERE e.magnitude_type = 'EG') AS n_eg
    FROM events e
    JOIN episode_zones ez ON ez.episode_zone_id = e.episode_zone_id
    JOIN zones z ON z.zone_id = ez.zone_id
    GROUP BY 1, 2, 3, 4
),
ev_sq AS (
    SELECT state_id, q_ts, q_num, SUM(n_events) AS st_ev, SUM(n_dmg_events) AS st_dmg_ev
    FROM ev_zq
    GROUP BY 1, 2, 3
),
st_feats AS (
    SELECT
        sa.state_id,
        sa.timestamp,
        COALESCE(SUM(sq.st_dmg_ev) FILTER (WHERE sq.q_num = sa.man_quarter), 0) * 1.0
            / GREATEST(COALESCE(SUM(sq.st_ev) FILTER (WHERE sq.q_num = sa.man_quarter), 0), 1)
            AS man_st_same_q_dmg_ratio,
        COALESCE(SUM(sq.st_dmg_ev * EXP(-DATE_DIFF('day', sq.q_ts, sa.timestamp) / 365.0)), 0.0)
            / GREATEST(COALESCE(SUM(sq.st_ev * EXP(-DATE_DIFF('day', sq.q_ts, sa.timestamp) / 365.0)), 0.0), 1.0)
            AS man_st_ewma_dmg_ratio
    FROM (SELECT DISTINCT state_id, timestamp, man_quarter FROM anchors) sa
    LEFT JOIN ev_sq sq ON sq.state_id = sa.state_id AND sq.q_ts < sa.timestamp
    GROUP BY 1, 2
),
z_places AS (
    SELECT zone_id, COUNT(*) AS n_places FROM places GROUP BY 1
)
SELECT
    a.zone_id,
    a.timestamp,
    a.man_year,
    a.man_quarter,
    COALESCE(SUM(ev.n_dmg_events * EXP(-DATE_DIFF('day', ev.q_ts, a.timestamp) / 365.0)), 0.0) AS man_z_ewma_dmg_ev_1y,
    COALESCE(SUM(ev.n_events * EXP(-DATE_DIFF('day', ev.q_ts, a.timestamp) / 365.0)), 0.0) AS man_z_ewma_ev_1y,
    COALESCE(SUM(ev.had_dmg) FILTER (WHERE ev.q_num = a.man_quarter), 0) * 1.0
        / GREATEST(a.man_year - 2006, 1) AS man_z_same_q_dmg_rate,
    COALESCE(zp.n_places, 0) AS man_z_n_places,
    COALESCE(SUM(ev.n_eg), 0) * 1.0 / GREATEST(COALESCE(SUM(ev.n_events), 0), 1) AS man_z_eg_share,
    COALESCE(sf.man_st_same_q_dmg_ratio, 0.0) AS man_st_same_q_dmg_ratio,
    COALESCE(sf.man_st_ewma_dmg_ratio, 0.0) AS man_st_ewma_dmg_ratio
FROM anchors a
LEFT JOIN ev_zq ev ON ev.zone_id = a.zone_id AND ev.q_ts < a.timestamp
LEFT JOIN z_places zp ON zp.zone_id = a.zone_id
LEFT JOIN st_feats sf ON sf.state_id = a.state_id AND sf.timestamp = a.timestamp
GROUP BY a.zone_id, a.timestamp, a.man_year, a.man_quarter, zp.n_places,
         sf.man_st_same_q_dmg_ratio, sf.man_st_ewma_dmg_ratio
"""


def compute_features(db, anchors: pd.DataFrame) -> pd.DataFrame:
    with duckdb.connect() as con:
        for name, table in db.table_dict.items():
            con.register(name, table.df)
        con.register("task_anchors", anchors.drop_duplicates())
        return con.sql(MANUAL_FEATURES_SQL).df()


hw1_dir = (Path(__file__).resolve().parent / "../../hw-1/output").resolve()
dataset = load_dataset(hw1_dir)
task = dataset.load_task("zone-damage")
out = (Path(__file__).resolve().parent / "hw2_features").resolve()
if out.is_relative_to(hw1_dir):
    raise ValueError("Choose a feature folder outside the HW1 dataset.")
out.mkdir(exist_ok=True)

keys = [task.entity_col, task.time_col]
cols = [
    "man_year",
    "man_quarter",
    "man_z_ewma_dmg_ev_1y",
    "man_z_ewma_ev_1y",
    "man_z_same_q_dmg_rate",
    "man_z_n_places",
    "man_z_eg_share",
    "man_st_same_q_dmg_ratio",
    "man_st_ewma_dmg_ratio",
]
if task.target_col in cols or set(keys) & set(cols):
    raise ValueError("List only the selected features in cols.")

db = dataset.get_db()
train_keys = task.get_table("train").df[keys]
val_keys = task.get_table("val").df[keys]
test_keys = task.get_table("test").df[keys]
all_features = compute_features(db, pd.concat([train_keys, val_keys, test_keys], ignore_index=True))

train_features = train_keys.merge(all_features, on=keys, how="left")
val_features = val_keys.merge(all_features, on=keys, how="left")
test_features = test_keys.merge(all_features, on=keys, how="left")

frames = {"train": train_features, "val": val_features, "test": test_features}
for split, frame in frames.items():
    rows = frame[keys + cols].drop_duplicates()
    if rows.duplicated(keys).any():
        raise ValueError(f"{split} has conflicting values for the same entity and time.")
    path = out / f"{split}.parquet"
    rows.to_parquet(path, index=False)
    print(f"[{split}] {len(rows):,} rows x {len(cols)} features -> {path}")
