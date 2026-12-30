# prop_plus_price_trainer

Weekly trainer for the PropPlus hedonic LightGBM price model.

Reads `public.ml_features_listings` (refreshed by the backend Workers cron),
trains a LightGBM regressor on `log(price_per_sqm)`, computes global SHAP
feature importance, uploads model artifacts to R2, and records the run in
`public.model_runs`.

## Prerequisites

- Python 3.11
- Populated `.env` (copy from `.env.example`)
- Network reach to Supabase Postgres and Cloudflare R2
- `SUPABASE_DB_URL_READONLY` must authenticate as a login role with membership
  in the `propplus_price_trainer_readonly` Postgres role. The migration grants
  that group role `SELECT` on `public.ml_features_listings` only; create the
  login role with a strong password and grant membership:

```sql
CREATE ROLE propplus_price_trainer_reader LOGIN PASSWORD '<strong password>';
GRANT propplus_price_trainer_readonly TO propplus_price_trainer_reader;
```

## Local run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m src.train --lookback-days 180
```

## Micro-Zone batch

```bash
uv run --env-file .env python -m src.micro_zone_batch
```

The batch reads its environment only; it does not open `.env` by itself.

Posts are read only when `BOT_MGR_DB_URL_READONLY` is set, and only as
`propplus_micro_zone_reader` with its `USING (true)` policies.

A run that read posts is compared with the latest month, up to its own, that has
rows built from posts (`botmgr_sample_size > 0`). Months and rows without posts
in between, such as those of a `--skip-posts` run, do not count. If there is
such a month and this run has no post, nothing is written. A property and
transaction type that keeps under half of its post samples is only warned about.
A table with no row built from posts stops nothing. `--force-delete` overrides
the refusal and the 50% delete guard. It resets nothing: while an older month
still has rows built from posts and no later one does, the next run without a
post is refused again.

A run that computes 0 stat rows logs a `WARNING`, and that alone does not change
the exit status: where the month has no stored row and nothing above refuses the
run, it still ends with 0. An alert that watches the exit status alone misses
it: it has to read the log too.

| Exit status | Meaning |
|---|---|
| 0 | Done: the month's stats are the new ones. A run that did not read posts (`--skip-posts`, or no BotManager URL) leaves rows that hold posts as they were. |
| 1 | An error or a refusal, named in the log. No stats were committed; `h3_res*` backfill batches that had already committed stay. |
| 2 | Bad arguments, including a flag the scheduled runner refuses: nothing was connected to. |
| 3 | The new stats are committed, but some property and transaction type had under half as many new rows as stored ones, so none of its old rows were deleted. The month mixes new and old rows: check the log. A run that did not read posts ends this way only if rows without posts were left that it would have deleted. |

### Scheduled run

`scripts/run-micro-zone-scheduled.sh` is the command for a scheduler. It calls
the batch once from the repo root, never retries, never adds `--force-delete`,
and ends with the batch's exit status. Its last line on stderr says `OK` (0),
`COMMITTED with old rows left` (3: the stats are stored, so do not treat it as
exit 1) or `FAILED` (anything else). Arguments replace the whole default
command, `uv run python -m src.micro_zone_batch`. This repo installs no
schedule for it.

It does not start the batch in these cases:

- an argument is `--force-delete` or `--skip-posts`, or an abbreviation of one
  (exit 2);
- `BOT_MGR_DB_URL_READONLY` is missing or empty, so the run would use listings
  only (exit 1);
- `uv` fails, or cannot read the env file in full (exit 1; `uv`'s message is
  not shown, because it can quote a line of the file).

It needs `uv`. The env file is `.env` in the repo root, or the one `UV_ENV_FILE`
names, read by `uv run`: a variable that is already set, even to nothing, wins
over the file. Single-quote a value that holds `$`, or `uv` expands it.

## Docker

```bash
docker build -t propplus-price-trainer .
docker run --rm --env-file .env propplus-price-trainer
```

## Hetzner deploy (systemd)

```bash
# place repo at /opt/propplus/prop_plus_price_trainer
sudo cp systemd/propplus-price-trainer.service /etc/systemd/system/
sudo cp systemd/propplus-price-trainer.timer   /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now propplus-price-trainer.timer
```

Timer fires `Mon 04:00 UTC`. The Workers cron refreshes the materialized view
at `03:00 UTC Mon`, leaving a one-hour buffer before training reads
`public.ml_features_listings`.

## Success criteria

- R2 object at `models/hedonic-lightgbm/<version>/model.txt`
- New row in `public.model_runs` for the run

## Artifacts (per version)

- `models/hedonic-lightgbm/<version>/model.txt` / `model.onnx` — median (P50) model
- `models/hedonic-lightgbm/<version>/model_p10.{txt,onnx}` / `model_p90.{txt,onnx}` — quantile models for price intervals
- `models/hedonic-lightgbm/<version>/feature_schema.json` — ordered feature list
- `models/hedonic-lightgbm/<version>/district_rank.json` / `project_rank.json` / `developer_rank.json` — rank encoders (unseen key → 0)
- `models/hedonic-lightgbm/<version>/shap_global.json` — mean(|SHAP|) by feature

## Training behavior

- **Features**: numeric pass-through incl. raw `lat`/`lng`; smoothed
  target-rank encoders for `district_code`, `project_id`, and
  `developer_name` (fitted on the train fraction only).
- **Quantiles**: three models are trained — median (`regression_l1`) plus
  P10/P90 (`quantile`). Holdout interval coverage (target ≈ 0.80) is stored
  in `model_runs.notes.interval_coverage_p10_p90`.
- **Segment metrics**: holdout MAE/MAPE per `province_code|property_type_id`
  (segments with ≥30 holdout rows) stored in
  `model_runs.notes.segment_metrics`.

- **Outlier trimming**: rows outside the 1st–99th percentile of
  `price_per_sqm` are dropped before training (skipped under 100 rows).
- **Early stopping**: up to 2000 trees, stopping on a time-ordered
  validation tail of the train split (`early_stopping_rounds=50`).
- **District rank**: computed from the train fraction only (no holdout
  leakage), smoothed toward the global median for low-count districts.
  Districts unseen in the train fraction map to rank `0`.
- **Quality gate**: aborts without uploading if overall `eval_mae` regresses
  more than 5% vs the latest `model_runs` row, or if any large segment
  (≥100 holdout rows in both runs) regresses more than 15%. Smaller segment
  regressions >10% are logged as warnings. Override with
  `--skip-quality-gate` (first run / recovery) or tune with
  `--max-mae-regression`.
- **ONNX parity check**: booster and ONNX predictions are compared on a
  sample (including NaN rows) before upload, for all three models;
  mismatch aborts the run.

### ⚠️ Serving contract change (NaN landmarks)

Missing landmark distances are now `NaN` instead of the `99999` sentinel.
**The Node inference service must send `NaN` (not 99999) for missing
`dist_*_m` features** for models trained after this change. Old models in
R2 still expect the sentinel — key off the model version.
