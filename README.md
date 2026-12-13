# Cross-platform audience estimation

How many people in each age, gender and region group watched each show, across TV and
streaming? This project answers that from two imperfect sources:

- a **small, biased panel** of people whose demographics and viewing are known, and
- a **large digital feed** of device viewing sessions that carries no demographics.

All data is synthetic but built from real American Time Use Survey (ATUS) microdata, so the
true answer is known and every method can be scored against it.

> Status: week 3 of 6. Generator, CI, S3 + Glue Data Catalog + Athena, panel imputation and raking
> (locally and as AWS Glue jobs) are in place.
> Imputation, weighting, fusion, estimation, forecasting, evaluation and the AWS stack follow.
> No results are reported yet; every number that appears here later will come from a run in this repo.

## Pipeline (planned)

1. **Generate** synthetic tables from ATUS (`src/audience/generate/`) - done
2. **Impute** missing panel days: mean, KNN, MICE, LightGBM (`src/audience/impute/`) - done
3. **Weight** the panel to census totals with raking, written from scratch in NumPy (`src/audience/weight/`) - done
4. **Fuse** demographics onto digital devices: nearest-neighbour matching and LightGBM
5. **Estimate** weighted reach per show, week and cell with bootstrap intervals
6. **Forecast** next week's reach with time-based backtesting
7. **Evaluate** bias, RMSE and interval coverage against the truth

## Generated tables

| Location | Table | Grain |
| --- | --- | --- |
| `curated/` | `viewing_events` | one row per device viewing session, partitioned by `date` |
| `curated/` | `device_registry` | one row per device (`device_id`, `device_type`) |
| `curated/` | `shows` | one row per show |
| `curated/` | `panel_members` | one row per panel person, with demographics |
| `curated/` | `panel_devices` | panel members' devices (meters know their own devices) |
| `curated/` | `panel_viewing` | person, show, day minutes on reported days, by `mechanism` (MCAR, MAR, MNAR) and `date` |
| `curated/` | `panel_reporting` | whether each panel person reported each day, by `mechanism` |
| `curated/` | `census_totals` | population counts per age group, gender and region |
| `truth/` | `population` | one row per synthetic person |
| `truth/` | `devices` | device to person link |
| `truth/` | `show_profiles` | parameters that drove the simulation |
| `truth/` | `panel_selection` | each panel member's true selection probability |
| `truth/` | `panel_viewing_complete` | panel viewing before days were dropped |
| `truth/` | `truth_reach` | true weekly reach per show and demographic cell |

Only `audience.evaluate` may read `truth/`. A test (`tests/unit/test_truth_isolation.py`) fails
if any other module does.

## Run locally

Requires Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest                              # unit tests, doctests and an end-to-end test
ruff check . && ruff format --check .
```

### Generate the 1% sample

1. Download the ATUS 2003-2024 multi-year **Activity Summary** (`atussum-0324.zip`) and **ATUS-CPS** (`atuscps-0324.zip`) files from the
   BLS ATUS data page and unzip them into `data/raw/atus/` (this folder is ignored by git).
2. Check the column names against the data dictionaries in that folder.
3. Run:

```bash
python -m audience.generate --scale 0.01 --seed 42
```

Output goes to `data/curated/` and `data/truth/`, with a run manifest at
`data/curated/_manifest.json`.

### Weight and impute the panel

```bash
python -m audience.weight     # results/panel_weights, results/weighting_summary.json
python -m audience.impute     # results/panel_viewing_imputed, results/imputation_scores.csv
```

Both accept `--scale`, `--seed` and `--config`, and read only `curated/` tables.

## Run on AWS (S3 + Athena)

Everything is defined in `infra/terraform/` (region `ap-south-1`, every resource tagged
`project=audience-estimation`): one S3 bucket (versioned, public access blocked, encrypted,
lifecycle rules), Glue Data Catalog databases `audience_curated` and `audience_truth` with one
table per generated dataset (partition projection, no crawlers), and an Athena workgroup with a
1 GiB per-query scan limit. Table schemas live in `infra/terraform/tables.json`, and a test checks
the generator's Parquet output against them.

Credentials come only from a short-lived `aws login` session (AWS CLI 2.32 or newer), never
from access keys. Terraform and PyArrow read it through a `credential_process` profile:

```ini
# ~/.aws/config
[profile <profile>]
login_session = arn:aws:iam::<account-id>:user/<user>
region = ap-south-1

[profile <profile>-tools]
credential_process = aws configure export-credentials --profile <profile> --format process
region = ap-south-1
```

```bash
aws login --profile <profile>
export AWS_PROFILE=<profile>-tools            # PowerShell: $env:AWS_PROFILE = "<profile>-tools"

cd infra/terraform
terraform init
terraform plan -out tfplan
terraform apply tfplan
BUCKET=$(terraform output -raw bucket_name)
cd ../..

# Write the 1% sample straight to S3 (same code as the local run)
AUDIENCE__PATHS__CURATED=s3://$BUCKET/curated \
AUDIENCE__PATHS__TRUTH=s3://$BUCKET/truth \
python -m audience.generate --scale 0.01 --seed 42
```

Then run the queries in `sql/checks.sql` in the `audience-estimation` Athena workgroup.

The panel steps also run as AWS Glue jobs (`audience-estimation-weight`, `audience-estimation-impute`;
Glue 5.0, Flex execution, 2 workers, 30-minute timeout). Terraform uploads the package wheel and
`jobs/glue/run_step.py`, so build the wheel first:

```bash
python -m build --wheel                      # dist/audience_estimation-0.1.0-py3-none-any.whl
cd infra/terraform && terraform apply && cd ../..
aws glue start-job-run --job-name audience-estimation-weight
aws glue start-job-run --job-name audience-estimation-impute
```

The jobs' IAM role can read `curated/`, write `results/`, and is explicitly denied `truth/`.
Creating IAM roles needs the one-time developer policy in `infra/bootstrap/`.

When you are done: `cd infra/terraform && terraform destroy`.

## Configuration

All settings live in `src/audience/conf/default.yaml` (inside the package, so installed copies on AWS have it too). Override any of them with an environment variable
named `AUDIENCE__<SECTION>__<KEY>`, for example:

```bash
AUDIENCE__SCALE=0.05 AUDIENCE__PATHS__CURATED=s3://my-bucket/curated python -m audience.generate
```

Paths may be local or `s3://`; the same code runs in both places. AWS credentials are never stored
in this repo; they come from an `aws login` session.

## Repository layout

```
src/audience/        package code (generate, impute, weight, fuse, estimate, forecast, evaluate, common)
jobs/glue/           Glue job entry points
tests/               unit tests and an end-to-end test on a tiny dataset
infra/terraform/     AWS resources
sql/                 Athena DDL and views
docker/              Dockerfile for the Fargate image
notebooks/           exploration only
reports/             ablation table and figures
config/              settings
```
