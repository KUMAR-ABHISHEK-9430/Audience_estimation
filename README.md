# Cross-platform audience estimation

How many people in each age, gender and region group watched each show, across TV and
streaming? This project answers that from two imperfect sources:

- a **small, biased panel** of people whose demographics and viewing are known, but who are few,
  skewed older and miss some days;
- a **large digital feed** of device viewing sessions that covers every device but carries no
  demographics, and where one person owns several devices.

The pipeline repairs and weights the panel and learns demographics for digital devices from
the panel's own devices. It then merges devices into people and estimates weekly reach three ways,
with confidence intervals. All data is synthetic but built from real American Time Use Survey
(ATUS) microdata, so the true reach is known and every method is scored against it. Everything
runs on AWS, defined in Terraform.

The full write-up, with assumptions, methods, results and limits, is
[docs/methodology.md](docs/methodology.md).

**Interactive dashboard:** [Tableau Public](https://public.tableau.com/app/profile/kumar.abhishek.ranjan/viz/Cross-platformaudienceestimation/AudienceEstimation). It shows reach by group, estimates against
the truth, and the error before and after weighting.

## Results (1% sample, AWS run)

Reach per show, week and demographic cell (48 cells), scored against the truth
(`reports/ablation.csv`, 28 combinations; best and ranges shown):

| Estimator | Cell relative RMSE | 95% interval coverage | Show-week total relative RMSE |
|---|---|---|---|
| **digital / nearest neighbours / soft** | **0.723** | 0.433 | 0.003 |
| digital / LightGBM / soft | 0.764 | 0.301 | 0.003 |
| digital / LightGBM / hard | 0.854 | 0.027 | 0.003 |
| hybrid (12 combinations) | 1.53 to 1.86 | 0.33 to 0.52 | 0.003 |
| panel (12 combinations) | 1.95 to 2.13 | 0.31 to 0.54 | 0.27 to 0.48 |

- The digital feed, after fusion and the device merge, gives the best cell estimates.
  Soft assignment (spreading each person over likely cells) beats a single hard label.
- A 207-person panel is too small for 48 cells. Raking corrects its age mix: unweighted, 65+
  reach is 73% to 115% too high; after raking it is within 2% to 26%. Raking cannot fix the
  noise of so few people.
- Intervals are too narrow, with coverage of at most 0.54 against 0.95. This is the main known
  weakness ([methodology, section 5](docs/methodology.md#5-limits)).
- Fusion, after merging devices into persons:
  - LightGBM: age 0.431, gender 0.826, region 0.485.
  - Majority class: 0.198, 0.512, 0.373.
  - The merge recovers persons with an adjusted Rand index of 0.951.
- Forecasting next week's reach: last week's value (MAE 71.8) is as good as LightGBM on lags
  (73.1).

![Error per combination](reports/figures/ablation_rmse.png)

## Architecture

```mermaid
flowchart LR
    ATUS[(ATUS files<br/>S3 raw/)] --> GEN
    subgraph SFN[Step Functions state machine]
        GEN[Generate<br/>Fargate] --> W[Weight<br/>Glue] --> I[Impute<br/>Glue]
        GEN --> F[Features<br/>Glue Spark]
        I --> FU[Fuse<br/>Glue]
        F --> FU
        FU --> R[Reach<br/>Glue Spark] --> E[Estimate<br/>Fargate] --> FC[Forecast<br/>Fargate] --> EV[Evaluate<br/>Fargate]
    end
    SCH[EventBridge Scheduler<br/>weekly, disabled] -.-> SFN
    GEN --> CUR[(S3 curated/)]
    GEN --> TRU[(S3 truth/)]
    W & I & FU & R & E & FC --> RES[(S3 results/)]
    TRU -->|evaluate role only| EV
    EV --> REP[(S3 reports/)]
    CUR & RES --> ATH[Athena + Glue Data Catalog] --> CSV[dashboard CSVs] --> TAB[Tableau Public]
    SFN -.metrics.-> CW[CloudWatch metrics + 6 alarms]
```

| Service | Use |
|---|---|
| S3 | One bucket: `raw/`, `curated/`, `results/`, `truth/`, `reports/`, `scripts/`. Versioned, encrypted, public access blocked, lifecycle rules. |
| Glue 5.0 (Flex, 2 workers) | Weight, impute, fuse (pandas) and features, reach (PySpark): the steps that touch the 3-million-row feed or the panel. |
| ECS Fargate + ECR | Generate, estimate, forecast, evaluate from one Docker image. Default VPC, public IP, no inbound traffic, no NAT gateway. |
| Step Functions | Runs the whole pipeline in order, with `.sync` integrations and a retry for interrupted Flex jobs. |
| EventBridge Scheduler | A weekly start, **disabled** by default. |
| Glue Data Catalog + Athena | 31 tables defined in Terraform (no crawlers), partition projection, a workgroup with a 1 GiB scan limit, dashboard views. |
| CloudWatch | Data-quality metrics from every step (feed rows, panel size, weight spread, design effect, labelled devices, null rate) and six alarms. |
| IAM | One least-privilege role per service. Only the evaluate role may read `truth/`; the others have an explicit deny. GitHub Actions uses OIDC, with no stored keys. |

## Run locally

Requires Python 3.11 (and Java 17 for the two Spark steps).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,spark,reports,aws]"

pytest                              # unit tests, doctests and an end-to-end test
ruff check . && ruff format --check .
```

Download the ATUS 2003-2024 multi-year Activity Summary (`atussum-0324.zip`) and ATUS-CPS
(`atuscps-0324.zip`) files from the BLS ATUS data page. Unzip them into `data/raw/atus/`, which
is ignored by git. Then run the steps in order:

```bash
python -m audience.generate --scale 0.01 --seed 42   # data/curated, data/truth
python -m audience.weight                            # results/panel_weights
python -m audience.impute                            # results/panel_viewing_imputed
python -m audience.fuse.features                     # Spark: results/device_features, device_ip_edges
python -m audience.fuse                              # results/device_demographics, device_persons, person_demographics
python -m audience.estimate.digital                  # Spark: results/digital_reach
python -m audience.estimate                          # results/reach_estimates (28 combinations)
python -m audience.forecast                          # results/forecast_backtest, forecast_next_week
python -m audience.evaluate                          # reports/ablation.csv, reports/figures (reads truth/)
```

Every step reads its settings from `src/audience/conf/default.yaml`. Any setting can be overridden with
`AUDIENCE__<SECTION>__<KEY>` environment variables, for example
`AUDIENCE__PATHS__CURATED=s3://bucket/curated`. Paths may be local or `s3://`, and the same
code runs in both places. The Spark steps need Linux or WSL on Windows.

## Run on AWS

Credentials come only from a short-lived `aws login` session, never from access keys.
Terraform and PyArrow read it through a `credential_process` profile:

```ini
# ~/.aws/config
[profile <profile>]
login_session = arn:aws:iam::<account-id>:user/<user>
region = ap-south-1

[profile <profile>-tools]
credential_process = aws configure export-credentials --profile <profile> --format process
region = ap-south-1
```

Creating the IAM roles needs the one-time developer policy in `infra/bootstrap/`.

```bash
aws login --profile <profile>
export AWS_PROFILE=<profile>-tools

python -m build --wheel                     # the Glue jobs install this wheel
cd infra/terraform && terraform init && terraform apply && cd ../..
BUCKET=$(terraform -chdir=infra/terraform output -raw bucket_name)
aws s3 cp data/raw/atus/atussum_0324.dat s3://$BUCKET/raw/atus/
aws s3 cp data/raw/atus/atuscps_0324.dat s3://$BUCKET/raw/atus/
```

Then build the image: run the **Build image** workflow in GitHub Actions. It pushes to ECR
through the OIDC role and needs the repository variable `AWS_ROLE_ARN` to be set. Then start the pipeline:

```bash
aws stepfunctions start-execution \
  --state-machine-arn "$(terraform -chdir=infra/terraform output -raw state_machine_arn)" \
  --input '{}'                                # or {"skip_generate": true} to reuse curated/
```

A run took 26.6 minutes at 1%. Glue Flex waits for spare capacity before each job, so this is
longer than the jobs themselves. Athena checks are in `sql/checks.sql` and `sql/fusion.sql`. The weekly schedule stays off unless
you set `schedule_enabled = true`.

When you are done: `terraform -chdir=infra/terraform destroy`.

## Dashboard

The published dashboard is on [Tableau Public](https://public.tableau.com/app/profile/kumar.abhishek.ranjan/viz/Cross-platformaudienceestimation/AudienceEstimation).

Tableau Public cannot connect to Athena, so the six views in `sql/dashboard.sql` are created in
Athena and exported to CSV:

```bash
python -m audience.evaluate.dashboard        # reports/dashboard/*.csv
```

| View | Shows |
|---|---|
| `dashboard_reach_by_group` | Reach by show, week and demographic group for the best combination of each estimator, with intervals and the truth |
| `dashboard_estimate_vs_truth` | Show-week totals of every combination against the truth |
| `dashboard_weighting_effect`, `dashboard_weighting_by_group` | Panel error before and after raking, overall and per group |
| `dashboard_ablation` | The ablation table |
| `dashboard_forecast` | Forecast backtest against the truth |

## Cost

At the 1% scale the project runs on demand and is destroyed after each session. Nothing runs or
bills while the stack is down. Prices are on-demand in `ap-south-1`, from the AWS price list
(December 2026). Usage is from one full Step Functions run, which took 26.6 minutes end to end.

| Item | Price | One pipeline run (1%) |
|---|---|---|
| Glue Flex, 5 jobs | $0.29 per DPU-hour | 1,233 DPU-seconds (impute 456, reach 248, features 247, fuse 192, weight 90) = **$0.10** |
| Fargate (1 vCPU, 4 GB), 4 tasks | $0.04256 per vCPU-hour + $0.004655 per GB-hour | about 8.4 task-minutes (generate 4.4, estimate 1.8, forecast 1.2, evaluate 1.0) = **$0.01** |
| Step Functions | 4,000 transitions a month free, then $0.0000285 each | under 30 transitions = $0 |
| Athena | $5 per TB scanned | a few MB = under $0.01 |

**About $0.11 per run.** Glue is 90% of it, and impute (MICE) is the largest single job. The
Fargate minutes are measured from the state machine's step times, which include a little
start-up overhead.

| Monthly item | Price | Per month |
|---|---|---|
| Weekly schedule switched on | 4.3 runs × $0.11 | about $0.50 |
| S3 | $0.025 per GB-month | about $0.04 (about 1.4 GB, mostly the raw ATUS files) |
| CloudWatch | $0.30 per custom metric, $0.10 per alarm | $0 inside the free tier of 10 metrics and 10 alarms; $3.00 without it (8 metrics, 6 alarms) |
| ECR | $0.10 per GB-month | under $0.10 (one image, a few hundred MB) |

Kept deployed with the weekly schedule on, the stack costs about **$0.65 a month**, or about
$3.65 without the CloudWatch free tier. There is no NAT gateway, no load balancer and nothing
always on. With the stack destroyed, an idle month costs nothing.

## Repository layout

```
src/audience/        package: generate, impute, weight, fuse, estimate, forecast, evaluate, common
jobs/glue/           Glue entry point that runs one package step
tests/               unit tests, doctests and an end-to-end test on a tiny dataset
infra/terraform/     every AWS resource (tables.json holds the catalog schemas)
infra/bootstrap/     one-time IAM policy for the developer's user
sql/                 Athena checks and dashboard views
docker/              Dockerfile for the Fargate image
docs/                methodology write-up
reports/             ablation table and figures (dashboard CSVs are generated, not committed)
notebooks/           exploration only
```

## Truth isolation

Only `audience.evaluate` reads `truth/`. A unit test fails if any other module does. On AWS,
the Glue role and the estimate/forecast task role carry an explicit deny on `truth/`, so no
other step could read the truth even through a bug.
