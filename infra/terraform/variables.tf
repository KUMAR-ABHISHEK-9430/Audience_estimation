variable "region" {
  description = "AWS region for every resource."
  type        = string
  default     = "ap-south-1"
}

variable "project" {
  description = "Project tag applied to every resource."
  type        = string
  default     = "audience-estimation"
}

variable "bucket_name" {
  description = "S3 bucket name. Leave empty to use audience-estimation-<account id>-<region>."
  type        = string
  default     = ""
}

variable "athena_bytes_scanned_cutoff" {
  description = "Per-query scan limit for the Athena workgroup, in bytes (minimum 10 MB)."
  type        = number
  default     = 1073741824 # 1 GiB
}

variable "noncurrent_version_expiration_days" {
  description = "Days to keep overwritten or deleted object versions before they expire."
  type        = number
  default     = 30
}

variable "athena_results_expiration_days" {
  description = "Days to keep Athena query result files."
  type        = number
  default     = 7
}

variable "simulation_date_range" {
  description = "First and last date that partition projection covers for date-partitioned tables."
  type        = string
  default     = "2024-01-01,2024-12-31"
}

variable "wheel_path" {
  description = "Path to the built package wheel (python -m build --wheel)."
  type        = string
  default     = "../../dist/audience_estimation-0.1.0-py3-none-any.whl"
}

variable "glue_worker_type" {
  description = "Glue worker type. G.1X = 4 vCPU, 16 GB, 1 DPU."
  type        = string
  default     = "G.1X"
}

variable "glue_number_of_workers" {
  description = "Glue workers (2 is the minimum for a Spark job)."
  type        = number
  default     = 2
}

variable "glue_timeout_minutes" {
  description = "Hard stop for each Glue job run, so a stuck job cannot keep billing."
  type        = number
  default     = 30
}

variable "pipeline_scale" {
  description = "Default --scale passed to the Glue jobs."
  type        = string
  default     = "0.01"
}

variable "pipeline_seed" {
  description = "Default --seed passed to the Glue jobs."
  type        = string
  default     = "42"
}

variable "github_repository" {
  description = "owner/repo allowed to assume the GitHub Actions role via OIDC."
  type        = string
  default     = "KUMAR-ABHISHEK-9430/Audience_estimation"
}

variable "github_owner_id" {
  description = "Numeric id of the repository owner (shown as owner@id in the OIDC token subject)."
  type        = string
  default     = "148673658"
}

variable "github_repository_id" {
  description = "Numeric id of the repository (shown as name@id in the OIDC token subject)."
  type        = string
  default     = "1494716096"
}

variable "glue_extra_python_modules" {
  description = <<-EOT
    Pinned packages Glue 5.0 lacks (it ships numpy 1.26.4, pandas 2.2.2, pyarrow 17.0.0).
    Pinned so every run installs the same versions and pip never upgrades numpy under pandas.
  EOT
  type        = string
  default     = "PyYAML==6.0.2,scikit-learn==1.5.2,lightgbm==4.5.0"
}

variable "image_tag" {
  description = "Tag of the pipeline image in ECR that the Fargate tasks run."
  type        = string
  default     = "latest"
}

variable "fargate_cpu" {
  description = "Fargate task CPU units (1024 = 1 vCPU)."
  type        = number
  default     = 1024
}

variable "fargate_memory" {
  description = "Fargate task memory in MiB (must be valid for the CPU size)."
  type        = number
  default     = 4096
}

variable "alarm_email" {
  description = "E-mail for alarm notifications (empty = alarms only show in the console)."
  type        = string
  default     = ""
}

variable "alarm_min_panel_size" {
  description = "Alarm when the panel has fewer members (about half the 1% panel by default)."
  type        = number
  default     = 100
}

variable "alarm_min_viewing_events" {
  description = "Alarm when the feed has fewer sessions (the 1% sample has about 3 million)."
  type        = number
  default     = 1000000
}

variable "alarm_min_labelled_devices" {
  description = "Alarm when fusion has fewer labelled panel devices than this."
  type        = number
  default     = 100
}

variable "schedule_enabled" {
  description = "Turn the weekly EventBridge schedule on. Off by default: every run costs Glue and Fargate time."
  type        = bool
  default     = false
}

variable "schedule_expression" {
  description = "When the weekly schedule fires (EventBridge Scheduler syntax)."
  type        = string
  default     = "cron(0 6 ? * MON *)" # Mondays 06:00
}

variable "schedule_timezone" {
  description = "Time zone of schedule_expression."
  type        = string
  default     = "Asia/Kolkata"
}
