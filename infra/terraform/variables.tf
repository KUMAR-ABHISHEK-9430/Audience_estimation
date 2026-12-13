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
