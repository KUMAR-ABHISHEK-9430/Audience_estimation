output "bucket_name" {
  description = "Data bucket; set AUDIENCE__AWS__BUCKET to this."
  value       = aws_s3_bucket.data.id
}

output "curated_uri" {
  value = "s3://${aws_s3_bucket.data.id}/curated"
}

output "truth_uri" {
  value = "s3://${aws_s3_bucket.data.id}/truth"
}

output "athena_workgroup" {
  value = aws_athena_workgroup.main.name
}

output "glue_databases" {
  value = [for d in aws_glue_catalog_database.db : d.name]
}

output "results_uri" {
  value = "s3://${aws_s3_bucket.data.id}/results"
}

output "glue_jobs" {
  value = [for j in aws_glue_job.step : j.name]
}

output "glue_role_arn" {
  value = aws_iam_role.glue.arn
}

output "github_actions_role_arn" {
  description = "Put this in the GitHub workflow (aws-actions/configure-aws-credentials role-to-assume)."
  value       = aws_iam_role.github.arn
}
