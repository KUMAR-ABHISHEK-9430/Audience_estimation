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

output "ecr_repository_url" {
  value = aws_ecr_repository.pipeline.repository_url
}

output "ecs_cluster" {
  value = aws_ecs_cluster.main.name
}

output "ecs_network" {
  description = "Paste into aws ecs run-task --network-configuration."
  value       = "awsvpcConfiguration={subnets=[${join(",", data.aws_subnets.default.ids)}],securityGroups=[${aws_security_group.tasks.id}],assignPublicIp=ENABLED}"
}

output "ecs_task_definitions" {
  value = { for k, t in aws_ecs_task_definition.step : k => t.family }
}

output "state_machine_arn" {
  description = "aws stepfunctions start-execution --state-machine-arn <this>"
  value       = aws_sfn_state_machine.pipeline.arn
}

output "raw_atus_uri" {
  description = "Upload the two ATUS .dat files here before the generate task runs."
  value       = "s3://${aws_s3_bucket.data.id}/raw/atus/"
}

output "schedule_state" {
  value = aws_scheduler_schedule.weekly.state
}
