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
