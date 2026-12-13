# Glue jobs for the panel, feature (Spark) and fusion steps. The code is the installed `audience` wheel; the job script
# only maps job arguments to settings (jobs/glue/run_step.py).

locals {
  wheel_name = basename(var.wheel_path)
  glue_steps = {
    weight   = "Rake panel weights to census totals."
    impute   = "Impute missing panel days (mean, KNN, MICE, LightGBM) and score them."
    features = "Spark: build device behaviour features and device-IP links from viewing_events."
    reach    = "Spark: weekly reach per show and cell from the digital feed and fused demographics."
    fuse     = "Label devices with demographics (nearest neighbours, LightGBM + SHAP) and merge them into persons."
  }
}

resource "aws_s3_object" "wheel" {
  bucket = aws_s3_bucket.data.id
  key    = "scripts/wheels/${local.wheel_name}"
  source = var.wheel_path
  etag   = filemd5(var.wheel_path) # re-upload when the wheel changes
}

resource "aws_s3_object" "glue_entry" {
  bucket = aws_s3_bucket.data.id
  key    = "scripts/glue/run_step.py"
  source = "${path.module}/../../jobs/glue/run_step.py"
  etag   = filemd5("${path.module}/../../jobs/glue/run_step.py")
}

resource "aws_cloudwatch_log_group" "glue" {
  name              = "/aws-glue/jobs/${var.project}"
  retention_in_days = 14 # logs are kept two weeks, then deleted, so they never pile up
}

resource "aws_glue_job" "step" {
  for_each = local.glue_steps

  name        = "${var.project}-${each.key}"
  description = each.value
  role_arn    = aws_iam_role.glue.arn

  glue_version      = "5.0" # Spark 3.5, Python 3.11
  worker_type       = var.glue_worker_type
  number_of_workers = var.glue_number_of_workers
  timeout           = var.glue_timeout_minutes
  max_retries       = 0
  execution_class   = "FLEX" # spare capacity, ~1/3 cheaper; fine for batch jobs that can wait

  command {
    name            = "glueetl"
    script_location = "s3://${aws_s3_bucket.data.id}/${aws_s3_object.glue_entry.key}"
    python_version  = "3"
  }

  default_arguments = {
    "--job-language"                     = "python"
    "--additional-python-modules"        = "${var.glue_extra_python_modules},s3://${aws_s3_bucket.data.id}/${aws_s3_object.wheel.key}"
    "--TempDir"                          = "s3://${aws_s3_bucket.data.id}/scripts/glue-temp/"
    "--enable-continuous-cloudwatch-log" = "true"
    "--continuous-log-logGroup"          = aws_cloudwatch_log_group.glue.name
    "--enable-metrics"                   = "true"
    "--step"                             = each.key
    "--bucket"                           = aws_s3_bucket.data.id
    "--scale"                            = var.pipeline_scale
    "--seed"                             = var.pipeline_seed
  }

  execution_property {
    max_concurrent_runs = 1
  }
}
