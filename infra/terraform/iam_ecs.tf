# Roles for ECS Fargate. The execution role is used by ECS itself (pull the image, write logs);
# the task roles are what the code inside the container can do.

data "aws_iam_policy_document" "ecs_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }
  }
}

resource "aws_iam_role" "ecs_execution" {
  name               = "${var.project}-ecs-execution"
  description        = "Lets ECS pull the pipeline image and write container logs."
  assume_role_policy = data.aws_iam_policy_document.ecs_trust.json
}

data "aws_iam_policy_document" "ecs_execution" {
  statement {
    sid       = "EcrLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"] # this action has no resource-level permissions
  }
  statement {
    sid       = "PullImage"
    actions   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"]
    resources = [aws_ecr_repository.pipeline.arn]
  }
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.ecs.arn}:*"]
  }
}

resource "aws_iam_role_policy" "ecs_execution" {
  name   = "pull-and-log"
  role   = aws_iam_role.ecs_execution.id
  policy = data.aws_iam_policy_document.ecs_execution.json
}

# --- task role for estimate and forecast: no access to the truth ---------------------------

resource "aws_iam_role" "ecs_pipeline" {
  name               = "${var.project}-ecs-pipeline"
  description        = "Estimate and forecast tasks: read curated/results, write results/reports, never truth."
  assume_role_policy = data.aws_iam_policy_document.ecs_trust.json
}

data "aws_iam_policy_document" "ecs_pipeline" {
  statement {
    sid       = "ListBucket"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [aws_s3_bucket.data.arn]
  }
  statement {
    sid       = "ReadInputs"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.data.arn}/curated/*"]
  }
  statement {
    sid     = "WriteOutputs"
    actions = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = [
      "${aws_s3_bucket.data.arn}/results/*",
      "${aws_s3_bucket.data.arn}/reports/*",
    ]
  }
  statement {
    sid       = "NeverReadTruth"
    effect    = "Deny"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = ["${aws_s3_bucket.data.arn}/truth/*"]
  }
  statement {
    sid       = "Metrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = ["AudienceEstimation"]
    }
  }
}

resource "aws_iam_role_policy" "ecs_pipeline" {
  name   = "pipeline-data-access"
  role   = aws_iam_role.ecs_pipeline.id
  policy = data.aws_iam_policy_document.ecs_pipeline.json
}

# --- task role for evaluate: the only role that may read the truth -------------------------

resource "aws_iam_role" "ecs_evaluate" {
  name               = "${var.project}-ecs-evaluate"
  description        = "Evaluate task: reads truth/ to score the methods; writes results/reports."
  assume_role_policy = data.aws_iam_policy_document.ecs_trust.json
}

data "aws_iam_policy_document" "ecs_evaluate" {
  statement {
    sid       = "ListBucket"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [aws_s3_bucket.data.arn]
  }
  statement {
    sid     = "ReadInputsAndTruth"
    actions = ["s3:GetObject"]
    resources = [
      "${aws_s3_bucket.data.arn}/curated/*",
      "${aws_s3_bucket.data.arn}/truth/*",
    ]
  }
  statement {
    sid     = "WriteOutputs"
    actions = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = [
      "${aws_s3_bucket.data.arn}/results/*",
      "${aws_s3_bucket.data.arn}/reports/*",
    ]
  }
  statement {
    sid       = "Metrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = ["AudienceEstimation"]
    }
  }
}

resource "aws_iam_role_policy" "ecs_evaluate" {
  name   = "evaluate-data-access"
  role   = aws_iam_role.ecs_evaluate.id
  policy = data.aws_iam_policy_document.ecs_evaluate.json
}

# --- task role for generate: reads the raw ATUS files, writes curated/ and truth/ ----------

resource "aws_iam_role" "ecs_generate" {
  name               = "${var.project}-ecs-generate"
  description        = "Generate task: reads raw/atus, writes the synthetic curated/ and truth/ tables."
  assume_role_policy = data.aws_iam_policy_document.ecs_trust.json
}

data "aws_iam_policy_document" "ecs_generate" {
  statement {
    sid       = "ListBucket"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [aws_s3_bucket.data.arn]
  }
  statement {
    sid       = "ReadRawAtus"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.data.arn}/raw/atus/*"]
  }
  statement {
    # The generator creates the truth, so it may write it; no other step can.
    sid     = "WriteCuratedAndTruth"
    actions = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = [
      "${aws_s3_bucket.data.arn}/curated/*",
      "${aws_s3_bucket.data.arn}/truth/*",
    ]
  }
  statement {
    sid       = "Metrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = ["AudienceEstimation"]
    }
  }
}

resource "aws_iam_role_policy" "ecs_generate" {
  name   = "generate-data-access"
  role   = aws_iam_role.ecs_generate.id
  policy = data.aws_iam_policy_document.ecs_generate.json
}
