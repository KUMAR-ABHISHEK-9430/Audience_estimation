# One Step Functions state machine runs the whole pipeline in order:
#
#   Generate (Fargate) -> [ Weight -> Impute | Features ] (Glue, in parallel)
#   -> Fuse -> Reach (Glue) -> Estimate -> Forecast -> Evaluate (Fargate)
#
# Each step uses a ".sync" integration: Step Functions starts the Glue job or ECS task and
# waits for it to finish, so a step never starts before its inputs exist. An EventBridge
# Scheduler schedule can start it weekly; it is created DISABLED so nothing runs (or costs
# money) unless you turn it on.

locals {
  glue_job_arn = { for k, j in aws_glue_job.step : k => j.arn }

  ecs_network_sfn = {
    AwsvpcConfiguration = {
      Subnets        = data.aws_subnets.default.ids
      SecurityGroups = [aws_security_group.tasks.id]
      AssignPublicIp = "ENABLED"
    }
  }

  # Glue Flex runs on spare capacity and can be interrupted, so a failed Glue step is retried
  # once after two minutes. A real bug fails twice and stops the run.
  glue_retry = [
    { ErrorEquals = ["Glue.ConcurrentRunsExceededException"], IntervalSeconds = 60, MaxAttempts = 3, BackoffRate = 2 },
    { ErrorEquals = ["States.TaskFailed"], IntervalSeconds = 120, MaxAttempts = 1 },
  ]
  ecs_retry = [
    { ErrorEquals = ["ECS.AmazonECSException"], IntervalSeconds = 30, MaxAttempts = 2, BackoffRate = 2 },
  ]

  glue_state = { for k in keys(local.glue_steps) : k => {
    Type       = "Task"
    Resource   = "arn:aws:states:::glue:startJobRun.sync"
    Parameters = { JobName = aws_glue_job.step[k].name }
    Retry      = local.glue_retry
  } }

  ecs_state = { for name, cfg in {
    generate = { task = "generate", module = "audience.generate" }
    estimate = { task = "pipeline", module = "audience.estimate" }
    forecast = { task = "pipeline", module = "audience.forecast" }
    evaluate = { task = "evaluate", module = "audience.evaluate" }
    } : name => {
    Type     = "Task"
    Resource = "arn:aws:states:::ecs:runTask.sync"
    Parameters = {
      Cluster              = aws_ecs_cluster.main.arn
      TaskDefinition       = aws_ecs_task_definition.step[cfg.task].arn
      LaunchType           = "FARGATE"
      NetworkConfiguration = local.ecs_network_sfn
      Overrides            = { ContainerOverrides = [{ Name = "step", Command = [cfg.module] }] }
    }
    Retry = local.ecs_retry
  } }

  pipeline_definition = {
    Comment = "Audience estimation pipeline. Input {\"skip_generate\": true} reuses the data already in S3."
    StartAt = "ShouldGenerate"
    States = {
      ShouldGenerate = {
        Type = "Choice"
        Choices = [{
          And = [
            { Variable = "$.skip_generate", IsPresent = true },
            { Variable = "$.skip_generate", BooleanEquals = true },
          ]
          Next = "PanelAndFeatures"
        }]
        Default = "Generate"
      }
      Generate = merge(local.ecs_state.generate, { ResultPath = null, Next = "PanelAndFeatures" })
      PanelAndFeatures = {
        Type = "Parallel"
        Branches = [
          {
            StartAt = "Weight"
            States = {
              Weight = merge(local.glue_state.weight, { Next = "Impute" })
              Impute = merge(local.glue_state.impute, { End = true })
            }
          },
          {
            StartAt = "Features"
            States  = { Features = merge(local.glue_state.features, { End = true }) }
          },
        ]
        ResultPath = null # keep the execution input; the outputs are in S3
        Next       = "Fuse"
      }
      Fuse     = merge(local.glue_state.fuse, { ResultPath = null, Next = "Reach" })
      Reach    = merge(local.glue_state.reach, { ResultPath = null, Next = "Estimate" })
      Estimate = merge(local.ecs_state.estimate, { ResultPath = null, Next = "Forecast" })
      Forecast = merge(local.ecs_state.forecast, { ResultPath = null, Next = "Evaluate" })
      Evaluate = merge(local.ecs_state.evaluate, { ResultPath = null, End = true })
    }
  }
}

resource "aws_sfn_state_machine" "pipeline" {
  name       = "${var.project}-pipeline"
  role_arn   = aws_iam_role.sfn.arn
  type       = "STANDARD" # 4,000 state transitions a month are free; one run uses about 25
  definition = jsonencode(local.pipeline_definition)
}

# --- IAM: what the state machine may start ------------------------------------------------

data "aws_iam_policy_document" "sfn_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["states.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }
  }
}

resource "aws_iam_role" "sfn" {
  name               = "${var.project}-sfn"
  description        = "Step Functions: start and watch the pipeline's Glue jobs and ECS tasks."
  assume_role_policy = data.aws_iam_policy_document.sfn_trust.json
}

data "aws_iam_policy_document" "sfn" {
  statement {
    sid       = "RunGlueJobs"
    actions   = ["glue:StartJobRun", "glue:GetJobRun", "glue:GetJobRuns", "glue:BatchStopJobRun"]
    resources = values(local.glue_job_arn)
  }
  statement {
    sid       = "RunEcsTasks"
    actions   = ["ecs:RunTask"]
    resources = [for t in aws_ecs_task_definition.step : "${t.arn_without_revision}:*"]
  }
  statement {
    sid       = "WatchEcsTasks"
    actions   = ["ecs:StopTask", "ecs:DescribeTasks"]
    resources = ["*"]
    condition {
      test     = "ArnEquals"
      variable = "ecs:cluster"
      values   = [aws_ecs_cluster.main.arn]
    }
  }
  statement {
    # Running a task means handing it its roles.
    sid     = "PassTaskRoles"
    actions = ["iam:PassRole"]
    resources = concat(
      [aws_iam_role.ecs_execution.arn],
      [for t in aws_ecs_task_definition.step : t.task_role_arn],
    )
  }
  statement {
    # runTask.sync waits for the task through an EventBridge rule that Step Functions manages.
    sid       = "SyncRule"
    actions   = ["events:PutTargets", "events:PutRule", "events:DescribeRule"]
    resources = ["arn:aws:events:${var.region}:${data.aws_caller_identity.current.account_id}:rule/StepFunctionsGetEventsForECSTaskRule"]
  }
}

resource "aws_iam_role_policy" "sfn" {
  name   = "run-pipeline"
  role   = aws_iam_role.sfn.id
  policy = data.aws_iam_policy_document.sfn.json
}

# --- EventBridge Scheduler: weekly start, disabled by default -----------------------------

data "aws_iam_policy_document" "scheduler_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }
  }
}

resource "aws_iam_role" "scheduler" {
  name               = "${var.project}-scheduler"
  description        = "EventBridge Scheduler: start the pipeline state machine."
  assume_role_policy = data.aws_iam_policy_document.scheduler_trust.json
}

resource "aws_iam_role_policy" "scheduler" {
  name = "start-pipeline"
  role = aws_iam_role.scheduler.id
  policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "states:StartExecution", Resource = aws_sfn_state_machine.pipeline.arn }]
  })
}

resource "aws_scheduler_schedule" "weekly" {
  name                         = "${var.project}-weekly"
  description                  = "Weekly pipeline run. DISABLED unless schedule_enabled = true."
  state                        = var.schedule_enabled ? "ENABLED" : "DISABLED"
  schedule_expression          = var.schedule_expression
  schedule_expression_timezone = var.schedule_timezone

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = aws_sfn_state_machine.pipeline.arn
    role_arn = aws_iam_role.scheduler.arn
    input    = jsonencode({ skip_generate = false })
    retry_policy {
      maximum_retry_attempts = 0 # a failed start is not retried; the next week runs anyway
    }
  }
}
