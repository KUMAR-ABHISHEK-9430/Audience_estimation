# ECS Fargate for the Python-only steps (generate, estimate, forecast, evaluate). No servers, no load
# balancer, no NAT: each step is a one-off task in the default VPC with a public IP so it can
# pull the image from ECR and reach S3, and a security group that accepts no inbound traffic.

resource "aws_ecr_repository" "pipeline" {
  name                 = var.project
  image_tag_mutability = "MUTABLE"
  force_delete         = true # terraform destroy also deletes the images

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "pipeline" {
  repository = aws_ecr_repository.pipeline.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep only the 3 newest images; storage beyond the free 500 MB costs money."
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 3 }
      action       = { type = "expire" }
    }]
  })
}

resource "aws_ecs_cluster" "main" {
  name = var.project
  setting {
    name  = "containerInsights"
    value = "disabled" # Container Insights is billed per metric; our own metrics are enough
  }
}

resource "aws_cloudwatch_log_group" "ecs" {
  name              = "/ecs/${var.project}"
  retention_in_days = 14
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

resource "aws_security_group" "tasks" {
  name        = "${var.project}-tasks"
  description = "Fargate tasks: outbound HTTPS only (ECR, S3, CloudWatch), nothing inbound."
  vpc_id      = data.aws_vpc.default.id

  egress {
    description = "HTTPS to AWS APIs"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

locals {
  image = "${aws_ecr_repository.pipeline.repository_url}:${var.image_tag}"
  base  = "s3://${aws_s3_bucket.data.id}"
  common_env = [
    { name = "AUDIENCE__PATHS__CURATED", value = "${local.base}/curated" },
    { name = "AUDIENCE__PATHS__RESULTS", value = "${local.base}/results" },
    { name = "AUDIENCE__PATHS__REPORTS", value = "${local.base}/reports" },
    { name = "AUDIENCE__SCALE", value = var.pipeline_scale },
    { name = "AUDIENCE__SEED", value = var.pipeline_seed },
    { name = "AUDIENCE__AWS__PUBLISH_METRICS", value = "true" },
    { name = "AUDIENCE__AWS__REGION", value = var.region },
  ]
  truth_env = [{ name = "AUDIENCE__PATHS__TRUTH", value = "${local.base}/truth" }]
  # Three task definitions, because they need different permissions: generate writes curated/
  # and truth/, estimate and forecast never touch truth/, and only evaluate may read it.
  ecs_tasks = {
    generate = {
      role    = aws_iam_role.ecs_generate.arn
      env     = concat(local.common_env, local.truth_env, [{ name = "AUDIENCE__ATUS__DIR", value = "${local.base}/raw/atus" }])
      command = ["audience.generate"]
    }
    pipeline = { role = aws_iam_role.ecs_pipeline.arn, env = local.common_env, command = ["audience.estimate"] }
    evaluate = {
      role    = aws_iam_role.ecs_evaluate.arn
      env     = concat(local.common_env, local.truth_env)
      command = ["audience.evaluate"]
    }
  }
}

resource "aws_ecs_task_definition" "step" {
  for_each = local.ecs_tasks

  family                   = "${var.project}-${each.key}"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.fargate_cpu
  memory                   = var.fargate_memory
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = each.value.role

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  container_definitions = jsonencode([{
    name        = "step"
    image       = local.image
    essential   = true
    command     = each.value.command # override per run: ["audience.forecast"] etc.
    environment = each.value.env
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.ecs.name
        awslogs-region        = var.region
        awslogs-stream-prefix = each.key
      }
    }
  }])
}
