# GitHub Actions -> AWS without stored keys: GitHub issues a short-lived OIDC token per
# workflow run; AWS trusts tokens only from this repository's main branch.

locals {
  github_owner = split("/", var.github_repository)[0]
  github_repo  = split("/", var.github_repository)[1]
}

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

data "aws_iam_policy_document" "github_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      # GitHub now puts immutable owner and repository ids in the subject
      # (repo:owner@id/name@id:...); older tokens use repo:owner/name:... Both are accepted,
      # and the ids pin the role to this exact repository even if a name is reused later.
      values = [
        "repo:${var.github_repository}:ref:refs/heads/main",
        "repo:${local.github_owner}@${var.github_owner_id}/${local.github_repo}@${var.github_repository_id}:ref:refs/heads/main",
      ]
    }
  }
}

resource "aws_iam_role" "github" {
  name                 = "${var.project}-github"
  description          = "Assumed by GitHub Actions on main to deploy code and start pipeline jobs."
  assume_role_policy   = data.aws_iam_policy_document.github_trust.json
  max_session_duration = 3600
}

data "aws_iam_policy_document" "github_access" {
  statement {
    sid       = "UploadCode"
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.data.arn}/scripts/*"]
  }
  statement {
    sid       = "EcrLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }
  statement {
    sid = "PushImage"
    actions = [
      "ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:CompleteLayerUpload",
      "ecr:InitiateLayerUpload", "ecr:PutImage", "ecr:UploadLayerPart",
    ]
    resources = [aws_ecr_repository.pipeline.arn]
  }
  statement {
    sid       = "RunGlueJobs"
    actions   = ["glue:StartJobRun", "glue:GetJobRun", "glue:GetJobRuns"]
    resources = [for j in aws_glue_job.step : j.arn]
  }
}

resource "aws_iam_role_policy" "github_access" {
  name   = "deploy-and-run"
  role   = aws_iam_role.github.id
  policy = data.aws_iam_policy_document.github_access.json
}
