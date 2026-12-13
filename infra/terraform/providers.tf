provider "aws" {
  region = var.region
  # Credentials come from an `aws login` session via AWS_PROFILE, never from this repo.

  default_tags {
    tags = {
      project    = var.project
      managed_by = "terraform"
    }
  }
}

data "aws_caller_identity" "current" {}
