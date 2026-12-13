locals {
  bucket_name = var.bucket_name != "" ? var.bucket_name : "${var.project}-${data.aws_caller_identity.current.account_id}-${var.region}"
  prefixes    = ["raw/", "curated/", "results/", "truth/", "scripts/"]
}

resource "aws_s3_bucket" "data" {
  bucket = local.bucket_name
  # Lets `terraform destroy` empty and delete the bucket (all versions) in one step.
  force_destroy = true
}

resource "aws_s3_bucket_versioning" "data" {
  bucket = aws_s3_bucket.data.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    object_ownership = "BucketOwnerEnforced" # disables ACLs; access is by IAM policy only
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256" # SSE-S3: free, no KMS request charges
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "data" {
  bucket = aws_s3_bucket.data.id

  rule {
    id     = "expire-old-versions"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      noncurrent_days = var.noncurrent_version_expiration_days
    }
    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }

  rule {
    id     = "expire-athena-results"
    status = "Enabled"
    filter {
      prefix = "results/athena/"
    }
    expiration {
      days = var.athena_results_expiration_days
    }
  }

  depends_on = [aws_s3_bucket_versioning.data]
}

# Zero-byte "folder" markers so the layout is visible in the console from day one.
resource "aws_s3_object" "prefix" {
  for_each = toset(local.prefixes)
  bucket   = aws_s3_bucket.data.id
  key      = each.value
  content  = ""
}
