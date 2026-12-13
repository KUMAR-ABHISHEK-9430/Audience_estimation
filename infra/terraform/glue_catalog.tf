# Glue Data Catalog: the table definitions Athena reads. Defined here instead of with crawlers
# so the schema is reviewed in code, typed exactly, and costs nothing to "discover".
#
# Date-partitioned tables use partition projection: Athena computes partition paths from the
# rules below, so no MSCK REPAIR TABLE or crawler is needed after new data lands.

locals {
  # Table schemas live in tables.json so Terraform and the Python tests share one definition
  # (tests/unit/test_catalog_schema.py checks the generator's Parquet output against it).
  # key = "<database>/<table>"; data location is s3://<bucket>/<database>/<table>/
  tables = jsondecode(file("${path.module}/tables.json"))

  date_projection = {
    "projection.date.type"          = "date"
    "projection.date.range"         = var.simulation_date_range
    "projection.date.format"        = "yyyy-MM-dd"
    "projection.date.interval"      = "1"
    "projection.date.interval.unit" = "DAYS"
  }
  mechanism_projection = {
    "projection.mechanism.type"   = "enum"
    "projection.mechanism.values" = "mcar,mar,mnar"
  }
  method_projection = {
    "projection.method.type"   = "enum"
    "projection.method.values" = "mean,knn,mice,lightgbm,nn" # imputation methods + fusion methods
  }

  estimator_projection = {
    "projection.estimator.type"   = "enum"
    "projection.estimator.values" = "panel,digital,hybrid"
  }

  partition_types = { date = "string", mechanism = "string", method = "string", estimator = "string" }
}

resource "aws_glue_catalog_database" "db" {
  for_each = toset(["curated", "truth", "results"])
  name     = "audience_${each.value}"
  description = {
    curated = "Tables the estimation methods may read."
    truth   = "Ground truth for evaluation only. Methods must not read it."
    results = "Outputs of the pipeline steps (weights, imputations, estimates)."
  }[each.value]
}

resource "aws_glue_catalog_table" "t" {
  for_each = local.tables

  database_name = aws_glue_catalog_database.db[split("/", each.key)[0]].name
  name          = split("/", each.key)[1]
  table_type    = "EXTERNAL_TABLE"

  parameters = merge(
    { classification = "parquet", EXTERNAL = "TRUE" },
    length(each.value.partitions) == 0 ? {} : merge(
      { "projection.enabled" = "true" },
      contains(each.value.partitions, "date") ? local.date_projection : {},
      contains(each.value.partitions, "mechanism") ? local.mechanism_projection : {},
      contains(each.value.partitions, "method") ? local.method_projection : {},
      contains(each.value.partitions, "estimator") ? local.estimator_projection : {},
      {
        "storage.location.template" = join("/", concat(
          ["s3://${aws_s3_bucket.data.id}/${each.key}"],
          [for p in each.value.partitions : "${p}=$${${p}}"],
        ))
      },
    ),
  )

  dynamic "partition_keys" {
    for_each = each.value.partitions
    content {
      name = partition_keys.value
      type = local.partition_types[partition_keys.value]
    }
  }

  storage_descriptor {
    location      = "s3://${aws_s3_bucket.data.id}/${each.key}/"
    input_format  = "org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat"
    output_format = "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat"

    ser_de_info {
      serialization_library = "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe"
    }

    dynamic "columns" {
      for_each = each.value.columns
      content {
        name = columns.value.name
        type = columns.value.type
      }
    }
  }
}
