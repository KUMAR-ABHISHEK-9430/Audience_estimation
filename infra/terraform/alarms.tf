# Data-quality alarms on the custom metrics the steps publish (namespace AudienceEstimation,
# dimension Scale). "Missing data" does not alarm: the pipeline does not run all the time.
# Optional e-mail notifications: set alarm_email (you must confirm the subscription e-mail).

locals {
  scale_dim = { Scale = format("%g", tonumber(var.pipeline_scale)) }
  alarms = {
    panel-too-small = {
      metric = "PanelSize", op = "LessThanThreshold", threshold = var.alarm_min_panel_size
      text   = "The panel shrank below the expected size: estimates will be too noisy."
    }
    feed-too-small = {
      metric = "ViewingEventsRows", op = "LessThanThreshold", threshold = var.alarm_min_viewing_events
      text   = "The digital feed has far fewer sessions than expected: a load probably failed."
    }
    weights-extreme = {
      metric = "WeightMaxOverMean", op = "GreaterThanThreshold", threshold = 5.01
      text   = "A panel weight is more than 5x the mean: trimming failed or the panel is badly skewed."
    }
    design-effect-high = {
      metric = "DesignEffect", op = "GreaterThanThreshold", threshold = 3
      text   = "Weighting costs more than 2/3 of the panel's information (design effect > 3)."
    }
    estimates-have-nulls = {
      metric = "EstimateNullRate", op = "GreaterThanThreshold", threshold = 0
      text   = "Reach estimates contain missing values."
    }
    too-few-labelled-devices = {
      metric = "LabelledDevices", op = "LessThanThreshold", threshold = var.alarm_min_labelled_devices
      text   = "Fusion had too few panel devices to learn from."
    }
  }
}

resource "aws_sns_topic" "alarms" {
  count = var.alarm_email == "" ? 0 : 1
  name  = "${var.project}-alarms"
}

resource "aws_sns_topic_subscription" "alarm_email" {
  count     = var.alarm_email == "" ? 0 : 1
  topic_arn = aws_sns_topic.alarms[0].arn
  protocol  = "email"
  endpoint  = var.alarm_email
}

resource "aws_cloudwatch_metric_alarm" "data_quality" {
  for_each = local.alarms

  alarm_name          = "${var.project}-${each.key}"
  alarm_description   = each.value.text
  namespace           = "AudienceEstimation"
  metric_name         = each.value.metric
  dimensions          = local.scale_dim
  statistic           = "Maximum"
  period              = 3600
  evaluation_periods  = 1
  comparison_operator = each.value.op
  threshold           = each.value.threshold
  treat_missing_data  = "notBreaching"
  alarm_actions       = var.alarm_email == "" ? [] : [aws_sns_topic.alarms[0].arn]
}
