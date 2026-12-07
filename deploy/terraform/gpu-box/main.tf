# One gpu box for the hot path (query + relevance on the gpu + qdrant), one small box that generates load,
# a private bucket for the artifacts, and a budget. The default vpc: no nat gateway, no load balancer,
# nothing that bills while the boxes are gone. Built for a benchmark session, then destroyed.
terraform {
  required_version = ">= 1.9"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.80" }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { project = "search-platform", stack = "gpu-box" }
  }
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
  filter {
    name   = "availability-zone"
    values = [var.availability_zone]
  }
}

# the AWS deep learning base ami: nvidia driver, docker and the nvidia container toolkit already in
data "aws_ssm_parameter" "gpu_ami" {
  name = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
}

data "aws_ssm_parameter" "cpu_ami" {
  name = "/aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id"
}

# ---------------------------------------------------------------- artifacts
resource "aws_s3_bucket" "artifacts" {
  bucket_prefix = "search-platform-artifacts-"
  # a benchmark bucket: destroy empties it, nothing in it is the only copy
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket                  = aws_s3_bucket.artifacts.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# ---------------------------------------------------------------- access: session manager, no ssh
data "aws_iam_policy_document" "assume_ec2" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "box" {
  name_prefix        = "search-platform-box-"
  assume_role_policy = data.aws_iam_policy_document.assume_ec2.json
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.box.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

data "aws_iam_policy_document" "read_artifacts" {
  statement {
    actions   = ["s3:GetObject", "s3:ListBucket"]
    resources = [aws_s3_bucket.artifacts.arn, "${aws_s3_bucket.artifacts.arn}/*"]
  }
}

resource "aws_iam_role_policy" "artifacts" {
  role   = aws_iam_role.box.id
  policy = data.aws_iam_policy_document.read_artifacts.json
}

resource "aws_iam_instance_profile" "box" {
  name_prefix = "search-platform-box-"
  role        = aws_iam_role.box.name
}

# ---------------------------------------------------------------- network
resource "aws_security_group" "gpu_box" {
  name_prefix = "search-platform-gpu-box-"
  vpc_id      = data.aws_vpc.default.id
  # the query service, from the owner's address and the load generator only
  ingress {
    from_port       = 8010
    to_port         = 8010
    protocol        = "tcp"
    cidr_blocks     = [var.owner_cidr]
    security_groups = [aws_security_group.load_generator.id]
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_security_group" "load_generator" {
  name_prefix = "search-platform-loadgen-"
  vpc_id      = data.aws_vpc.default.id
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# ---------------------------------------------------------------- the boxes
locals {
  # the first thing a box does: schedule its own power off
  self_destruct = <<-EOT
    #!/bin/bash
    shutdown -h +${var.max_hours * 60}
  EOT
  # the load generator is a plain ubuntu image: it also needs the aws cli to fetch the benchmark
  load_generator_boot = <<-EOT
    #!/bin/bash
    shutdown -h +${var.max_hours * 60}
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq && apt-get install -y -qq awscli
  EOT
}

resource "aws_instance" "gpu_box" {
  # powers off after max_hours whatever happens, and a power off terminates: a forgotten box cannot
  # run up the bill
  instance_initiated_shutdown_behavior = "terminate"
  user_data                            = local.self_destruct
  ami                                  = data.aws_ssm_parameter.gpu_ami.value
  instance_type                        = var.gpu_instance_type
  subnet_id                            = data.aws_subnets.default.ids[0]
  vpc_security_group_ids               = [aws_security_group.gpu_box.id]
  iam_instance_profile                 = aws_iam_instance_profile.box.name
  # no nat gateway: a public address and the default subnet's internet route reach S3, the image
  # registries and session manager
  associate_public_ip_address = true
  # imds v2 only
  metadata_options {
    http_tokens = "required"
  }
  root_block_device {
    volume_type = "gp3"
    volume_size = 150
    encrypted   = true
  }
  tags = { Name = "search-platform-gpu-box" }
}

resource "aws_instance" "load_generator" {
  # powers off after max_hours whatever happens, and a power off terminates: a forgotten box cannot
  # run up the bill
  instance_initiated_shutdown_behavior = "terminate"
  user_data                            = local.load_generator_boot
  ami                                  = data.aws_ssm_parameter.cpu_ami.value
  instance_type                        = var.load_generator_instance_type
  subnet_id                            = data.aws_subnets.default.ids[0]
  vpc_security_group_ids               = [aws_security_group.load_generator.id]
  iam_instance_profile                 = aws_iam_instance_profile.box.name
  # no nat gateway: a public address and the default subnet's internet route reach S3, the image
  # registries and session manager
  associate_public_ip_address = true
  metadata_options {
    http_tokens = "required"
  }
  root_block_device {
    volume_type = "gp3"
    volume_size = 20
    encrypted   = true
  }
  tags = { Name = "search-platform-load-generator" }
}

# ---------------------------------------------------------------- the spending cap
# a budget only sends mail, it never stops anything, so the real cap is the boxes themselves: each one
# powers off after max_hours and terminates (see user_data). The budget covers the whole account, a
# tag filter only sees a tag after it is activated for cost allocation, which can take a day
resource "aws_budgets_budget" "session" {
  # only with an address to send the alerts to; the self terminating boxes are the hard cap either way
  count        = var.alert_email == "" ? 0 : 1
  name         = "search-platform-gpu-box"
  budget_type  = "COST"
  limit_amount = var.budget_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"
  dynamic "notification" {
    for_each = [50, 100]
    content {
      comparison_operator        = "GREATER_THAN"
      threshold                  = notification.value
      threshold_type             = "PERCENTAGE"
      notification_type          = "ACTUAL"
      subscriber_email_addresses = [var.alert_email]
    }
  }
}
