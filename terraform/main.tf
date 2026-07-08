# Entry point — provider pinning and the tags every resource gets.
# The actual infrastructure lives in ecr.tf / ecs.tf / networking.tf.

terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0" # pin the major — provider v6 tends to move things around
    }
  }

  # local state is fine for a solo project. working with others (or CI),
  # flip this on so state lives in S3 instead of someone's laptop:
  # backend "s3" {
  #   bucket = "your-terraform-state-bucket"
  #   key    = "ddos-detection/terraform.tfstate"
  #   region = "us-east-1"
  # }
}

provider "aws" {
  region = var.aws_region
}

locals {
  # merged into every resource's tags — makes cost explorer and cleanup
  # a whole lot less painful later
  tags = {
    Project     = var.project_name
    Environment = var.environment
    ManagedBy   = "Terraform"
    Owner       = "Vinesh Reddy Kankanalapally"
  }
}
