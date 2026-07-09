# Container registry for the API image. CI pushes here after each build.

resource "aws_ecr_repository" "api" {
  name = "${var.project_name}-api"
  # MUTABLE so :latest can be re-pointed by CI. immutable tags are the safer
  # habit for shared prod registries, but for a solo pipeline this is simpler.
  image_tag_mutability = "MUTABLE"

  # free vulnerability scan on every push — no reason not to
  image_scanning_configuration {
    scan_on_push = true
  }

  tags = local.tags
}

# untagged/old layers pile up fast when CI pushes on every merge —
# cap the repo at the 10 most recent images so storage doesn't creep
resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep last 10 images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 10
      }
      action = { type = "expire" }
    }]
  })
}

output "ecr_repository_url" {
  value       = aws_ecr_repository.api.repository_url
  description = "ECR repository URL — use with docker push"
}
