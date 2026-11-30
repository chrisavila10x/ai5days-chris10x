variable "project_id" {
  description = "Google Cloud project that hosts the podcast studio."
  type        = string
}

variable "region" {
  description = "Region for Cloud Run, Artifact Registry and the site bucket."
  type        = string
  default     = "us-central1"
}

variable "image" {
  description = "Container image (Artifact Registry) for the podcast studio job."
  type        = string
  default     = "us-central1-docker.pkg.dev/PROJECT/latam-podcast/studio:latest"
}

variable "site_bucket_name" {
  description = "Globally unique GCS bucket name that serves the static podcast site."
  type        = string
}
