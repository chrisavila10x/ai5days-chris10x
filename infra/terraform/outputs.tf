output "site_url" {
  description = "Public URL of the static podcast site bucket (after syncing docs/)."
  value       = "https://storage.googleapis.com/${google_storage_bucket.site.name}/index.html"
}

output "job_name" {
  description = "Cloud Run job that runs the ADK swarm."
  value       = google_cloud_run_v2_job.studio.name
}

output "secret_id" {
  description = "Secret Manager secret that must hold GEMINI_API_KEY."
  value       = google_secret_manager_secret.gemini_api_key.secret_id
}
