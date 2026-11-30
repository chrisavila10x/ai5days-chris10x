resource "google_project_service" "apis" {
  for_each = toset([
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com",
    "storage.googleapis.com",
  ])
  service            = each.key
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "studio" {
  location      = var.region
  repository_id = "latam-podcast"
  format        = "DOCKER"
  depends_on    = [google_project_service.apis]
}

resource "google_service_account" "studio" {
  account_id   = "latam-podcast-studio"
  display_name = "LATAM AI podcast studio (runtime identity)"
}

resource "google_storage_bucket" "site" {
  name                        = var.site_bucket_name
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false

  website {
    main_page_suffix = "index.html"
  }
}

resource "google_storage_bucket_iam_member" "studio_writer" {
  bucket = google_storage_bucket.site.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.studio.email}"
}

resource "google_cloud_run_v2_job" "studio" {
  name     = "latam-podcast-studio"
  location = var.region

  template {
    template {
      service_account = google_service_account.studio.email
      timeout         = "3600s"

      containers {
        image = var.image
        args  = ["--output-dir", "/tmp/site", "--auto-approve-hitl"]

        env {
          name  = "GOOGLE_GENAI_USE_VERTEXAI"
          value = "FALSE"
        }

        # The API key is injected from Secret Manager at runtime; never stored in code.
        env {
          name = "GEMINI_API_KEY"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.gemini_api_key.secret_id
              version = "latest"
            }
          }
        }
      }
    }
  }

  depends_on = [google_secret_manager_secret_iam_member.studio_accessor]
}
