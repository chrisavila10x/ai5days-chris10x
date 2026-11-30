"""LATAM AI Transformation Podcast multi-agent ADK package."""

from latam_podcast.config import PodcastSettings, get_settings
from latam_podcast.secrets import SecretConfigurationError, get_gemini_api_key

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PodcastSettings",
    "get_settings",
    "SecretConfigurationError",
    "get_gemini_api_key",
]
