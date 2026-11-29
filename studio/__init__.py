"""Multi-Modal Content Generator: one brief in, a checked multi-platform campaign out."""
from .pipeline import ALL_PLATFORMS, Brief, CampaignResult, run, save, to_markdown, to_zip

__all__ = ["ALL_PLATFORMS", "Brief", "CampaignResult", "run", "save", "to_markdown", "to_zip"]
