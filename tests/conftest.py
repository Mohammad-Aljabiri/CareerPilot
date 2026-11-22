"""Pytest configuration for CareerPilot."""

import os

# Prevent huggingface_hub / transformers from attempting network requests during tests
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
