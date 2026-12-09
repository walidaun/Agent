"""
Shared config for paths and URLs used by routers and agents.
"""
import os

# Backend root (directory containing app/)
_BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Stable data directory — survives server restarts and OS temp-dir cleanups.
_DATA_ROOT = os.path.join(_BACKEND_ROOT, "data")

PLOTS_DIR = os.path.join(_DATA_ROOT, "plots")
UPLOADS_DIR = os.path.join(_DATA_ROOT, "uploads")

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)

# Base URL of this API (for markdown image links in agent replies)
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
