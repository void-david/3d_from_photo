"""Pytest configuration for backend tests."""
import sys
from pathlib import Path

# Add backend directory to Python path so validation module can be imported
sys.path.insert(0, str(Path(__file__).parent))
