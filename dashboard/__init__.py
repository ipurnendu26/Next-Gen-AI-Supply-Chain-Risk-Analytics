"""
dashboard/views package

Contains individual tab views for the Streamlit dashboard:
- Live Analysis
- Historical Data
- What-If Simulation
- Map View
"""

from .app import main_dashboard

__all__ = ["main_dashboard"]
