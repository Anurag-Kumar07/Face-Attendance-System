"""Application entry point."""

from __future__ import annotations

from config import ensure_directories
from dashboard import DashboardApp
from database import DatabaseManager
from utils import setup_logging


def main() -> None:
    """Start the desktop attendance application."""
    ensure_directories()
    setup_logging()
    DatabaseManager()
    app = DashboardApp()
    app.mainloop()


if __name__ == "__main__":
    main()
