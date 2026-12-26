"""Project paths shared by the notebooks."""

import pathlib
from typing import Final

PROJ_ROOT: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parents[1]
REPORTS_DIR: Final[pathlib.Path] = PROJ_ROOT / "reports"
FIGURES_DIR: Final[pathlib.Path] = REPORTS_DIR / "figures"
TABLES_DIR: Final[pathlib.Path] = REPORTS_DIR / "tables"
