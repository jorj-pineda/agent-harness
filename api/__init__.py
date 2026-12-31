from pathlib import Path


def panel_directory(package: Path) -> Path:
    installed = package / "ui"
    return installed if installed.is_dir() else package.parent / "ui"
