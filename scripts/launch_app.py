"""Entry point to launch the local Windows/Desktop 4K Jack AI Mapper GUI."""

from __future__ import annotations

from pathlib import Path

from osu_jack.app_gui import launch_desktop_app


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    launch_desktop_app(project_root=project_root)


if __name__ == "__main__":
    main()
