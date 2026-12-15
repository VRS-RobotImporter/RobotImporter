"""Robot Importer: the packaged app's window. A model file given to it (e.g. dropped on it) is opened."""
import sys

from robot_importer.cli import main

if __name__ == "__main__":
    sys.exit(main())
