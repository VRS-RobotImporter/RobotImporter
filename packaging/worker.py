"""robot-import: the packaged importer's command line, and the Python that its Blender steps run in.

The packaged app has no python program, so the importer starts this one instead (see pipeline.python()). Like
python, it runs `robot-import script.py ...`, `robot-import -m module ...` and `robot-import -c code ...`.
Anything else is the importer's own command line: `robot-import --help`.
"""
import runpy
import sys


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["-c"] and len(args) > 1:
        sys.argv = ["-c", *args[2:]]
        exec(compile(args[1], "<string>", "exec"), {"__name__": "__main__"})
    elif args[:1] == ["-m"] and len(args) > 1:
        sys.argv = [args[1], *args[2:]]
        runpy.run_module(args[1], run_name="__main__", alter_sys=True)
    elif args and args[0].endswith(".py"):
        sys.argv = args
        runpy.run_path(args[0], run_name="__main__")
    else:
        from robot_importer.cli import main as cli
        return cli()
    return 0


if __name__ == "__main__":
    sys.exit(main())
