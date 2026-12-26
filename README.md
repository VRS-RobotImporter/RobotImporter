# Robot Importer

A desktop app that turns a robot CAD model into a folder the VRS / Virtual FTC robot importer (for example BioBuzz) can
load. It works offline (except the optional AI helper), and you don't need to install Blender.

Drop in a STEP file and answer one question at a time. Each one starts with a best guess, and you can always go back.

1. Is this the front?
2. Does it pick up game pieces? Which side do they go in?
3. Does it shoot them? If it has a spinning turret, it aims at your closest bin by itself. If not, which way does it
   shoot, and how far from the hive? Shots are aimed at the raised bin.
4. What's it called?

It only asks about the wheels, or which way is up, if it can't work those out itself. The robot is saved as a folder in
your Downloads. In the game, click **Import** on the robot selection screen and drop the folder in.

| Key | |
|---|---|
| W A S D, Q E | Drive, turn |
| R (hold) | Pick up pollen, up to 4 pieces. The downloaded game (v0.2.0 or newer) shows them inside the robot |
| V (hold) | Shoot |
| F | Drop |

The whole side of the robot picks up pollen, but on the website nectar was left on the floor when tested. Pieces are launched from just above the robot. The game doesn't simulate
rollers or flywheels, so your CAD model doesn't need to have them. **Arms, lifts and turrets don't move yet**: they are
part of the chassis. A turret still aims, but you won't see it turn. You can set those up by hand with the [scripts](docs/scripts.md).

It needs 4 matching wheels on a level rectangle, lined up with the model's axes. It also opens `.zip` (with one model
inside), `.glb`, `.gltf`, `.fbx`, `.obj` and `.blend`.

## Let AI do it (optional)

The button beside the first question hands the whole job to an AI. It looks at your robot, answers every question itself
and makes the game folder while you watch, usually in about a minute. It also handles models the normal steps can't: no
wheels or only some, tilted, the wrong size, parts out of place, or everything fused into one piece. If it gets
something wrong, tell it what in the box on the last screen, or answer the questions yourself.

It needs [Claude Code](https://claude.com/claude-code), installed and signed in, and uses your own Claude account (never
an API key). Claude is sent pictures of the robot and its part names and sizes. It can't see your files or run anything
on your computer: all it can do is look at this robot, repair the copy in the app, and answer.

Nothing else depends on it. Without Claude Code the button is greyed out, and you can even delete `src/robot_importer/ai/`.

## Download

Get the newest version from the [Releases](../../releases) page. Everything it needs is inside: no Python or Blender to install.

- **Windows:** download `RobotImporter-Windows.zip`, right-click it > Extract All, and open `Robot Importer.exe` in the
  extracted folder. Windows may say it "protected your PC", because the program isn't signed: click More info > Run anyway.
- **Linux:** download `RobotImporter-Linux.tar.gz`, extract it, and run `Robot Importer` in the extracted folder.

`robot-import` in the same folder is the command line (see below).

## Run from the source

Install [uv](https://docs.astral.sh/uv/), then in this folder:

```
uv run robot-import
```

The first run downloads the right Python and everything else and uses about 2 GB of disk.

Without a window, for example to convert many robots:

```
uv run robot-import robot.step --front=+Z --pickup front --shoot front --distance far
```

It works out the rest, and tells you if it can't. See `uv run robot-import --help`.

## How it works

| File | What it does |
|---|---|
| `app.py`, `cli.py` | The window and the command line |
| `detect.py` | Finds the wheels from their shape, and which way is up from the mecanum rollers (an X seen from above) |
| `pipeline.py` | Runs each step; Blender's library (`bpy`) runs in a separate process |
| `mechanisms.py` | Adds picking up and shooting to the game folder |
| `checks.py` | Checks the finished folder against the [rules the game needs](docs/scripts.md) |
| `blender/` | The conversion scripts |
| `ai/` | The optional AI helper: `agents.py` runs the AI's program (add others there), `server.py` has the tools it gets, `repair.py` fixes models, `answer.py` checks everything it says, `panel.py` is the side panel |

`unity/RobotColliderPostprocessor.cs` is only for using the `.fbx` output in your own Unity project: copy it into
`Assets/Editor/`.

Run the tests with `uv run pytest`.

To build the downloadable program (Python and Blender included; it appears in `dist/`):

```
uv sync --group build
uv run pyinstaller --noconfirm packaging/robot-importer.spec
```

It can only be built for the system you build it on. Pushing a tag such as `v0.1.0` builds it for Windows and Linux
on GitHub and publishes the release (`.github/workflows/release.yml`).
