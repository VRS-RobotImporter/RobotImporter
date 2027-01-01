# Robot Importer

A desktop app that turns a robot CAD model into a folder the VRS / Virtual FTC robot importer (for example BioBuzz) can
load. It works offline (except the optional AI helper), and you don't need to install Blender.

Drop in a STEP file and answer one question at a time. Each one starts with a best guess, and you can always go back.

1. Is this the front?
2. Where will you play: the downloaded game or the website?
3. Does it pick up game pieces? Which side do they go in?
4. Does it shoot them? With one shooter or two, with spinning wheels or a catapult, on a turret or not, which way, and how
   far from the hive? Shots are aimed at the raised bin.
5. Does it have a flip-down bar, or a blocker that slides up? The parts I think move turn orange. Click a part to change that.
6. Can it drive sideways?
7. What's it called?

It only asks about the wheels, or which way is up, if it can't work those out itself. The robot is saved as a folder in
your Downloads. In the game, click **Import** on the robot selection screen and drop the folder in.

| Key | |
|---|---|
| W A S D, Q E | Drive, turn |
| R (hold) | Pick up pollen, up to 4 pieces. The downloaded game (v0.2.0 or newer) shows them inside the robot |
| V (hold) | Shoot |
| G (hold) | Shoot nectar, with two shooters |
| N | Flip the bar down and up |
| B | Slide the blocker up and down |
| F | Drop |

Turrets, flip-down bars, blockers and a second shooter only work in the downloaded game (v0.3.0 or newer). The website's
game can't move them yet, so there a robot has one shooter that shoots one way.

The whole side of the robot picks up pollen, but on the website nectar was left on the floor when tested. Pieces are launched
from just above the robot. The game doesn't simulate rollers or flywheels, so your CAD model doesn't need to have them.

**Names help.** The first guesses come from the names of your parts and their shapes: "intake", "shooter hood", "turret",
"catapult", "carousel", "intake bar arm" and "blocker" are all understood. The hood shows which way it shoots. If there is
none, the app says that it can't tell. It should give the same answers as the
[C# Robot Importer](https://github.com/jweiland1/claudeimporter) does.

**Held pieces in the wrong place?** Import again on the command line with `--held` and a place for each piece: forward, left
and up in mm from the middle of the wheels, such as `--held="60,0,130;60,75,130;60,-75,130;-20,0,130"`.

It needs 4 wheels on a level rectangle (two pairs of different widths are fine), lined up with the model's axes. It also opens `.zip` (with one model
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
uv run robot-import robot.step --front=+Z --distance far
```

It works out the rest, and tells you if it can't. See `uv run robot-import --help`.

## How it works

| File | What it does |
|---|---|
| `app.py`, `cli.py` | The window and the command line |
| `detect.py` | Finds the wheels from their shape, and which way is up from the mecanum rollers (an X seen from above) |
| `pipeline.py` | Runs each step; Blender's library (`bpy`) runs in a separate process |
| `parts.py`, `movers.py` | Look at the parts' names and shapes to find the intake, the shooter and what moves |
| `hold_path.py` | Finds room inside the robot for held pieces |
| `mechanisms.py` | Adds picking up, shooting and the parts that move to the game folder |
| `step_names.py` | Gets the parts' real names when a STEP file only has placeholders |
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

## License

The code in this project is under the [MIT License](LICENSE), (c) 2026 Jonathan Weiland and Joshua Chen.

The downloads also contain [Blender](https://www.blender.org/about/license/), which is under the GNU GPL version 3, so its
rules apply if you share a download or your own build of it. Blender's source code is on
[its website](https://www.blender.org/download/source/). The other parts inside keep their own licenses.
