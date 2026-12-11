# The conversion scripts

The app runs these for you. Use them by hand for robots with moving parts (arms, lifts, claws), which the app doesn't
handle yet, or to make a `.blend` / `.fbx` with pivots and colliders for your own Unity project.

Every moving part gets its origin **on its joint axis** and is **parented in joint order** (chassis → lift stage → arm →
claw), so rotating or sliding it in Blender or Unity moves it correctly. These are parented pivots, not an armature,
because Unity robot importers expect one GameObject per moving part. Source files are never overwritten.

Run the commands from `src/robot_importer/blender/` with `uv run python`. For a STEP file, convert it to `.glb` first:

```
uv run python -c "import cascadio; cascadio.step_to_glb('robot.step', 'robot.glb', 0.2, 0.5)"
```

## Steps

1. **Pick the input**: a `.blend`, `.fbx`, `.glb` or `.obj` file, or a folder holding a `robotfile.urdf` plus `.stl` files.
   Put outputs in a new folder.

2. **URDF + STL folders** (VRS / Fusion "Unity exporter" format): the joints are already in the URDF.
   ```
   uv run python pivots.py -- urdf "<robot folder>" "<out folder>/<name> pivoted.blend"
   ```

3. **Any other model**: write a `spec.json`, then run it.
   1. Inspect it:
      ```
      uv run python inspect_model.py -- "<model>" 4
      ```
      This prints the object tree with each group's bounding-box `centre`, `size` and `thin` axis.
   2. Work out **up** and **front**. Drive wheels sit lowest along the up axis. Fusion 360 exports often
      have up = `-Y`. Front is the intake side.
   3. Classify the parts:
      - **Wheels, rollers, flywheels, gears** are discs. They spin about their thin axis, and the bbox centre is on the axle.
        Use `"at": "center"` (the default). Drive wheels get `"type": "wheel"`, with the axis pointing inward
        (+X on the robot's left).
      - **Turrets and turntables** spin about the up axis at the centre of their bearing or big gear.
      - **Lifts and slides** are `"type": "prismatic"` along the slide direction. The position matters less.
      - **Arms and claws** hinge at one end. Use `"end": "-Y"` (the end at the low side of that axis) plus an
        `"inset"` of about half the bar width, or put the pivot where two parts overlap with
        `"at": ["objA", "objB", "objB"]` (each entry is a number or an object whose centre supplies that coordinate).
      - Anything without joint data whose pivot you had to guess gets `"estimated": true`. Check these by eye.
   4. Write the spec. See `examples/turret-bot.json` (explicit coordinates) and `examples/ug-robot.json`
      (centres, ends, overlaps). Field reference:
      - `root`: top object of the robot (it is the chassis)
      - `up`, `front`: axes in the model's own frame, like `"-Y"`
      - `center_on`: the drive wheels. The robot is centred on them, with the ground at their lowest point.
      - `joints[]`, in parent-before-child order. Each joint has:
        - `name`
        - `objects`: the objects that move together
        - `parent`: an earlier joint name, or `chassis`
        - `type`: `revolute`, `wheel` or `prismatic`
        - `axis`: in the model's frame
        - `at`, `end`, `inset`, `limits` (`["lo","hi"]`, in radians or cm; leave empty for free spin), and `estimated`
   5. Run it:
      ```
      uv run python pivots.py -- spec "<model>" "<spec.json>" "<out folder>/<name> pivoted.blend"
      ```
      Add `--no-fbx` to skip the FBX, for example while iterating on a very large model.

4. **Verify.** Each run writes `<out>_pivots.txt` and two renders. Look at both PNGs.
   - In `_pivots.txt`, every wheel, roller and flywheel must say **centre moved ~0 mm** when spun 35°.
     If not, its pivot is off the axle; fix the spec.
   - In `_posed.png`, arms and claws should swing about their joints with no parts flying off.
   - In `_rest.png`, the robot should be upright with its wheels on the ground. If it is on its side, fix `up`.

5. **Colliders** (only for the `.fbx`; the game folder doesn't use them). Run on each pivoted `.blend`:
   ```
   uv run python colliders.py -- "<out folder>/<name> pivoted.blend"
   ```
   This adds convex `UCX_<part>_NN` collider meshes under each pivot, so they move with their part, then re-saves
   the `.blend` and `.fbx`. Look at `<name> pivoted_colliders.png`: openings such as intakes and U-frames should
   stay open. If the colliders are too coarse, re-run with a higher `--res` (64 to 96). If there are too many, use
   `--min-size 0.03`. In Unity, copy `unity/RobotColliderPostprocessor.cs` from this repo into
   `Assets/Editor/`. It turns `UCX_` objects into convex MeshColliders on import.

6. **VRS / Virtual FTC folder** (when the robot goes into a VRS sim such as BioBuzz, which imports
   `robotfile.urdf` + `unitycomp_N.stl`, not FBX):
   ```
   uv run python to_vrs.py -- "<name> pivoted.blend" "<out>/vrs/<name>" --name "<name>" [--exclude "obj;PIVOT branch"]
   ```
   This writes one STL per moving body (mm), joint origins in cm (Y up, front -Z), wheel joints with no STL (the
   importer spawns its own wheels), drive motors frontLeft/backLeft/frontRight/backRight (index 0-3), a motor for each
   free joint and a servo for each limited one. Use `--exclude` for game pieces and for sub-assemblies that aren't
   mounted on the robot. To check it, run `pivots.py -- urdf` on the new folder and look at the render.
   For a VRS folder that has joints but no motors, run `uv run python vrs_motors.py "<folder>"`.
   Rules the BioBuzz importer needs (both scripts follow them, so the folder loads and drives with no hand edits):
   - In the game the robot's front is the file's -Z and its left is -X. The drive motor names assume the opposite:
     index 0 "frontLeft" goes on the wheel at +X +Z, 1 "backLeft" +X -Z, 2 "frontRight" -X +Z, 3 "backRight" -X -Z.
     With the names the right way round, Q and E turn the wrong way. Other motors get index 4 and up, 7 motors at most.
   - Drive wheels at -X are powered `"<joint> - 1"`, those at +X `"<joint> + 1"`. Otherwise the sides fight
     and the robot only twitches.
   - The origin sits between the drive wheels, so each one is in its own quadrant: the game picks each wheel's rollers
     from the sign of its x and z. The original BioBuzz build (2.11.2) has two `WheelScript` bugs that no URDF setting
     fixes: all four mecanum wheels push along the same diagonal, and the brakes never work. `sim/tools/patchGame.mjs`
     in the vrobotsim.online repo patches both in the compiled game; the lasting fix belongs in the Unity project.
   - Picking up and shooting are `<collider>` boxes run by a motor; `mechanisms.py` writes them. They also need
     `patchGame.mjs`: without it the original build can't pick up, shoot, or reopen a saved robot that shoots.
     Box positions and sizes are in mm, and a box's +Z is the robot's back too, but its +X is the robot's **left**. `<store>` goes
     before `<intake>`, every `<condition>` has a `condition` attribute, and only the first `velocity` number is used:
     it is the strength of the push along the box's forward axis (speed in m/s times the ball's mass, 0.002973 kg for
     pollen). `mechanisms.py` works out the angle and strength from the robot's height so that pollen drops into the
     raised bin. A turret has a negative strength and a box that points down: the patched game then aims the shot at the
     closer of the team's two bins. `patchGame.mjs` also keeps imported robots from picking up nectar.
   - `ratio` is a plain integer (`"20"`, not `"20:1"`): the importer parses it with int.TryParse.
   - A `<wheel>` never has an empty `type`; unknown wheels get `type="2:0" offset="+/0"` (mecanum).
   - Don't upload `unitycomp_NcmM.stl` colour meshes to the web importer: they make parseURDF throw a
     NullReferenceException. `to_vrs.py` never writes them; `vrs_motors.py` warns when a folder has them.

Closed-loop joints (a URDF link with two parents): the script keeps the first joint and stores the other in an
`extra_joint` property on the part.

## Output conventions

- Blender: Z up, metres, front = -Y.
- Every pivot has custom properties `joint`, `joint_type`, `axis` (Blender frame), `limit_lower` and `limit_upper`.
  These export to Unity as FBX user properties.
- FBX: Apply Transform, Y up, -Z forward, so objects come into Unity without the -90° X rotation.
