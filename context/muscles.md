# Muscles

The muscles MyoSuite draws, drawn as MyoSuite draws them: a tube along each tendon path, or the path itself, coloured. They are drawn only, never simulated, and outside the model as a skin is ([skins.md](skins.md)). Python side: `MuscleConfig` (`viewer.py`) and `SceneHandle.set_muscles`; browser side: `core/muscle/`.

## In the engine, not a plugin

- **The engine draws them** from the tendon paths MuJoCo leaves after each forward.
  A render plugin would be author code, which mjswan Cloud does not run ([frontend.md](frontend.md)); a primitive in the engine reaches its viewers as data.

## MyoSuite's selection, names and numbers

- **The muscles are those MyoSuite draws:** muscle actuators on a spatial tendon that starts at a site (`muscleActuators`).
  A model without one has none to draw, and the panel shows no **Muscles** menu.
- **A view takes the names of MyoSuite's `RenderConfig`:** `style` (its `muscles`), `color` (`muscle_color`) and `scale` (`muscle_scale`).
  `detail` is mjswan's own, for a slower device, and so is `rgb`, the uniform colour MyoSuite fixes to one red.
- **The style and the colouring are independent fields:** tubes or paths, each by activation or in `rgb`.
- **The colours are rgba,** read as a geom's are: the tubes through `colorAsRgba` ([frontend.md](frontend.md)), the paths through the tendons' own material.
- **`core/muscle/tubes.ts` ports MyoSuite** (`muscle_tubes.py` and the math of `_write_muscle_tubes`) under its Apache-2.0 license, credited in `NOTICE`.
  A tendon over pulleys gets a tube per branch, the belly on the first, as MyoSuite draws it.
- **Where mjswan wants another look, it is a field of the view,** not a change to the port.
- **The port is held to MyoSuite's own code:** `tests/dump_muscle_fixture.py` records what MyoSuite's functions draw and the commit they came from, and `tubes.test.ts` holds the port to it at 1e-9 m.
  A change in MyoSuite is taken by dumping again from that change.

## The shape at keyframe 0

- **A tube's volume is fixed at keyframe 0,** or `qpos0` without one, where MyoSuite fixes it at the first frame it records.
  A scene or policy may start anywhere, and a random first pose changes a tube's thickness by up to 2.2 times; a standing keyframe and `qpos0` differ by less than 2%.
- **The volume then holds,** so a tube thickens as its path shortens; activation changes only its colour.

## Drawing per frame

- **`Muscles` (`muscles.ts`) is built with the model and disposed with it.**
  After each forward it reads the activations (the control, for a muscle that keeps none) and colours the muscle tendons through the `TendonPaint` that `scene/tendons.ts` draws with, or hides them under their tubes.
- **The tubes are built once per drawn frame,** from the tendon snapshot (`snapshotTendons`), since the loop forwards far more often than frames are drawn.
- **Every muscle's tubes are one mesh.**
  MyoSuite's full body, 416 muscles at 12 ring points, is 160,576 vertices, about 2.4 ms a frame on an Apple silicon laptop.
- **A view change re-colours from the last forward's activations,** so a paused viewer switches at once.
- **A skin that hides the tendons (`hide_tendons`) hides the tubes with them.**

## The scene's view and the viewer's

- **A scene's `muscles` (`set_muscles`, document format 12) is only how it starts.**
  The panel's **Muscles** menu, `?muscles=` and `engine.muscles.set` change the view live, and nothing is written back: `engine.muscles.reset()` and the next scene load return to the scene's own (`SceneInput.muscles`).
- **The view the state hands out is frozen,** so a host cannot change the drawing by writing to it.
- **MyoSuite's anatomical atlas is not a muscle view:** it is drawn as a modelled skin ([skins.md](skins.md)).
