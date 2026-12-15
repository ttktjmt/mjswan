---
icon: octicons/browser-16
---

# Engine API (TypeScript)

The `mjswan` npm package is the browser side of mjswan: MuJoCo physics via WebAssembly,
three.js rendering, and ONNX Runtime Web for the policy and traced MDP terms. The Python
`Builder` bundles it for you, so most users never touch this API.

Reach for it in three cases:

- **embedding** a simulation in an app you already own, with your own UI;
- **loading a build's `manifest.json`** and driving scene/policy switching yourself;
- **authoring custom MDP terms** in TypeScript, with type support.

```bash
npm install mjswan
```

!!! note "Two layers, deliberately separate"
    `createEngine` is **bytes in, snapshot out**: it knows nothing about `manifest.json`
    and never fetches anything. `mjswan/manifest` parses a build's `manifest.json` into a
    catalog of loadable things. Keeping them apart is what lets the same engine serve the
    bundled React app, mjswan Cloud, and your own page.

## `createEngine`

```ts
import { createEngine } from 'mjswan';

const engine = await createEngine(container, { multithreaded: false });

const model = await (await fetch('/my_robots/g1/scene.mjz')).arrayBuffer();
await engine.loadScene({ model });
```

```ts
function createEngine(
  element: HTMLElement,
  options?: CreateEngineOptions,
): Promise<MjswanEngine>
```

A headless, instance-scoped engine rendering into `element`. Multiple instances can
coexist; each owns its own MuJoCo module, scene graph, and RNG state.

### `CreateEngineOptions`

| Option | Type | Default | Description |
|---|---|---|---|
| `multithreaded` | `boolean` | `false` | Load the `mujoco/mt` build. Uses `SharedArrayBuffer`, so it requires [COOP/COEP headers](../guides/deployment.md#cross-origin-isolation-headers-for-multi-threading). |
| `termSeed` | `number` | built-in default | Seed for the single PRNG every traced term's `rand` input comes from. Pass back the value read from `MjswanEngineState.termSeed` to re-run a recorded session. |
| `archive` | `{ maxEntries, maxInflatedBytes, extensions }` | none | For a host that renders `.mjz` archives it did not build. An archive is refused before MuJoCo compiles it when it holds more than `maxEntries` files, inflates to more than `maxInflatedBytes` (counted as it inflates, not read from its directory), or holds a file whose name, the one it is written under, is not a path inside the archive ending in one of `extensions` (lowercase, with the dot). With `archive` set, `loadScene` also refuses a `.mjb` scene, which MuJoCo's binary loader would read unchecked, and leaves the current scene running. |
| `handTracking` | `boolean` | `false` | Starting state of the hand-tracking switch ([`xr.setHandTracking`](#webxr)). When on, a headset's tracked hands enter the simulation as mocap-driven capsules, so a viewer can push and grasp what they see ([details](../guides/embedding.md#hand-tracking-in-vr)). |

!!! note "The one thing the engine does fetch"
    `dist/mjswan.js` resolves its own WebAssembly (MuJoCo's and ORT's) relative to itself
    via `import.meta.url`, so serving the published `dist/` from your own origin is enough:
    no CDN, and `script-src 'self'` covers it.

!!! note "Where inference runs"
    Every inference runs on **wasm** (the policy network and the traced MDP term graphs
    alike), and there is nothing to configure. The engine ships ONNX Runtime's CPU build and
    asks for no other provider. Its WebAssembly is 13.3 MiB against 26.5 MiB for the build
    that adds WebGPU: over the 25 MiB per-file limit hosts such as Cloudflare Pages enforce,
    and spent on a GPU round trip per step that networks this size do not win back. Term
    graphs make the case twice over: a step runs many of them, and every inference in the
    page goes through one serialized queue.

### `MjswanEngine`

Verbs are named for their cost: `loadScene` rebuilds the model, and so does `xr.enter` when
the hand-tracking switch disagrees with it; everything else is live. The verbs that touch
the model (`loadScene`, `setPolicy`, `setMotion`, `setSkin` and that rebuild) run one at a time, in
call order, and `dispose` waits for the one running.

`loadScene` gives MuJoCo an empty file area each time, so no file an earlier model unpacked
is read for the next one's includes or assets. That is all it isolates between loads: a host
that renders documents of different authors gives each document its own engine.

| Member | Signature | Notes |
|---|---|---|
| `loadScene` | `(input: SceneInput) => Promise<void>` | Full model rebuild. |
| `setPolicy` | `(input: PolicyInput \| null) => Promise<void>` | Live; keeps the model loaded. |
| `setSplat` | `(input: SplatInput \| null) => Promise<void>` | Live. |
| `setMotion` | `(name: string \| null) => Promise<boolean>` | Live. Resolves to whether the name was accepted. |
| `setSkin` | `(input: SkinInput \| null) => Promise<void>` | Live; replaces the skin on show, the model untouched. A file that fails to load leaves the scene without one. |
| `calibrateSplat` | `(transform: SplatTransform) => void` | Live splat placement, for a calibration UI. |
| `play` / `pause` / `reset` | `() => void` | Playback. `reset` runs at the next step boundary, as mjlab's viewer calls `env.reset()` (at once while paused): keyframe 0, the reset events, and every manager's reset, terminations included. |
| `camera` | `CameraControls` | `set(partial)`, `get()`, `frame()`, and `setTracking(enabled)`, mjlab's **Track camera** (follow the tracked body). A `CameraView`'s `azimuth` and `elevation` are MuJoCo's: the direction the camera looks. |
| `graphics` | `GraphicsControls` | `set(partial)` and `reset()`: how the scene is drawn, live. See [Graphics](#graphics). |
| `commands` | `CommandControls` | `set(id, value)`, `trigger(id)`. |
| `debugVis` | `DebugVisControls` | `set(id, enabled)` for one drawing, `setEnabled(enabled)` for mjlab's Debug Viz **Enabled** over all of them. See [Debug Viz](#debug-viz). |
| `cameraFeeds` | `CameraFeedControls` | `attach(id, canvas)` draws a camera sensor's images into a canvas and returns the detach; `setFrustum(id, shown)` is mjlab's **Frustum** switch. See [Camera feeds](#camera-feeds). |
| `muscles` | `MuscleControls` | `set(partial)` changes how muscles are drawn, `reset()` returns to the scene's own view. See [Muscles](#muscles). |
| `events` | `EventControls` | `fire(name)` for a `manual` term, `setArmed(name, armed)` for an `interval` one. `setArmed` is that term's `mdp.events` switch, so it is kept by name across policy loads. |
| `mdp` | `MdpControls` | `terminations.set(name, patch)`, `events.set(name, patch)`, `events.trigger(name)` and `clear()`: the viewer's overrides of the running MDP's terminations and events. See [Operating the MDP](#operating-the-mdp). |
| `interaction` | `InteractionControls` | `setMode(id)`, `getMode()`, `setParam(mode, name, value)`, `getParams(mode)`, `cancel()`. See [Pointer interaction](#pointer-interaction). |
| `xr` | `XrControls` | `enter(id)`, `exit()`, `setHandTracking(enabled)`. See [WebXR](#webxr). |
| `pick` | `(clientX, clientY) => PickHit \| null` | The surface under a point of the canvas, and the geom it belongs to. See [Placing a geom](#placing-a-geom). |
| `preview` | `PreviewControls` | `show(input)`, `hide()`: a geom drawn and never simulated; `hit(clientX, clientY)` and `onChange(listener)` for its handles. See [Placing a geom](#placing-a-geom) and [Editing a geom](#editing-a-geom). |
| `getState` | `() => MjswanEngineState` | Current snapshot. |
| `subscribe` | `(listener) => () => void` | Returns an unsubscribe function. |
| `captureThumbnail` | `(opts?: { maxDim?, quality? }) => Promise<Blob>` | JPEG of the current frame. |
| `dispose` | `() => void` | Tear down and free GPU/WASM resources. |

### `MjswanEngineState`

The immutable snapshot pushed to every `subscribe` listener. Build your UI off this.

```ts
interface MjswanEngineState {
  phase: 'running' | 'paused';
  loading: boolean;
  loadingMessage: string | null;
  error: Error | null;
  commands: ReadonlyArray<CommandDescriptor>;
  commandValues: Readonly<Record<string, number>>;
  /** Drawings to toggle, in mjlab's order; empty when the policy has none. */
  debugVis: ReadonlyArray<DebugVisDescriptor>;
  /** `debugVis.setEnabled`'s switch: a drawing shows only while it and its own are on. */
  debugVisEnabled: boolean;
  /** The policy's camera sensors, in its order; empty when it reads none. */
  cameraFeeds: ReadonlyArray<CameraFeedDescriptor>;
  /** `camera.setTracking`'s switch, and the vertical FOV in degrees. */
  camera: { tracking: boolean; fovy: number };
  /** The graphics settings drawn now, every one resolved. */
  graphics: GraphicsSettings;
  /** Which of the shadow, reflection and haze switches change anything in the loaded model. */
  graphicsAvailable: { shadows: boolean; reflections: boolean; haze: boolean };
  /** How muscles are drawn, and how many the model has to draw. */
  muscles: { view: MuscleView; count: number };
  /** Event terms the operator can drive; empty when the scene has none. */
  events: ReadonlyArray<EventDescriptor>;
  /** The loaded MDP's terminations and events, their overrides, and what they did. */
  mdp: MdpState;
  /** Every pointer mode, with whether this scene can run it. */
  interactions: ReadonlyArray<InteractionModeDescriptor>;
  interactionMode: InteractionModeId;
  /** Current parameter values, per mode. */
  interactionParams: Readonly<Record<InteractionModeId, Readonly<Record<string, number>>>>;
  /** The WebXR sessions this device can start. */
  xrSessions: ReadonlyArray<XrSessionDescriptor>;
  /** Null on a device without `immersive-vr`, where no session could track hands. */
  handTracking: HandTrackingDescriptor | null;
  /** The seed in use, so an app recording a session can persist it. */
  termSeed: number;
}
```

`commands` is the generic description of the policy's UI: each `CommandDescriptor` carries
an `id` (`"group:name"`), a `type` of `'slider' | 'checkbox' | 'button'`, a `label`, and
(for a slider) `min` / `max` / `step`, an optional `enabledWhen` naming a gating checkbox,
and an optional `adjustableRange` companion. Render them however you like and drive them
through `engine.commands`.

### Graphics

How a scene is drawn: the manifest's `graphics`, which `buildScene` passes as `SceneInput.graphics`.

```ts
interface GraphicsSettings {
  colorManagement: 'classic' | 'filament';
  toneMapping: ToneMapping;            // Filament only
  exposure: number;                    // Filament only, in stops
  outputColorSpace: 'srgb' | 'linear'; // Filament only
  baseColorType: 'srgb' | 'linear';    // Filament only: how an rgba is read
  shadows: boolean;
  reflections: boolean;
  haze: boolean;                       // drawn only with a skybox
}
```

Both are drawn by three.js. `classic` handles colour as MuJoCo's classic renderer: `rgba`
as written, an sRGB 2D texture decoded and the output not encoded, a cube or skybox as
stored, no tone mapping. `filament` as its Filament renderer: colour managed, tone mapped
and exposed.
`ToneMapping` is every operator three.js has
(`none`, `linear`, `reinhard`, `cineon`, `aces_filmic`, `agx`, `neutral`) and MuJoCo's
`aces` (three's `aces_filmic` at 0.6 of the exposure) and `filmic` (Narkowicz's curve);
`graphics.set` also takes MuJoCo's `pbr_neutral` and `aces_legacy`, which the state reports
as `neutral` and `aces_filmic`. Shadows, reflections and haze are MuJoCo's `mjRND_SHADOW`,
`mjRND_REFLECTION` and `mjRND_HAZE`, on by default. `state.graphicsAvailable` says which
of them the loaded model can draw: shadows need a light that casts them, a reflection the
first opaque plane or box with a `reflectance`, haze an infinite plane and a skybox.

`graphics.set(partial)` changes some settings, ignoring with a warning a value the engine
cannot draw; `graphics.reset()` returns to the scene's own. A change lasts until the next
`loadScene`. A scene loaded with no `graphics` (format 8 and below, or a hand-written
manifest) is drawn with MuJoCo's defaults, `DEFAULT_GRAPHICS`; `TONE_MAPPINGS` lists the
operators for a host's menu. Camera sensors are drawn as mujoco_warp draws them, whatever
the settings: `rgba` as written, textures as stored, no reflection or haze, shadows by the
sensor's `use_shadows`, and the robot a skin hides included. A splat is drawn as captured,
so exposure does not change it.

The bundled app's panel has a **Graphics** section, below Camera Feeds and collapsed at
first: the colour management, tone mapping and exposure under Filament, the three switches,
**Reset**, and **Copy as Python**, which copies the `set_viewer` call for the settings
changed there.

### Debug Viz

What mjlab's viewer draws to show what a policy is doing, one switch per drawing, in its
Debug Viz folder's order. Each `DebugVisDescriptor` is an `id`, the `label` mjlab's
checkbox reads, and whether it is `enabled`:

| `id` | `label` | Draws |
|---|---|---|
| `command:<term>` | The term name capitalized (`Twist`, `Motion`) | The term's `_debug_vis_impl`: a velocity command's arrows, a tracking command's ghost (or body frames in `viz.mode="frames"`), and any drawing a binding's `viz` declares. |
| `sensor:<name>` | The sensor name | A raycast sensor with `debug_vis`: a sphere at each hit, plus the rays and surface normals when its `viz` asks for them. |
| `reward:<term>` | The term name | mjlab's `upright` reward: the fitted terrain normal and the body's up axis, when it rates tilt against terrain sensors. |
| `xray` | `Xray` | The viewer's own switch, listed after the drawings while a skin hides the robot (`hide_robot`): on, the robot is drawn see-through over the skin, to check how the two line up. Off by default. **Enabled** off hides it as it does a drawing, never the skin itself. Its state holds as `setSkin` swaps skins. |

`state.debugVisEnabled` is the folder's **Enabled**. mjlab's **All envs** has no
counterpart: the browser runs one env. The bundled app draws the folder inside mjlab's
**Scene** section, recorded from mjlab at build time (the manifest's `viewer_gui`).

### Muscles

The engine draws the muscles [MyoSuite](https://github.com/MyoHub/myosuite) draws: muscle
actuators on a spatial tendon that starts at a site. `state.muscles.count` is how many the
model has; the bundled app shows its **Muscle** folder, in the Scene section between
Camera and Debug Viz, only when there are some. A `MuscleView` is that folder:

| Field | Values |
|---|---|
| `type` | `normal` (default): the tendon path, as every tendon is drawn. `volumetric`: MyoSuite's tube along it, a fusiform belly with thin tendons. The folder's **Type**. |
| `activationColor` | Colour each muscle by its activation, from `relaxedRgb` to `activeRgb`; a path brightens by the activation's fourth root, as MyoSuite's does. Off (default), a path is a tendon's colour and a tube MyoSuite's anatomical red. The folder's **Activation Color**. |
| `relaxedRgb` | The colour at 0% activation in [0, 1], read as a geom's `rgba` is. `null` (default) takes MyoSuite's for the type: pale red for a tube, dark grey for a path. The folder's **0%**. |
| `activeRgb` | The colour at 100% activation, as `relaxedRgb`; MyoSuite's deep red for a tube, red for a path. The folder's **100%**. |
| `scale` | MyoSuite's `muscle_scale`: multiplies every tube's radius. Default 1. |

`activationColors(view)` gives the two colours a view draws, its own or MyoSuite's, and
`muscleRgbToHex` / `hexToMuscleRgb` convert one for a host's colour input.

A tube keeps the volume MyoSuite gives its muscle, so it thickens as the path shortens;
activation changes only its colour. The shape is fixed at keyframe 0 (`qpos0` without
one), so it does not depend on the pose a scene or policy starts from. A tendon that runs
over pulleys gets a tube per branch, the belly on the first, as MyoSuite draws it. The
tubes are rebuilt every drawn frame; without activation colour their colours are written
only when the view changes.

`muscles.set(partial)` changes the fields it names and keeps the rest; a colour set to
`null` goes back to MyoSuite's. The scene's view (`SceneInput.muscles`, over the default)
holds until then and comes back with `reset()` or the next `loadScene`. A skin that hides
the tendons hides the tubes too. Muscles are drawn only, never simulated.

### Camera feeds

mjlab's viewer shows its camera sensors apart from Debug Viz, in a **Camera Feeds**
folder below **Scene**. The engine keeps the same for a host to draw, one
`CameraFeedDescriptor` per sensor the policy reads:

| Field | Holds |
|---|---|
| `id` | The sensor's name, which `cameraFeeds.attach` and `setFrustum` take. |
| `label` | mjlab's label for the image: the model camera's name and `_rgb` (`robot/wrist_cam_rgb`). |
| `width`, `height` | The image's own size in pixels. |
| `scale` | The whole factor mjlab enlarges the image by: 128 over its longer side, at least 1 (a 64 x 64 image at 2). |
| `frustum` | mjlab's **Frustum** switch, on at first: the camera's frustum drawn in the scene as viser draws it, in light grey 2 px lines, at mjlab's scale of 0.15. |

`cameraFeeds.attach(id, canvas)` sizes the canvas to the image and draws each one the
policy reads into it, the last one held while paused; enlarge it in CSS with
`image-rendering: pixelated`. It is the observation's own render, so the image on show is
exactly what the policy got. A canvas stays attached across a policy load while the new
policy reads a sensor of that name; call the returned detach when it goes.

### Operating the MDP

A browser episode ends on the step a termination fires, as mjlab's does, so a fall resets
before anyone sees why. `engine.mdp` lets whoever watches change that: switch a termination
or event term off, choose what follows a termination's firing, or trigger an event by hand.
The bundled app's panel draws it in its MDP section. A scene's `term_defaults`
(`SceneHandle.set_term_defaults`, which `buildScene` passes as `SceneInput.termDefaults`)
are where every term starts instead of mjlab's.

```ts
engine.mdp.terminations.set('bad_orientation', { onFire: { delay: 2 } });  // keep the fall on screen
engine.mdp.terminations.set('time_out', { enabled: false });               // never time out
engine.mdp.terminations.set('illegal_contact', { onFire: 'freeze' });      // hold the frame it fires on
engine.mdp.terminations.set('illegal_contact', { onFire: { freeze: 3 } }); // hold it 3 s, then go on
engine.mdp.events.set('push_robot', { enabled: false });                   // stop an interval push
engine.mdp.events.trigger('reset_base');                                   // re-randomize now
engine.mdp.clear();                                                        // back to the MDP as built
```

| Term | Off (`enabled: false`) | What follows a firing (`onFire`) | `events.trigger(name)` |
|---|---|---|---|
| termination | Still evaluated and reported; never ends the episode. | `'reset'` (the default): at once, as mjlab's. `{ delay: d }`: the reset lands `d` seconds of episode time after the condition turned true, whatever it does meanwhile; `d` is clamped to 0 to 60, and 0 is `'reset'`. `'freeze'`: the simulation pauses on the step it fired, until a reset ends it and plays: `play`, `reset()`, or switching the term to `'reset'` or a delay (or `clear()`), each landing the reset it owes. `{ freeze: d }`: the same, ended by the engine's own `reset()` after `d` seconds of wall time, clamped as a delay is. | |
| reset event | No write at the reset. | | The write lands mid-episode: at once while paused, else at the end of the control step. |
| interval event | The schedule stops: the same switch as `events.setArmed`. | | As a reset event's; the timer is left alone. |
| manual event | No switch. | | The same as `events.fire`. |

Startup events are not listed: they have run before anyone could reach them.

- `onFire` is one value, so a delay and a freeze never combine. A held reset is latched
  when the term fires: its condition clearing does not cancel it, switching the term off
  does, and a new delay re-times it from the firing. A freeze pauses only on the step a term
  fires: switching a held term to a freeze or `'reset'` lands its reset on the next step. A
  timed freeze counts wall time, since episode time stands still while paused; a new length
  is counted from when it froze, and `pause()` cancels it. Off and a freeze do combine: the
  simulation pauses where the term fires and plays on without a reset.
- While the simulation runs, a trigger lands at the end of the control step, where an
  interval event writes, so it never meets the reset chain's own writes.
- Every time is episode time, `episode_length_buf × timestep × decimation`. It stands still
  while paused, so a delay is the same simulated span on any machine.
- An override is kept by kind and term name for the engine's life, across resets, policy
  loads and scene loads, and a name the loaded MDP lacks applies to the next one that has
  it. `clear()` drops them all. Nothing reaches the document, the URL or the manifest; with
  no override, every termination and event behaves as mjlab's.
- Overrides change the trajectory, and an event switched off draws nothing from the term
  PRNG, so a recorded `termSeed` replays a session only with the same overrides.

`state.mdp` reports what the terms did:

```ts
interface MdpState {
  episode: number;                                        // resets since the engine started
  time: number;                                           // episode time, in seconds
  terminations: ReadonlyArray<TerminationTermDescriptor>; // config order; empty without a policy
  events: ReadonlyArray<EventTermDescriptor>;             // reset, interval and manual terms
  pendingReset: { term: string; at: number } | null;      // the soonest reset a delay holds
  frozenBy: { term: string; at: number; resumesAt: number | null } | null; // the freeze in force
  activity: ReadonlyArray<MdpActivity>;                   // the latest 32, oldest first
}
```

| Type | Fields |
|---|---|
| `TerminationTermDescriptor` | `name`; `timeOut` (mjlab's `time_out`, a truncation rather than a failure); `enabled` and `onFire`, in force; `changed`, whether the operator moved them off the build's default; `active`, its condition at the last control step; `firedAt`, when it last turned true this episode; `resetAt`, when the reset it holds lands. |
| `EventTermDescriptor` | `name`, `label`, `mode` (`'reset'`, `'interval'` or `'manual'`), `enabled`, `changed` (as a termination's), and `firedAt`, when its write last landed this episode. |
| `MdpActivity` | `kind` (`'termination'` or `'event'`), `name`, `what` (`'fired'`, `'frozen'` or `'reset'`), `time`, `off` (a termination that was off, so no reset followed), `byHand` (an event triggered by hand), `episode`, and `seq`, which rises across the engine's life for a host to key on. |

The engine notifies at most every 100 ms and never inside a step, and keeps notifying while
a reset is held, so a countdown to `pendingReset.at` moves. While frozen it sends nothing,
so a host fills a timed freeze's countdown from `frozenBy.resumesAt` (`Date.now()`
milliseconds; null for one that waits for a reset). `frozenBy` clears with the reset that
ends the freeze.

### Pointer interaction

What a press on the canvas does. The set of modes is closed and `state.interactions`
describes it, so a host draws the mode switch and its controls without naming modes itself.
The viewer starts in Pull.

| Mode | `id` | Does | Parameters |
|---|---|---|---|
| View | `view` | Nothing: a press on a body orbits the camera, as one on the sky does. For a scene whose bodies fill the frame. | none |
| Pull | `pull` | Drags a body toward the pointer on a damped spring while the press is held, as MuJoCo Studio does. The arrow thickens with the force. | `stiffness` (1/s², default the model's) |
| Push | `push` | Taps a body to shove it along the inward normal of the face that was hit. | `impulse` (N s, default 10) |
| Grab | `weld` | Carries a body with the pointer; on release it keeps the speed the carry gave it. The cursor shows a closed hand while something is held. | `softness` (s, default 0.02), `torqueScale` (checkbox, default 1) |

Pull's spring is Studio's: `vis.map.stiffness` times the grab point's effective mass, so a
light body and a heavy one move alike for the same drag, and a light one cannot be shaken
apart. `pull.stiffness` sets it; a scene load sets the slider to the model's `<visual><map
stiffness>` (100 unless the model says otherwise). It is capped at 1/control_dt², where a
force held for a control step starts to overshoot.

Each `InteractionModeDescriptor` carries an `id`, a `label`, an `available` flag with a
`reason` when it is false, and a `params` list. A parameter gives `name`, `label`, `unit`,
`type` (`'slider'` or `'checkbox'`, the latter holding 0 or 1), `step`, `default`, and two
ranges: `min` / `max` is what `setParam` clamps to, and `softMin` / `softMax`, when
present, is the narrower span a slider should drag over. The viewer's number box takes
anything inside `min` / `max`, and a value past the slider pins its thumb at the end.

| Parameter | Slider | Accepted |
|---|---|---|
| `pull.stiffness` | 0 to 500 | 0 to 2500 |
| `push.impulse` | 0.1 to 50 | 0.1 to 500 |
| `weld.softness` | 0.004 to 0.2 | the same |

`weld.softness` is the weld's time constant (`eq_solref[0]`): how long the held body
takes to catch up with the pointer, so a larger value carries it on a looser spring.
`weld.torqueScale` is `eq_data[10]`; at 1 the body keeps the pose it was grabbed in, at 0
it hangs from the grab point.

**Input bindings are not configurable, by design.** A press on a body that can move belongs
to the active mode and any other press belongs to the camera, on a mouse and a touchscreen
alike, with nothing bound to hover, a modifier key or a right click. Switching mode is the
only input decision a host makes, through `setMode`. Call `cancel()` before taking the
pointer away (entering an overlay, say) so a held body is let go rather than left under a
force.

`available` is false when the loaded scene cannot run a mode, and `reason` says why. Grab
needs a weld the viewer injects into the scene MJCF, so a scene loaded as a compiled `.mjb`
lacks it, and it is withheld from a policy scene whose model does not namespace its
elements, where one more body would widen a traced graph's input. While the simulation is
paused (by `pause()` or a termination's freeze), every mode but View is unavailable too: each
acts through the physics step, so a press would draw and move nothing. The mode stays
selected, its presses go to the camera, and it acts again once the simulation plays.

### WebXR

The engine draws no button of its own. `state.xrSessions` lists the sessions this device
can start, for the host to draw its buttons from. It is empty on a device with no headset
and in a frame not granted `xr-spatial-tracking`.

| `id` | Session | `label` | Asks for |
|---|---|---|---|
| `vr` | `immersive-vr` | `Enter VR`, then `Exit VR` while it runs | `local-floor`, `bounded-floor`, `layers` |
| `ar` | `immersive-ar` (passthrough) | `Start AR`, then `Stop AR` | `local-floor` |

Call `xr.enter(id)` from the click that asks for the session: the browser grants one only
inside a user gesture. A scene or policy load already running finishes before the session
starts. `xr.exit()` ends it, as does the headset's own menu.

`state.handTracking` is the tracked-hands switch, or `null` on a device that cannot start a
VR session (AR on a phone has no hands to track). The hands are bodies compiled into the
model, so **the switch never rebuilds the model itself**: `xr.setHandTracking(enabled)`
applies at the next scene load, or at `xr.enter` when the model was built the other way.
That rebuild runs after the session is granted and before `enter` resolves; it keeps the
policy, motion, command values, splat and camera, and restarts the simulation as a reset
does. With the switch on, the session also asks for `hand-tracking`.

`available` is false when the loaded scene cannot take the hands, and `reason` says why: a
compiled `.mjb` has no MJCF to add them to, and a policy scene whose model does not
namespace its elements would feed its traced graphs a wider input, the same rule that
withholds [Grab](#pointer-interaction) there. A scene loaded with a policy stays a policy
scene after that policy is cleared, so the policy can come back to the model it was sized
for. The switch stays as set, and applies again on a scene that can take the hands.

### Placing a geom

For a host that adds geoms by pointing at the scene, as mjswan Cloud's Studio does.

`pick(clientX, clientY)` takes a pointer's client CSS pixels as a `PointerEvent` gives them,
and casts MuJoCo's own ray (`mj_ray`) from the camera through that point. It returns the
first geom the ray meets among the groups the viewer draws (0 to 2), or `null` over empty
space and before a scene loads:

```ts
interface PickHit {
  point: [number, number, number];   // MuJoCo world axes: x forward, y left, z up
  normal: [number, number, number];  // the surface's, turned to face the camera
  geom: number;
  body: number;
  name: string;                      // '' for an unnamed geom
  type: GeomType;                    // a primitive's, or 'hfield', 'mesh', 'sdf'
  size: [number, number, number];
  rgba: [number, number, number, number];  // as drawn; alpha 0 is a geom not drawn
  pos: [number, number, number];     // where the geom is now
  quat: [number, number, number, number];  // (w, x, y, z)
}
```

The floor counts, an infinite plane and a height field included. Nothing only drawn does: the
mode gizmos, the preview, a skin or a splat.

`preview.show(input)` draws one primitive geom that is not in the model, built as the
model's geoms are; calling it again moves and reshapes the one on show, and
`preview.hide()` removes it. It casts a shadow, survives a scene load, is not framed by
`camera.frame()`, and neither the pointer modes nor `pick` hit it.

| Field | Type | Notes |
|---|---|---|
| `type` | `'plane' \| 'sphere' \| 'capsule' \| 'ellipsoid' \| 'cylinder' \| 'box'` | MuJoCo's primitive types. A plane is a finite one. |
| `size` | `number[]` | MuJoCo's `size` for the type. |
| `pos` | `[x, y, z]` | World position, MuJoCo axes. |
| `quat` | `[w, x, y, z]` | Optional; the identity. |
| `rgba` | `[r, g, b, a]` | Optional, 0 to 1 each; MuJoCo's geom grey. |
| `handles` | `'size' \| 'turn' \| 'move'` | Optional; none. See [Editing a geom](#editing-a-geom). |
| `replaces` | `number` | Optional: a geom of the model it stands in for. See [Editing a geom](#editing-a-geom). |

An engine before this release has neither member, so a host checks `'pick' in engine` and
keeps a fallback.

### Editing a geom

The preview can carry handles that the pointer drags, so a host resizes, turns and moves a
geom before anything is written to the model.

- `handles: 'size'`: an arrow per spatial `size` entry, along the geom's own axes (x red,
  y green, z blue). Dragging one moves the face under it with the pointer; the opposite face
  stays, and so does the bottom where a radius sets the height too (a sphere, a capsule).
- `handles: 'turn'`: a ring about each of the geom's own axes. Sweeping the pointer round
  the centre turns it about that axis; Shift snaps to 15 degrees.
- `handles: 'move'` (0.12.6): an arrow along each of the world's axes, from the centre.
  Dragging one moves the geom along it; its size and turn stay. An engine before 0.12.6
  draws rings for it, so offer it by version.

A press on a handle belongs to it until released; any other press orbits the camera or goes
to the pointer mode, as before. Handles keep their size on screen and draw over the scene.

```ts
const stop = engine.preview.onChange((geom, done) => {
  // geom: { type, size, pos, quat, rgba }, as the drag has left it; `done` on release
});
engine.preview.hit(event.clientX, event.clientY);  // is the preview, or a handle, there?
```

`replaces: geom` hides the model's own drawing of that geom while the preview shows, so a
host can preview a geom `pick` found with new values. Showing without it, or `hide()`,
brings it back; a scene load ends it, since ids belong to the model.

An engine before this release has no `hit` or `onChange`, and ignores `handles` and
`replaces`.

### Inputs

The engine never fetches. Every asset arrives as `Bytes`: an `ArrayBuffer`, or a
`() => Promise<ArrayBuffer>` thunk if you want it loaded on demand.

=== "SceneInput"

    ```ts
    interface SceneInput {
      model: Bytes;
      modelFormat?: 'mjz' | 'mjb';         // 'mjz' (default) from add_scene(spec=...), 'mjb' from model=
      policy?: PolicyInput | null;
      splat?: SplatInput | null;
      skin?: SkinInput | null;             // a skin posed from the robot; one that fails to load is skipped
      muscles?: Partial<MuscleView> | null; // how muscles are drawn until engine.muscles changes it
      viewer?: ViewerConfig;
      graphics?: GraphicsInput;            // how it is drawn; absent, classic with MuJoCo's defaults
      terrainData?: TerrainData;           // spawn patches the policies' events may draw from
      controlDt?: number;                  // mjlab's timestep * decimation
      plugins?: EnginePlugins;             // scene-scoped custom terms
    }
    ```

=== "PolicyInput"

    ```ts
    interface PolicyInput {
      config: object;                      // the manifest's policy entry merged with its MDP
      onnx: Bytes;                         // the trained network
      graphs?: Record<string, Bytes>;      // "mdp/mdp_0/obs/actor.onnx" → bytes
      motions?: MotionInput[];
      plugins?: EnginePlugins;             // policy-scoped custom terms
    }
    ```

=== "SplatInput"

    ```ts
    interface SplatInput {
      data: Bytes;                         // .spz
      collider?: Bytes;                    // optional collision mesh
      transform?: SplatTransform;
    }
    ```

=== "SkinInput"

    ```ts
    interface SkinInput {
      data: Bytes;                         // .vrm (VRM 0.x or 1.0) or .glb
      config: SkinConfig;                  // one entry of the manifest's scene `skins`
    }
    ```

`graphs` is keyed by the path the config refers to a graph by: the scene-relative
`mdp/<mdp-id>/{obs,term,command,event}/` layout the
[build emits](../guides/how-it-works.md#artifact-layout). Events travel with the policy:
they are part of its MDP, so `setPolicy` swaps them along with everything else. A missing
entry warns and skips that term rather than failing the load. `policyGraphRefs(config)`
enumerates what a config needs, for a caller assembling inputs by hand.

## `mjswan/manifest`

```ts
import { parseManifest, type Catalog } from 'mjswan/manifest';
```

```ts
function parseManifest(manifest: Manifest | string, source: ByteSource, options?: ParseOptions): Catalog
type ByteSource = (relPath: string) => Bytes
interface ParseOptions { remote?: (url: URL) => Bytes }
function documentUrl(base: string | URL, path: string): string
```

Turns a build's `manifest.json` plus a byte source into a typed catalog. `source` maps a
build-relative path (`my_robots/g1/scene.mjz`) to bytes. It is usually a `fetch` wrapper
over the deployment's base URL, but an in-memory resolver works too, which is how a page
can render locally-selected files, or an unpacked `.swn`, without an upload round-trip.
`documentUrl(base, path)` is that URL: `path` under `base`, read as a directory.

The parser refuses a manifest whose `format` is newer than it understands, naming both
values and the document's `version`, and never gates on `version` itself: that is the
release that wrote the document, for a host to pick a matching engine by. It must have a
release's form (`X.Y.Z` or `X.Y.Z-<prerelease>`), or the manifest is refused.

It also refuses, before fetching, a document whose ids or paths leave it: each segment
must be `..` (never above the root) or a name a build writes (letters, digits, `_`, `-`,
then `.`). A splat `url` or a URL `collider_url` must be `http(s)` and is fetched only
through `remote`, which you pass only where the document's author may choose the hosts
your page fetches from; without it, such a splat is left out and such a collider dropped.

The catalog is lazy: nothing is fetched until you call a `build()`.

```ts
const base = 'https://example.com/myapp/';
const bytes = (path: string) => async () =>
  (await fetch(documentUrl(base, path))).arrayBuffer();

const manifest = await (await fetch(documentUrl(base, 'manifest.json'))).text();
const catalog = parseManifest(manifest, bytes);

const project = catalog.projects[0];           // the default project comes first
const scene = project.scenes[0];
await engine.loadScene(await scene.buildScene());          // defaults
await engine.loadScene(await scene.buildScene({ policy: 'locomotion' }));  // by id
```

`buildScene` defaults the policy to the scene's default one; a splat or a skin is loaded
only when named.

| Type | Shape |
|---|---|
| `Catalog` | `{ projects: ProjectCatalog[], pluginsPath?: string }` |
| `ProjectCatalog` | `{ id, name, default, work?, scenes }` |
| `SceneEntry` | `{ id, name, camera?, graphics, splatSection, policies, splats, skins, credits, buildScene(opts?) }` |
| `PolicyEntry` | `{ id, name, default, motions, build() }` |
| `SplatEntry` | `{ id, name, control, transform, build() }` |
| `SkinEntry` | `{ id, name, build() }` |
| `CreditEntry` | `{ component, skin?, vrm?, spdx?, restriction?, copyright?, license?(), notice?() }` |
| `LicenseEntry` | `{ spdx?, restriction?, copyright?, license?(), notice?() }`, a project's `work` |

`credits` are the scene's third-party components and every skin's terms, in manifest
order; `license()` and `notice()` fetch a file's text only when called. An app with its own
UI shows them itself, as the bundled app does in About › Credits.

Every entry carries its `id`: `name2id(name)`, the directory it lives in and the value
the bundled app's `?project=` / `?scene=` / `?policy=` parameters take. `sanitizeName(name)`
is the same function in TypeScript, pinned to the Python one by a shared table of cases,
so a URL written from a display name resolves to the same entry on both sides.

`pluginsPath` is set for a custom-TS build (`uses_custom_js: true`) only: a trusted app
imports that ESM and passes its exports as `EnginePlugins`. mjswan Cloud ignores it (see
[Publishing](../guides/publishing.md)).

### Choosing an engine by `version`

```ts
function isReleaseVersion(version: unknown): version is string
function compareVersions(a: string, b: string): number
function engineUrl(version: string, file?: 'mjswan.js' | 'manifest.js', cdn?: string): URL
```

A host rendering documents from many releases picks the engine by the manifest's
`version`: `engineUrl('0.14.0')` is `https://cdn.jsdelivr.net/npm/mjswan@0.14.0/dist/mjswan.js`,
and it throws for a value that is not a release's. `compareVersions` orders releases as
semver does (`0.14.0-beta.2` < `0.14.0-beta.10` < `0.14.0`).

Like the engine, the parser ships as a standalone ESM (`dist/manifest.js`), so it too can be
imported straight from a CDN.

## Custom MDP term subpaths

When authoring custom terms in TypeScript, import the base classes from subpath exports
rather than relative paths into `node_modules`:

```ts
import { ObservationBase } from 'mjswan/observation';
import { mjcToThreeCoordinate } from 'mjswan/coordinate';
import type { PolicyState } from 'mjswan/types';
```

| Subpath | Contents |
|---|---|
| `mjswan/observation` | `ObservationBase` and observation helpers |
| `mjswan/command` | command term base classes |
| `mjswan/event` | `EventBase` |
| `mjswan/termination` | `TerminationBase` |
| `mjswan/math` | vector/quaternion helpers used by the built-in terms |
| `mjswan/coordinate` | MuJoCo ↔ three.js coordinate conversion |
| `mjswan/scene` , `mjswan/npz` , `mjswan/bytes` | asset loading helpers |
| `mjswan/types` | shared runtime types |

These export TypeScript sources, so your bundler must handle `.ts` in dependencies (Vite
does). Point `ts_src` on an
[`ObservationBinding`][mjswan.ObservationBinding] at the compiled class and the
Python builder injects it into the bundle.

!!! tip "Prefer tracing"
    A custom term is only needed when ONNX tracing genuinely cannot express the logic, and
    it makes the build unpublishable to Cloud. Try a trace-friendly replacement callable
    first; see [How the Build Works](../guides/how-it-works.md#a-term-cannot-be-traced).

## Requirements

| Requirement | Version |
|---|---|
| Node.js | 24+ (for building; the runtime is browser-only) |
| MuJoCo | 3.11.0 (`@ttktjmt/mujoco` 3.11.1, bundled: MuJoCo's own package with the `mjtBool` array fix of [google-deepmind/mujoco#3616](https://github.com/google-deepmind/mujoco/pull/3616), built without debug info), the same version as the Python package's `mujoco` pin |
| Browser | WebAssembly + WebGL2. `SharedArrayBuffer` only for `multithreaded: true`. |

The library build (`dist/mjswan.js`) is a single self-contained ESM: every dependency is
bundled, the MuJoCo and ONNX WASM are co-located next to it, and it runs single-threaded by
default, so it can be loaded cross-origin straight from a CDN without COOP/COEP headers.
