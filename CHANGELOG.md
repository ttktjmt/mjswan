# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **mjlab's learned actuators run in the browser** (`LearnedMlpActuatorCfg`), their network traced and their joint histories kept.
  A law may now hold dense layers, reshapes and state (the MDP entry's `state_fields`), which a reset empties. ([#266](https://github.com/ttktjmt/mjswan/pull/266))
- **A `register_*` name no term looks up warns after the build**, once, naming the closest name the build did look up.
  The registries are the process's, so a script that builds several apps registers a name for a later build after the earlier one. ([#266](https://github.com/ttktjmt/mjswan/pull/266))
- **Muscles drawn as MyoSuite draws them** (document format 12): tendon paths or volume-keeping tubes, coloured by activation.
  `SceneHandle.set_muscles` sets how a scene starts; the Scene section's **Muscle** folder and `engine.muscles` change it. ([#273](https://github.com/ttktjmt/mjswan/pull/273))
- **Cloth, ropes and soft bodies are drawn**: MJCF's `<deformable>` flexes and skins, as MuJoCo's own renderer draws them.
  A skin bound to a cloth's vertex bodies shows a finer cloth than the one simulated. ([#300](https://github.com/ttktjmt/mjswan/pull/300))

### Changed

- **`pyproject.toml` no longer pins uv** (`required-version`), so project commands run under whichever uv is installed.
  CI still installs one checked release, its version and checksum named in every workflow. ([#264](https://github.com/ttktjmt/mjswan/pull/264))
- **A scene with no camera set opens as in MuJoCo's own viewer**, framed to its model's size instead of from 4 m.
  `ViewerConfig`'s camera fields are None until set, and the build takes each unset one from the model. ([#283](https://github.com/ttktjmt/mjswan/pull/283))

### Fixed

- **`add_policy_wandb` with several runs gives each run's policies that run's tracking motion.**
  Converting checkpoints attached the first run's clip to every run. ([#289](https://github.com/ttktjmt/mjswan/pull/289))
- **`add_policy_wandb` adds every checkpoint of runs trained from scratch**, where the second run lost each one named like the first's.
  They are renamed as in `add_policy`, and only a resumed run's repeated step is skipped. ([#298](https://github.com/ttktjmt/mjswan/pull/298))
- **`set_notice()` and `add_attribution()` accept a one-line notice over 255 bytes.**
  It raised `File name too long` on Linux and macOS. ([#287](https://github.com/ttktjmt/mjswan/pull/287))
- **The GPL-3.0 text is identified as `GPL-3.0-only`**, not AGPL.
  LGPL-3.0 is now `LGPL-3.0-only`, and a BSD text with "the names of" is BSD-3-Clause. ([#286](https://github.com/ttktjmt/mjswan/pull/286))
- **The CC 3.0 texts are identified by their SPDX ids**, not as `LicenseRef-custom`.
  `publish` now warns about the NC, SA and ND ones, as it does for 4.0. ([#296](https://github.com/ttktjmt/mjswan/pull/296))
- **`build()` in a notebook no longer writes to a temporary directory.**
  In Jupyter the app goes to the current directory, and in marimo beside the notebook. ([#285](https://github.com/ttktjmt/mjswan/pull/285))
- **`add_splat(collider_url=...)` bundles a local collider file** into the app.
  The build wrote the local path to the manifest without the file, so the app could not load it. ([#288](https://github.com/ttktjmt/mjswan/pull/288))
- **Surfaces a few millimetres apart no longer flicker when seen from afar.**
  The orbit camera's near plane was fixed at 1 mm; it is now MuJoCo's `znear` scaled by the camera's distance, MuJoCo's own value at its opening view. ([#280](https://github.com/ttktjmt/mjswan/pull/280))
- **A looping tracking clip restarts within the episode at its end**, as mjlab's motion command does, not with an environment reset.
  Its random start offset now lands before any step reads the pose. ([#290](https://github.com/ttktjmt/mjswan/pull/290))
- **`sampling_mode="adaptive"` starts a tracking clip within the clip**, as mjlab's does, where it always started at frame 0. ([#290](https://github.com/ttktjmt/mjswan/pull/290))
- **A tracking command that serves the frame its reset wrote no longer plays one frame ahead**: the build finds it by running it.
  Rebuild to pick it up; `hold_reset_frame` on the config still works. ([#290](https://github.com/ttktjmt/mjswan/pull/290))
- **mjlab builds work with mjviser 0.0.16**, which failed reading the camera count of the recorder's stand-in model.
  The `mjlab` extra caps mjviser below 0.0.17, which installs a second `mujoco`. ([#262](https://github.com/ttktjmt/mjswan/pull/262))
- **`joint_pos_biased` carries the encoder bias when joint names have an entity prefix** (`robot/...`), as an mjlab task's do.
  A policy switch now changes it too. ([#291](https://github.com/ttktjmt/mjswan/pull/291))
- **A termination default for a term fused with others no longer warns.**
  The default always applied; only the warning was wrong. ([#262](https://github.com/ttktjmt/mjswan/pull/262))
- **A height scan on a heightfield sees its surface alone**, as mjlab's sensor does, not the base and sides under it. ([#292](https://github.com/ttktjmt/mjswan/pull/292))
- **A skin stands on the floor, not on the robot's own geoms** under it. ([#292](https://github.com/ttktjmt/mjswan/pull/292))
- **An actuator's joints take the names the scene's model gives them**, not a prefix guessed from the policy's joint names.
  A term on a second entity beside a `robot/...` policy no longer stops it loading; a joint the model lacks fails the build. ([#266](https://github.com/ttktjmt/mjswan/pull/266))
- **Interval events run before a step's reset and command update**, and timers start from their new draw, as in mjlab. ([#293](https://github.com/ttktjmt/mjswan/pull/293))
- **A reset or event asked for by hand runs between control steps**, and `play()` waits for one asked for while paused. ([#293](https://github.com/ttktjmt/mjswan/pull/293))
- **A skybox draws all six faces on Firefox for Android**, where a face could come out black or show another face's image.
  A cube texture's faces now reach WebGL as bytes, with no 2D canvas between. ([#275](https://github.com/ttktjmt/mjswan/pull/275))
- **The robot no longer jumps to its zero pose when a policy that randomized the model is switched**, nor after a mass randomization in an old document. ([#294](https://github.com/ttktjmt/mjswan/pull/294))
- **A texture over the GPU's size limit is drawn, shrunk to that limit**, where a 2D one drew black.
  Each pixel is the mean of the area it covers, and the browser console names the texture shrunk. ([#278](https://github.com/ttktjmt/mjswan/pull/278))
- **An observation's delay runs in the browser** (document format 12), as mjlab applies it when it plays a policy.
  The build dropped `delay_min_lag` and the other `delay_*` fields; rebuild to get them. ([#295](https://github.com/ttktjmt/mjswan/pull/295))
- **Leaving XR restores the desktop field of view**, in the view and in the panel's **FOV** slider.
  The headset's stayed until the host set `fovy` or loaded a scene. ([#282](https://github.com/ttktjmt/mjswan/pull/282))

### Security

- **`uv.lock` takes tensordict 0.16.0, which drops orjson**, and the template overrides css-what to 8.1.0.
  Both had open Dependabot advisories, and orjson has no fixed release. ([#284](https://github.com/ttktjmt/mjswan/pull/284))

## [0.14.0] - 2026-12-02

### Added

- **mjlab actuators run their own torque law in the browser** (document format 11), every physics substep.
  The build refuses a law that is not elementwise, float32 and stateless, and `mjswan.register_actuator` traces one you write instead. ([#250](https://github.com/ttktjmt/mjswan/issues/250))
- **`asset_root=` on `add_scene` and `add_scene_mjlab` keeps a scene's files to the folders you choose**, for a model you do not trust.
  Any other file must be in `spec.assets` (or a Hugging Face snapshot's `blobs/`), or it raises `ValueError`.
- **`engine.mdp` operates a running MDP's terms**: a termination can be switched off, or reset at once, after a delay or after a freeze.
  Events can be switched off or fired by hand, and the panel's new **MDP** section replaces Events.
- **`SceneHandle.set_term_defaults` sets what terms do when the viewer opens** (document format 11), by term name.
  A termination takes a `mjswan.TerminationDefault` and an event a bool, and the viewer's Reset MDP returns to them.

### Changed

- **An mjlab task's motors follow its actuators' laws, not a PD on the action term**: a term sets the actuator's target, as in mjlab.
  A term's own `stiffness` and `damping` no longer run on such a joint, and the build warns that they are ignored.
- **`parseManifest(manifest, source, { remote })`** (engine API) fetches a splat or collider named by URL only through `remote`, and refuses values no build writes.
  Build the byte source's URLs with the new `documentUrl(base, path)`.
- **A traced term or group name must be a file name** (letters, digits, `_`, `-`, and `.` not first), since it names its graph's file.
- **A project cannot take the id `assets`**, the engine's directory: "Assets" becomes "Assets_1" (`assets_1`) with a warning.
  A `?project=assets` link needs the new id.
- **`mjswan publish` refuses a splat or collider named by URL**, since mjswan Cloud serves only the files a document carries.
  Bundle it with `add_splat(source=...)`.
- **The build warns once per scene about files packed from outside its model folder**, and `asset_root=` silences it.
  A scene MuJoCo cannot compile stops the build with a `ValueError` naming it.
- **`build()` writes only into a missing or empty directory or over a previous build**, and raises `ValueError` on any other.
  `mjswan serve` refuses a directory with no `manifest.json`, and `publish` and `login` a non-https remote API URL.
- **Pull, Push and Grab stand aside while the simulation is paused**, reporting why and handing their presses to the camera.
  They act through the physics step, so a drag on a paused simulation drew an arrow and moved nothing.

### Removed

- **`saturation_effort` and `velocity_limit` on mjswan's action term classes**, which carried a DC motor's torque-speed curve onto the term (format 10).
  The motor's traced law runs the curve, and the engine still reads both from a format 10 document.

### Fixed

- **The frontend build runs on the Node.js it installs (24.19.0).**
  It left its own Node off `PATH`, so a machine's Node ran npm instead, such as Cloudflare Pages' Node 22.
- **A geom with a material is drawn in its own `rgba` when it sets one, and not at all at alpha 0, as in MuJoCo.**
  The viewer always took the material's colour, so a plane hidden at alpha 0 inside a floor flickered against it.
- **A scene of attached models packs as a `.mjz` that loads, with its own files.**
  A mesh or texture that cannot be found now stops the build with `FileNotFoundError`, where it was left out or swapped for another.
- **An mjlab scene whose entities ship different files under one relative path draws each with its own.**
  One entity's file stood in for both.

### Security

- **`mjswan publish` and `mjswan login` follow no redirect and send a token only over https**, so a redirect can no longer hand the token to another origin.
  `MJSWAN_API_BASE` and `MJSWAN_SUPABASE_URL` must be https, or http on a loopback host.
- **`mjswan serve` answers only requests addressed to it**, so a page using DNS rebinding can no longer read the served tree.
  Bound to loopback, it answers 403 to any other `Host`, and it refuses a directory without `manifest.json`.
- **`build()` deletes only a previous build**, where `build(".")` or `build(Path.home())` deleted that directory.
  A failed build now leaves the previous one in place.
- **CI checks uv's checksum**, where `setup-uv` installed the pinned uv unverified.
- **An engine with `archive` limits refuses a `.mjb` scene**, which a host rendering other people's documents still handed to MuJoCo's binary loader.
- **The app opens a `?manifest=` link's manifest only from its own origin**, so another site's names, credits and links no longer show on the host's origin.
- **The viewer fetches nothing from outside the document it shows**, where a document's ids, paths and URLs could make it fetch from another host.
  `parseManifest` checks every id and path first, and URLs go only through a host's `remote`.
- **A document's `version` must be a release's** (`X.Y.Z` or `X.Y.Z-<prerelease>`), since a host picks an engine by it.
  `mjswan/manifest` adds `engineUrl`, `compareVersions` and `isReleaseVersion`.
- **A `.swn` carries data, never code**, so a received document can no longer run a script on `localhost` through `mjswan serve`.
  `from_document` and `publish` refuse a manifest that asks for a plugins module.
- **The build never reads a FIFO, a device, or a file under `/proc`, `/sys` or `/dev`**, which a model could name as a mesh or texture.
  License detection no longer expands `~`.
- **Only a job that runs no build can publish a release**, where the publish jobs held the token PyPI and npm trust while building.

## [0.13.1] - 2026-11-19

### Added

- **A DC motor's torque-speed curve runs in the browser** (document format 10), clipping the PD torque as mjlab's `dc_motor_clip` does.
  Action terms gain `saturation_effort` and `velocity_limit`, filled from mjlab's `DcMotorActuatorCfg`.
- **The state's `graphicsAvailable` names the graphics switches that change anything in the model**, and the panel's **Graphics** section disables the others.

### Changed

- **`pip install mjswan` builds an app without Node, from a 6.5 MB wheel instead of 12.1 MB.**
  The wheel carries the app prebuilt for the default options (`base_path="/"`, no GTM ID, single-threaded, no debug), and any other still builds with Node.
- **A scene without a policy loads 1.45 MB over brotli before it starts, down from 2.73 MB.**
  MuJoCo's WASM ships without debug info, the font is a Latin-range WOFF2, and the splat renderer and ONNX Runtime load when first needed.

### Fixed

- **A scene without a policy holds its keyframe's controls.**
  The engine zeroed `ctrl` every step, so position actuators drove every joint toward 0 and a Unitree Go1 flipped onto its back.

## [0.13.0] - 2026-11-18

### Added

- **Graphics settings**: `ViewerConfig(color_management=...)` draws colours as MuJoCo's classic or Filament renderer does (document format 9).
  Filament adds tone mapping and exposure, and the panel's new **Graphics** section changes them live. ([#232](https://github.com/ttktjmt/mjswan/issues/232))
- **`ModelledSkinConfig`: skins modelled on the robot** (document format 9), a `.glb` made over it at its rest pose and drawn with no fit.
  `SolidShading` draws its meshes in one colour, and `mjswan skin map --robot` drafts the config.
- **Camera observations**: a policy reads an mjlab `CameraSensor`'s `rgb`, which the browser renders at the sensor's size (document format 9).
  The panel's **Camera Feeds** shows what the policy read, and `depth` or `segmentation` fails the build.
- **`mjswan demo playground`: MuJoCo Playground 1.0.1 in the browser**, opening on an SO-101 that picks a cube by its wrist camera.
  `examples/train/so101_pick_cube.py`, with Colab and molab notebooks, trains its policies on one free GPU.

### Changed

- **Every scene now looks as MuJoCo draws it, published ones included**: sRGB textures are darker, floors take shadows and reflections, and skyboxes haze the horizon.
  Set a texture's `colorspace` to `linear` to keep it as stored.
- **A policy slower than the screen no longer moves the robot in jumps**: the loop steps the physics in real time, as mjlab's viewer does.
  The policy and its terms still run once per control step, and a seeded rollout is the same, step for step.
- **Pull drags as MuJoCo Studio does**, with a spring scaled by the grab point's mass, so a light body no longer oscillates.
  Its slider is now `stiffness`, not `spring`, and `setParam('pull', 'spring', …)` warns and does nothing.
- **Reset runs as mjlab's viewer runs it**: `engine.reset()`, the Reset button, and a motion loop or change reset at the next step boundary, terminations included.
  A policy's inference can no longer land on the reset state.
- **A scene without a policy starts from a reset**: a load, a model rebuild and `setPolicy(null)` put the sim at keyframe 0, as mjlab's env starts from `env.reset()`.
  `setPolicy(null)` also drops the removed policy's `initial_qpos`.

### Fixed

- **Shadows fall where MuJoCo casts them**: a directional light's shadow no longer misses what lies under it, and a point light casts none.
  A camera sensor's `use_shadows` now takes effect.
- **A camera sensor sees the whole model, whatever the viewer hides.**
  Under a `hide_robot` skin a wrist camera lost its gripper, and with Xray on it saw the robot see-through.
- **`hide_robot=True` hides the robot's tendons too**, where a character drawn in its place stayed wrapped in tendon lines.
  A skin's `hide_tendons` sets this, and follows `hide_robot` when unset.
- **Tendons are posed once per drawn frame**, not each time the loop steps (about four times a frame).
  MyoSuite's full body spends a twelfth of the time on its tendons, and a paused scene none.
- **A tendon that wraps a geom keeps its end**, where it lost its last segments.
  A point near the world origin no longer passes for a pulley, and no tendon's end sphere is overwritten by the next one's start.
- **An event term written as a class traces**, from the instance mjlab built with the env.
  A term class that changes its own state, or a term that keeps the sim's arrays (`env.sim.data.qpos[:]`), is refused: its reads would freeze at build time.
- **Observation and termination terms may read `env.scene.env_origins` and an entity's `indexing` and `is_fixed_base`.**
  The graph holds their trace-time values, as it does an entity's other constants.
- **A reset that reads no state and writes through an empty index loads in the browser.**
  Every graph must now pass `onnx.checker`'s full check, so a malformed one fails the build instead of the browser.
- **A class that only shares mjlab's name `MotionCommandCfg` raises a `TypeError`**, where MyoSuite's was adapted with an empty anchor and body list.
  Register a binding for it with `register_command`.
- **Attached models that each ship a file of the same name keep their own in a `.mjz`.**
  Two YCB objects, each with a `textured.obj`, packed one mesh for both.
- **A simulation that blows up gets mjswan's full reset, not just MuJoCo's.**
  `mj_step` only zeroed the data, with no keyframe, no `mode="reset"` events and no new episode for the policy.

### Security

- **The CLI's inert text covers the values it missed**: VRM bone names in `skin map`, file names in `serve`, and what `publish` prints.
  An id the server returns that is not a short URL-safe token is refused.
- **The Python pre-commit hooks run the tools `uv.lock` pins**, where pre-commit installed them unpinned, outside the lock and its three-day cutoff.
  Run `make sync` before the first commit.
- **Every third-party license text a build credits reaches publish's license check**, where two components differing only by case, or a name over 64 characters, let one go unchecked.
- **Each model an engine loads starts from an empty file area**, so a later model can no longer compile an earlier one's include or mesh.
  This mattered only for a host loading documents of different authors into one engine.
- **A file someone else made no longer costs `info`, `serve`, `publish` or `skin map` unbounded memory or time.**
  A `.swn` declaring over 2 GiB or 20000 files is refused before unpacking, and `skin map` skips nodes with over 64 children.

## [0.12.12] - 2026-11-10

### Security

- **The viewer's document bounds cover the inputs that got around them**, from empty-group patterns and `.npy` headers to camera sensors.
  A policy declares at most 16 camera sensors, and an event writes only mjModel's float parameters.
- **A skin can no longer make three-vrm hold the viewer's tab**: a skin past fixed limits on constraints, spring joints or colliders is not loaded, and the scene runs without it.
  A manifest's `springs` chains are bounded too.
- **A release publishes the commit its release job tagged**, where a tag made beforehand or moved mid-run, or a branch of that name, chose what was published.

## [0.12.11] - 2026-11-06

### Changed

- **`mjswan publish` sends only what mjswan Cloud does not hold yet**: publishing again, or a retrained policy, sends only what changed.
  Earlier releases send whole files, which Cloud stops taking once its stored simulations have moved.
- **A project's third-party license files sit together in `<project-id>/licenses/`**, each text once, however many scenes carry it.
  The scene id `licenses` is kept free, so a scene named "Licenses" becomes `licenses_1`.

## [0.12.10] - 2026-11-06

API-wide rename for consistency: `add_[layer]_[source]` for methods that add an object, `enable_`/`set_` for toggles, spelled-out MDP binding names.
The pre-0.8 names are gone with this release (see Removed), as are the velocity-command shortcuts.

### Added

- **`createEngine(element, { archive })` limits `.mjz` archives a host did not build**, refusing too many files or bytes, or an unsafe name, before compiling.
  The bytes are counted as files inflate, so a forged directory does not get past it.
- **Per-frame data on a motion, and motion groups** (document format 8): `add_motion(frame_fields=[...])` serves a clip's extra per-frame arrays to traced terms.
  `group="..."` lists a motion under a heading in the viewer's motion selector.
- **Handles that move the preview**: `preview.show({ ..., handles: 'move' })` draws an arrow along each world axis that moves the geom when dragged.
  `preview.onChange` reports the move as it does a resize or a turn.
- **Handles on the preview, and a pick that names the geom**: `preview.show` takes `handles: 'size'` to resize the geom or `handles: 'turn'` to turn it.
  `PickHit` now carries the geom's `name`, `type`, `size`, `rgba`, `pos` and `quat`.
- **`engine.pick` and `engine.preview`, for a host that places geoms by pointing**: `pick` returns the surface under a canvas point, and `preview.show` draws a geom that is never simulated.
- **Credits in the viewer**: the About dialog's **Credits** tab (the panel's logo, or the `I` key) lists the scene's components, skins and licenses.
  The manifest names the license files the build writes (a project's `work`, a scene's `credits`).
- **Skins**: `SceneHandle.add_skin` draws a rigged `.vrm` or `.glb` character over the robot, posed from its bodies every frame (document format 7).
  `mjswan skin map` drafts the bone map, and `mjswan publish` checks a VRM's license.
- **`ProjectHandle.add_scene_mjlab(name=...)`** names the scene other than by its task id, and the scene's id and `?scene=` value follow the name.
- **A `demo` extra** installs what `examples/demo/main.py` imports: `hf`, `mjlab` and `wbc-mjlab`, which registers WBC-Mjlab's tasks.
- **A task's own action class runs in the browser** (document format 6), its `process_actions` and `reset` traced to ONNX instead of skipped.
  An `apply_actions` it overrides is bound with `mjswan.register_action`.
- **`RelativeJointPositionActionCfg`** (`joint_position_relative`) targets the measured joint position plus `scale * a`, read every substep, as mjlab's `RelativeJointPositionAction` does.
- **mjlab's actuator command delay runs in the browser**, for every kind of term, read from the actuator configs' `delay_*` settings.
  A random lag across two action terms warns: mjlab draws one lag for them, the browser one per term.
- **An observation can read an action term's internals** (`get_term(name).<field>`): a traced term's state, or any term's `_processed_actions`.
  Any other internal fails the build, since the browser holds no copy of it.
- **`mjswan version` and `mjswan --version`** print the installed mjswan version.
- **`CommandJointPositionActionCfg` drives joints from a command** (`joint_position_command`), not from the policy's output.
  A locomotion policy keeps the legs while the panel's sliders or a scripted motion move the arms.
- **A traced command can read another command**: `env.command_manager.get_command()` and `get_term(...).<field>` inside `_resample_command` or `_update_command` are served from that command's state.
- **`JointVelocityActionCfg` runs in the browser** as the `joint_velocity` control type, so a wheeled robot that drives its wheels by velocity now ports.
  An mjlab task needs no extra argument.
- **The control panel reproduces mjlab's viewer Scene section, and its Debug Viz draws what mjlab's does**: camera tracking, FOV and every drawing in mjlab's order.
  `engine.debugVis` and `state.camera` give a host's own UI the same switches.
- **WebXR through the engine API**: a host calls `engine.xr.enter(id)` from its own button, for a session `state.xrSessions` offers.
  The app's panel gains a **WebXR** section (**Enter VR**, **Start AR**, **Hand tracking**) where a session can start.
- **Whole MuJoCo models load from the Hugging Face Hub**: `ProjectHandle.add_scene_hf()` downloads the XML's whole directory and compiles it there.
  `allow_patterns=` covers a model whose `meshdir` reaches outside its own directory.
- **Splat backgrounds load from the Hugging Face Hub**: `SceneHandle.add_splat_hf()` downloads the `.spz` and bundles it into the build, beside `add_splat`.
  The placement (`scale`, offsets, rotations) stays the caller's, as no file knows it.
- **Policies and motions load from the Hugging Face Hub** with `add_policy_hf()`, `add_motion_hf()` and `hf_repo_id=` on `Builder.from_mjlab()`.
  They need the `hf` extra but no torch, since the `.onnx` is used as published.
- **An mjlab export describes itself, and mjswan now reads it**: `add_policy_hf` takes joint names, default positions and the action term from its `metadata_props`.
  Reading it needs no mjlab installed.
- **`SceneHandle.actuated_joint_names()`** returns the joint each actuator drives, in actuator order.
  It is not `policy_joint_names`, which follow the order of the network's actions (joint order for an mjlab policy).
- **License files travel with the build**: the work's `LICENSE` and `NOTICE` per project, and each third-party component's per scene.
  `mjswan publish` refuses one that forbids redistribution and warns for a restricted one, before any network call.
- **Every term entry says which function it is**: `func`, `doc` and `params` on each term in the manifest, and metadata on every `.onnx` that Netron shows.
  The runtime ignores them, as they exist for readers of the document. ([#118](https://github.com/ttktjmt/mjswan/issues/118))
- **The build output is a simulation document**: one `manifest.json` at the root over a directory per project and scene, every path relative to its scene.
  Its `format` integer versions the layout, and an engine refuses a newer document.
- **`.swn`, the document as one file**: `MjswanApp.save_document()` writes it as a ZIP of the same tree, with nothing of the engine.
  `mjswan info`, `serve` and `publish` take a `.swn` wherever they take a directory.
- **`MdpConfig` holds the five term sets a policy runs against** (observations, actions, terminations, commands and now events) as one object.
  Policies handed the same `MdpConfig` share one MDP, traced and written once under `mdp/<mdp-id>/`.
- **`add_policy(events=...)`**: events belong to the policy's MDP, with a scene's `events` as the default.
  Switching to a policy with another MDP undoes the last one's startup randomization, so A → B → A reproduces A's draw.
- **`add_policy(in_keys=..., out_keys=...)`** declares the network's slot tables, checked against its input and output counts.
  A multi-input network without `in_keys` is refused at `add_policy` rather than going inert at playback.
- **`add_project(default=True)` and `add_policy(default=True)`** pick what the app opens on, and two siblings both marked fail the build.
- **`mjswan info`** lists each scene's MDPs with their traced-graph counts, and reads a `.swn`.
- **`MuscleActivationActionCfg.action_mode`**: `direct` writes the raw action clipped to each actuator's `ctrlrange`, beside `sigmoid` and `excitation`.
  A myosuite checkpoint trained on the raw control needs it, as `excitation` zeroes negatives.
- **Document format 2**: `input_slots` may carry a raw `mjData` field (`{"sim": ...}`), which a format-1 engine would accept and fail to serve.
  The engine's guard is a ceiling, so the new engine still reads a format-1 document.
- **Raw `mjData` fields as graph inputs**: a term reading `entity.data.data.<field>`, such as a muscle's `act`, traces to a slot the browser serves.
  Such a term used to freeze its observation group, and an untraceable property now fails the build.
- **`add_policy` fills `policy_num_actions`** from the ONNX output width when a policy has no joint names (muscle policies).
- **MDP term bodies are traced to ONNX at build time and run by ONNX Runtime Web**, replacing the hand-written TypeScript DSL (see Removed).
  A term with no browser implementation now fails the build instead of being dropped.
- **Traced graphs cover mjlab's `RayCastSensor` and `ContactSensor`**, with rays cast in the browser to complete `height_scan`.
- **A seeded PRNG drives every term's randomness** (`createEngine({ termSeed })`, reported as `MjswanEngineState.termSeed`), so a recorded session replays.
- **WebXR hand tracking as bodies in the simulation** (the **Hand tracking** switch): a headset can bat, hold and pinch the scene's objects.
  It is opt-in, costs about 1.6x per physics step, and works on a scene built from MJCF.
- **Thumbstick locomotion in VR**: the left stick slides the viewer along its heading, and the right stick turns it about the head.
  The viewer stands on the ground at their own height, so a generated `Rough` terrain no longer buries the view.
- **Passthrough AR**: a device that supports `immersive-ar` gets a **Start AR** button, and the room shows behind the scene.
  The skybox and ground planes are not drawn in a see-through session.
- **Debug visualisation for command terms**, as mjlab's `debug_vis`: a binding's `viz` draws arrows and markers, toggled by `engine.debugVis.set` and on by default.
- **`UniformVelocityCommandCfg` binds to a traced command term in mjswan itself**, so a task built on mjlab's locomotion commands migrates with no registration.
  `velocity_command()` stays for a manual control panel on a scene with no mjlab task.
- **`Builder.add_project_mjlab(task_id, ...)`** adds an mjlab task to a builder that already has other projects, as `Builder.from_mjlab` does for a new one.
- **`ObservationTermCfg.history_steps`** takes sparse look-back offsets such as `(0, 1, 2, 4, 8, 16)`, where mjlab's `history_length` only counts frames.
  Per-term history now runs at all: the build emitted `history_length` and nothing read it.
- **`TrackingCommand` serves look-ahead reference slots** (`ref_root_pos_w`, `ref_root_quat_w`, `ref_joint_pos`, `is_ready`) for policies trained on a window of the clip.
- **`build_single_entity_trace_env(commands=...)` and `TraceCommandManager`** let a traced term read a command that exists browser-side only.
- **`ReferenceJointPositionActionCfg`** (`joint_position_reference`) targets a motion reference plus a scaled residual, `q_cmd = q_ref(t) + scale * a`.
  This is the control law a ZEST or BeyondMimic-style tracking policy uses.
- **`TrackingCommand` serves anchor-frame reference fields** (`anchor_lin_vel_w`, `ref_base_height`, `ref_gravity_b` and more), so tracking tasks' own functions trace unmodified.
- **`mode="manual"` event terms fire from a button** in the panel's new `Events` section, which also arms or disarms each interval term.
  `disabled_when` names the interval term that owns the same job, greying the button while its schedule is armed.
- **`dr.geom_size` is described for the browser**, which updates the broadphase bounds with the new size so a geom that grows keeps colliding at its surface.
  Any geom type but a sphere, capsule, ellipsoid, cylinder or box fails the build.
- **The [`mjlab-to-mjswan`](skills/mjlab-to-mjswan/) agent skill** ports one mjlab task from any repo into a browser app.
  It is published from this repo as the `mjswan` Claude Code plugin (`/mjswan:mjlab-to-mjswan`).
- **A `NOTICE` file** travels with every build beside `LICENSE`, and the About dialog's Credits tab shows it under mjswan.
  The license stays Apache-2.0, and the README asks commercial use and company pages to keep the swan icon in the control panel.

### Changed

- **A camera-like raycast casts each frame's rays in one call**, so a G1 head camera's 5,684 rays take 1.3 ms a step instead of 19.5 ms, with the same readings.
- **A traced observation, termination or event graph must compute what its term computes**: the build runs the term's own code and fails where the graph disagrees.
  A port that built before may now fail on a term whose browser value was wrong. ([#168](https://github.com/ttktjmt/mjswan/issues/168))
- **The browser runs an action term in two halves, as mjlab does**: `process` once per control step, after the policy, and `apply` once per physics substep.
  It used to recompute the whole term every substep.
- **A scene's first reset runs in mjlab's order**: observations, then action terms, then command terms, as every later reset does.
  With uniform sampling, a tracking motion's start frame for a given seed changes.
- **`compile.run_parity` fails where the build would**: an untraceable observation or event passes only when the build would accept it.
  It also traces registered replacements and a task's own action terms, as the build does.
- **mjlab's `last_action` is traced like any other observation** (document format 5), from a slot the browser fills with the policy's last output.
  A term reading the action vector or a `raw_action` now traces instead of raising `UnsupportedEnvRead`. ([#155](https://github.com/ttktjmt/mjswan/issues/155))
- **mjlab's `generated_commands` is traced like any other observation**, from a command input slot, so no observation is special-cased by name.
  A command of unknown width fails the build by name. ([#156](https://github.com/ttktjmt/mjswan/issues/156))
- **mjlab's model-field randomization is traced like any other event** (document format 5): a `dr.*` body that writes `env.sim.model` runs in the browser with mjlab's own sampling.
  A model write now works in any mode, not only `startup`. ([#157](https://github.com/ttktjmt/mjswan/issues/157))
- **mjlab's `UniformVelocityCommand` is traced as mjlab wrote it** (document format 5), and mjswan's rewrite of its body (`bind_velocity_override`) is gone.
  `init_velocity_prob` works, starting an env moving on an episode reset. ([#158](https://github.com/ttktjmt/mjswan/issues/158))
- **`mjswan.compile.ReplayRng` takes `rand` by keyword after its functions**: `ReplayRng(func, rand=rand)`.
  The 0.11 call `ReplayRng(func, rand)` raises `TypeError`.
- **mjlab's `time_out` is traced like any other termination** (document format 4), and a term may read `max_episode_length`.
  `build_single_entity_trace_env` takes `control_dt` and `episode_length_s`, without which a traced `time_out` never fires. ([#130](https://github.com/ttktjmt/mjswan/issues/130))
- **The motion-tracking ghost is a Debug Viz drawing, as in mjlab**: the **Motion** switch under Debug Viz, shown only while **Enabled** is on too.
  A task that leaves `MotionCommandCfg.debug_vis` off gets no ghost.
- **`DebugVisDescriptor` is `{ id, label, enabled }`**, where it was `{ term, enabled }` for command terms alone, and `engine.debugVis.set` takes that `id`.
- **`ViewerConfig.azimuth` is MuJoCo's, the direction the camera looks** (document format 3), so an mjlab task no longer opens on the side opposite mjlab's viewers.
  To keep a view set the old way, add 180° to its azimuth.
- **The engine no longer draws ENTER VR / START AR** over the host's own controls.
  A host driving `createEngine` draws its own from `state.xrSessions`.
- **Hand tracking is a switch, applied at the next model build**: `engine.xr.setHandTracking` rebuilds nothing, and entering VR or AR rebuilds a model built the other way.
  `createEngine({ handTracking })` sets the switch's starting state.
- **The hands follow the grab anchor's rule**: a policy scene whose model does not namespace its elements reports `handTracking.available: false` with a reason.
  The hand bones would widen its traced graphs' input.
- **The model verbs run one at a time**: `loadScene`, `setPolicy` and `setMotion` run in call order instead of interleaving, and `dispose` waits for the one running.
- **`mjswan demo` lists the demos instead of running one**, and `mjswan demo simple` is the old behaviour.
  `--list` is gone, and `mjswan demo mujoco` runs the one demo that needs no extra.
- **Python 3.13 is supported, and the test matrix runs it.**
  The `requires-python` cap went with myosuite, which brought a package with no 3.13 wheel.
- **mjswan runs MuJoCo 3.11.0 in both Python and the browser, with mjlab 1.6.0**, and `pip install "mjswan[mjlab]"` resolves outside this repository too.
  A `trace_override` replacing `_update_command` takes `env_ids`, as mjlab 1.6 requires.
- **Inference ships ONNX Runtime's CPU build, so the engine's largest file is 13.3 MiB instead of 26.5 MiB.**
  The old file was over Cloudflare Pages' 25 MiB per-file limit, so a demo hosted there could not load it.
- **Two `add_policy_*` calls on one scene no longer both claim the default**, which the build refused: the first to name a default keeps it.
  A later `add_policy(default=True)` takes over from it.
- **A name that collides is renamed along with its id**: the second becomes `<name>_1` as its id becomes `<id>_1`, with the same warning.
  Before, two such siblings shared one display name, and the page rendered nothing.
- **`add_policy_wandb` checks its extras when called**, naming `mjswan[wandb,mjlab]`, instead of after the build had cleared `dist/`.
  A checkpoint an earlier run already added is still skipped, now with a warning.
- **The demo stores no assets, and `examples/demo/assets/` (116 MB) is gone**: models and policies come from mjlab's tasks and the Hugging Face Hub.
  `demo/main.py` has two projects, *mjlab Tasks* and *Showcase*, instead of four. ([#128](https://github.com/ttktjmt/mjswan/issues/128))
- **`examples/` holds six files, and every one builds with what a release of this package installs.**
  `examples/mjlab/` and `tutorial/` are gone, and the mjlab projects belong to `mjswan_playground`.
- **The library code in `examples/` moves into the package, or goes**: `register_custom_terminations` is deleted, and mjswan binds `MotionCommandCfg` itself.
  `examples/demo/main.py` registers `LiftingCommandCfg`, which only its task uses.
- **`wandb` is no longer a core dependency but a `wandb` extra, beside `hf` and a new `mjlab` one**, so `pip install mjswan` is about 108 MB smaller.
  Callers of `add_policy_wandb` or `add_motion_wandb` must install `mjswan[wandb]`.
- **`import mjswan` no longer imports `onnx`**, taking about 125 ms instead of 190 ms.
- **The package is laid out by layer**, so module paths moved, `mjswan.command` to `mjswan.managers.command_manager` among them.
  The public API in `mjswan/__init__.py` is unchanged, but old module paths no longer import.
- **The engine bundle fetches ONNX Runtime Web's wasm from its own `dist/`**, not from jsDelivr, so a host no longer has to allow a second origin in `script-src`.
  A consumer that mirrored `onnxruntime-web` for the old URL can stop. ([#123](https://github.com/ttktjmt/mjswan/issues/123))
- **ONNX Runtime Web 1.24.3 → 1.29.0.**
- **`dist/` ships each WASM once, and is 47 MiB instead of 87**, in the npm package, the wheel and every built app.
  Every file but `mjswan.js` and `manifest.js` now sits under `dist/assets/`. ([#123](https://github.com/ttktjmt/mjswan/issues/123))
- **Every scene carries a `camera`, and the view follows the robot by default.**
  A scene that set no viewer now tracks the first non-world body, as one that set `ViewerConfig()` by hand always did.
- **The default observation slot is `actor`** (was `policy`), mjlab's own name for its actor network's group, so a lone observation group needs no `in_keys`.
  `in_keys` map onto a network's inputs by position, whatever the network names them.
- **Every project, scene, MDP, policy and splat has an id**, `name2id(name)`, unique within its parent: its directory and its `?project=`, `?scene=` or `?policy=` value.
  Siblings whose names sanitize alike get `<id>` and `<id>_1`, with a warning.
- **A multi-input policy's own observation slots survive beside `actor`**: only the runner's `obs_groups` decide what is renamed or dropped.
  `obs_groups` replaces `adapt_observations(policy_groups=)` and `MjlabRunnerDefaults.policy_obs_groups`.
- **A `config_path` sidecar contributes the checkpoint's own defaults and nothing else**: its `onnx` block is dropped, and its `in_keys` and `out_keys` are ignored with a warning.
- **`parseManifest` takes the new `Manifest` shape**, with `AppConfig` as a deprecated alias, mapping its `snake_case` onto the engine's camelCase.
  `SceneInput` lost `events` and `graphs`, which `PolicyInput.graphs` now carries for the whole MDP.
- **Renamed methods**: `add_mjlab_scene` → `add_scene_mjlab`, `set_viewer_config` → `set_viewer`, `add_splat_section` → `enable_splat_section`.
  `add_policy_from_wandb` and `add_motion_from_wandb` drop `from_`, and `wandb_run_path` is now `run_path`.
- **Renamed classes**: `mjswanApp` → `MjswanApp`, `ObsBinding`/`ObsFunc` → `ObservationBinding`, `TermBinding`/`TermFunc` → `TerminationBinding`, `EventFunc` → `EventBinding`.
  `CommandTermSpec` → `CommandBinding` and `MjlabMdpBinding` → `MdpBinding`.
- **Renamed functions**: `register_obs_func` → `register_observation`, `register_termination_func` → `register_termination`, `register_event_func` → `register_event`, `register_command_term` → `register_command`.
- **Renamed modules**: `mjswan.viewer_config` → `mjswan.viewer`, `mjswan.wandb_utils` → `mjswan.wandb_io`.
- **The built `dist/` no longer copies the unused `logo-color.svg`**, only `logo.svg`.
- **mjlab is pinned exactly, now `mjlab==1.6.0` in the `mjlab` extra**, because the tracer reads mjlab's internals.
  The `examples` extra adds `onnxruntime`.

### Removed

- **`engine.setReferenceVisible`, the "Show reference" checkbox and `?ref=0`.**
  The ghost is the `motion` term's debug drawing, toggled by `engine.debugVis.set('command:motion', enabled)`.
- **`?hands=1`.**
  Use the **Hand tracking** switch in the control panel's WebXR section instead.
- **The pre-0.8 compatibility aliases** (`mjswan._compat`): the renamed methods, functions, classes and modules, such as `add_mjlab_scene`, `mjswanApp` and `ObsBinding`.
  Use the spelled-out names.
- **The `main`, `simple`, `mjlab` and `serve` console scripts.**
  `mjswan demo main` and `mjswan demo simple` do what the first two did, and `mjswan serve <dist-dir | document.swn>` replaces `serve`.
- **`mjswan demo mjlab`**, which ran `examples/mjlab/defaults/main.py`: the same tasks, read from a W&B run instead of the Hub.
  That example moves to `mjswan_playground`, and with it the only demo needing a W&B login.
- **`mjswan demo --list`**, and **`mjswan demo` with no name running `simple`**.
  The bare `mjswan demo` now lists the demos, as `--list` did.
- **`config.json` and the per-policy `<policy>.json`**, replaced by the one root `manifest.json`.
  The per-project `index.html` and `logo.svg` copies and the `main/` case go too, and `?project=` resolves against ids only.
- **`add_project(id=...)`**: a project's id is `name2id(name)`, so its directory and the `?project=` value always agree.
  Passing `id=` raises `TypeError`.
- **`eventGraphRefs` from `mjswan/engine`**, with no alias.
  Events are part of a policy's MDP, so `policyGraphRefs(config)` already lists their graphs.
- **Slot tables read from a `config_path` sidecar** (`in_keys` and `out_keys`, top-level or under `onnx.meta`).
  Declare them on `add_policy` instead.
- **`mjswan.dsl`**, the declarative composition-graph DSL and its TypeScript interpreter, with no alias.
  Write a term as an ordinary mjlab-style Python function instead, and the build traces it to ONNX.
- **`PolicyHandle.add_velocity_command` and `add_command_velocity`**, with no alias.
  Pass `commands={"velocity": mjswan.velocity_command(...)}` to `add_policy()` instead.
- **`viewer_config_defaults.ts` and its generator**: the document carries the resolved viewer values instead.
  Nothing is generated into the template any more, so a fresh checkout builds and tests with no Python step first.
- **The generated `custom_*.ts` registries**, and the `Observations`, `Terminations` and `Events` modules that held nothing else.
  A `ts_src` term reaches the engine through `plugins.js` as `EnginePlugins`, so nothing wrote those files any more.
- **Python 3.10**: `requires-python` is `>=3.11`.
  The fixes for the Pillow and filelock advisories require 3.11, so a 3.10 install could only resolve the vulnerable releases.

### Fixed

- **A tracking policy observes the reference frame mjlab gives it after a reset**, not one or two steps late.
  A `MotionCommandCfg` subclass whose command serves the start frame first sets `hold_reset_frame = True`.
- **A tracking reset spins the root as the clip does.**
  The clip's root angular velocity is now rotated into the body's frame, where a clip starting turned gave a wrong spin at each reset.
- **The step loop holds its control rate**, where a 200 Hz task ran at about 165 steps a second.
  Each step now waits for a deadline one period after the last, and the loop drops the backlog once 250 ms behind.
- **Xray shows the whole robot in a scene with a splat.**
  From some angles only the parts behind the skin showed, because three could draw the splat after the robot and over it.
- **The npm package, the wheel and every build carry the licenses of the packages the engine bundles**, in `THIRD_PARTY_LICENSES.md`.
  Minifying had dropped the notices in their code, and no file carried them instead.
- **A tracking task's `ReferenceJointPositionActionCfg` holds the default pose until its clip loads.**
  It targeted 0 rad on every joint.
- **A `<dcmotor>` in position or velocity mode is driven by its target.**
  The browser took it for a motor and wrote a PD torque from zero gains.
- **A recurrent policy's carry starts at the width its network declares**, not always 128.
  A failing inference is logged as an error, and a traced action term holds its targets while it fails.
- **An mjlab setting the browser does not run warns at build time** instead of being dropped silently.
  That covers an action term field mjswan's class lacks, an `IdealPdActuatorCfg` subclass's own fields, and a command delay. ([#165](https://github.com/ttktjmt/mjswan/issues/165))
- **A policy's own env config sets its episode length**, not the scene config's.
  `MdpConfig.episode_length_s` takes that config's length, and the MDP's terms trace at it.
- **Meshes collide as MuJoCo compiled them**, where every mesh collider sat turned 90 degrees about its own x while the drawn mesh looked right.
- **A box draws a cube texture's faces where MuJoCo does.**
  A cube textured face by face (a die, a tagged cube) showed each image on another face, turned.
- **A single-threaded build no longer ships the multithreaded MuJoCo**, so the engine goes from 36 MB to 26 MB.
  An `mt=True` build ships both, as before.
- **`build_single_entity_trace_env` computes no contacts.**
  A scene with more collision candidates than one env holds could crash the build, and nothing traced reads a contact.
- **`apply_mjlab_sim_options` writes the whole `MujocoCfg` for any caller.**
  A scene built from XML that called it ran at MuJoCo's default timestep and integrator.
- **An episode times out on the step mjlab's does**, counting steps rather than summing `dt` in floating point.
  A reset from the UI or a command restarts the count, and a traced termination's verdict is no longer a step late.
- **An mjlab scene runs at mjlab's timestep, integrator and solver settings.**
  The browser stepped at MuJoCo's defaults (0.002 s, Euler, 100 iterations) whatever the task set.
- **An event term that indexes its `env_ids` traces**, getting the `env_ids` mjlab would pass it in its mode.
  It got `None`, so a term reading `data[env_ids]` built clean and failed on every firing in the browser.
- **The local server never hands the browser an earlier build**, with `Cache-Control: no-store` on all but the hashed bundle files.
  A cached engine made the page fail after an upgrade with "this engine reads up to format 2".
- **A term that branches on a sensor field the sensor does not compute now traces.**
  mjlab's `illegal_contact` checks `force_history is not None` first, and on a contact sensor without `history_length` the trace raised.
- **A fused termination that reads a contact or raycast sensor runs in the browser.**
  The browser skipped the whole graph every step, so a tracking task's terminations never reset a fallen robot.
- **A traced term that reads a command with `get_command()` gets it in the browser.**
  The term's graph never ran, so an observation stayed at its starting zeros while `run_parity` passed.
- **A traced term that reads a command sees the joystick, as mjlab's does.**
  The browser served such a read the raw autonomous value instead of the sliders.
- **An auto-reset updates a traced command once, as mjlab does.**
  The observation after a termination saw the command one update ahead.
- **A term set to `None` is switched off, as in mjlab**, which is how a play config or subclass drops an inherited term.
  The observation adapter crashed on one, and the others passed the `None` on.
- **An mjlab observation config that sets a field mjswan cannot carry fails the build** instead of having it dropped.
  A dropped layout flag (PAC-MAN's `history_ordering="time"`) fed the policy a reordered observation.
- **An event that writes only constants applies its write in the browser.**
  The browser skipped such a write silently, so a joint parked at a fixed position got its zero velocity but not the position.
- **`run_command_parity` checks a command that draws nothing.**
  It fed every command graph a `rand` input, which ONNX Runtime refused for a draw-free resample such as `LiftingCommandCfg(difficulty="fixed")`.
- **Switching scenes frees the scene it leaves.**
  Each switch kept the previous model on the WASM heap, so a session of switches between large scenes ended in `WasmMemoryLimitError`.
- **Switching policies or scenes frees the policy it leaves.**
  Every switch left the previous policy's ONNX Runtime session on the WASM heap for the life of the page.
- **A policy switch during an inference no longer fails that step.**
  The step threw on the cleared network and logged `ONNX inference failed`.
- **A scene added with `add_scene(model=...)` opens in the browser**, loaded as the compiled `.mjb` the build saves.
  `mjswan publish` refuses such a build, since mjswan Cloud takes `.mjz` scenes only: add the scene with `spec=`.
- **`mjswan new --template policy` writes a project that builds**: it passes `control_dt=0.02`, which the build requires of a scene with a policy.
  Set it to your policy's own rate.
- **`mjswan info` shows each project's id**, which Rich read as a style tag and dropped.
  `info` escapes every name, id and path, so a scene named `G1 [v2]` no longer shows as `G1`.
- **An `actuator_names` alternation keeps its entity prefix on every branch**: `robot/a|b` matched `robot/a` or a bare `b`, and now reads as `robot/(?:a|b)`.
- **A license beside a model in the Hugging Face cache reaches the build**, where detection followed the cache's symlinks and missed it.
  A license at a snapshot's root is named after the repository, not the commit.
- **A term reading `env.sim.data` is traced** instead of baked as a constant, and an `env` read a term may not make raises `UnsupportedEnvRead`.
  A termination that traces to a constant fails the build instead of becoming the `time_out` rule. ([#129](https://github.com/ttktjmt/mjswan/issues/129))
- **White robots render white**: a `<material>` without `metallic`, which is every one in Menagerie and mjlab, rendered half metal, so pure white came out 62% grey.
  Materials that declare `metallic` are unaffected.
- **The scene is lit in MuJoCo's units, so mjswan matches the MuJoCo viewer**: mean error per pixel drops from 39.5 to 5.5 over five robots.
  Ambient and light intensities follow MuJoCo's, and the renderer no longer tone maps.
- **A material that declares `reflectance="0"` no longer reflects**, nor does one that leaves it out, since MuJoCo's default is 0.
- **A scene's policies no longer overwrite each other's traced graphs**, which now live under their MDP's directory (`mdp/<mdp-id>/obs/actor.onnx`).
  A build that would replace a different graph at one path fails instead.
- **The control panel is mjviser's, control for control**: command groups nest in a `Commands` folder, each slider takes typing, and buttons carry their icons.
  `ButtonConfig` grew an `icon`, read from the term's `create_gui`.
- **The control panel draws button commands**, so mjlab's own `Zero` lands under the sliders it zeroes.
  `UiCommand` answers to `zero` too, and a press no term answers to warns once.
- **A position action term takes its PD gains from the entity's actuator configs**, so an ideal-PD robot such as `wbc-mjlab`'s G1 no longer collapses.
  A motor term with no stiffness is now an error rather than running limp.
- **`register_command` maps a command config wherever its class lives**, so a task's own `CommandTermCfg` subclass is adapted instead of failing in the serializer.
- **The action adapter maps a config wherever its class lives**, and no longer rewrites the `scale` keys of a task's live config in place.
  An unrecognized term is now copied rather than shared.
- **The observation and termination adapters convert a config wherever its class lives**, so a task's subclass of an mjlab `ObservationGroupCfg` no longer fails in the serializer.
- **The velocity command does all that mjlab's `UniformVelocityCommand` does**: `rel_forward_envs`, `rel_world_envs`, the `heading_command` gate and `init_velocity_prob`.
  The term is now traced from mjlab's own body (see Changed).
- **`history_length` now stacks oldest frame first**, as mjlab does, where an mjlab task with history got its frames in reverse.
  A config trained newest first must name its offsets: `history_length=3` becomes `history_steps=(0, 1, 2)`.
- **`PolicyRunner`'s group-level frame stack stacks oldest first too**, so one rule holds across both history paths, `history_interleaved` included.
- **A group's `history_length` replaces its terms' whenever it is set**, `0` included, which switches the group's history off as in mjlab.
- **An event's write lands on each entity it was made on**, where a term without an `asset_cfg` wrote every root pose to the model's first free joint.
- **The runtime finds a named entity's free joint by its joint name prefix**, as mjlab does, instead of falling back to the model's first free joint.
- **A root velocity write rotates its angular half into the body frame**, as mjlab's `write_root_velocity` does, where it spun the body about the wrong axis.
- **`write_root_state_to_sim` traces as the pose and velocity writes mjlab splits it into**, and a `write_*_to_sim` the tracer cannot capture is refused.
  Forwarding one moved the live tracing env under every later term.
- **mjlab's default `reset_scene_to_default` event no longer fails the build**: the runtime's own reset already restores the default state, so it ships as a no-op.
- **`run_parity` no longer feeds a graph inputs it does not declare**, matching the runtime, where ONNX Runtime refused them for every term of a tracking task.
- **`OnnxCommand` and `OnnxEvent` no longer feed a graph inputs it does not declare**, which ONNX Runtime rejected, taking the whole scene down.
- **Switching project pins the project it switched to** in the address bar, which put the previous project back, so a reload landed on the default scene.
  Clearing a policy clears `?policy`, and the URL is copyable as soon as the scene is up.
- **A release bumps `package-lock.json` along with `package.json`**, where the lockfile kept the old version until a later sync commit.

### Security

- **CI installs Python dependencies from `uv.lock` alone, and the lock waits three days for a release**, so a hijacked release no longer reaches the next run.
- **A `?manifest=` link no longer loads a plugins module**, which let a link import a module from another origin.
  The build's own module loads only from the page's origin.
- **Every GitHub Action is pinned to a commit SHA**, with its release tag in a comment, so a moved tag no longer changes what a workflow runs.
- **The login callback page shows an OAuth error as text**, so a page that sends the browser there can no longer render its markup on that origin.
- **`add_policy_wandb(only_latest=True)` refuses a run file named outside the download directory**, which could overwrite a file on the developer's disk.
  The model now loads without external data.
- **Pillow 13.0.0, filelock 4.2.4 and virtualenv 21.14.12 in `uv.lock`**, for the Dependabot advisories against Pillow < 13.0.0, filelock 3.20.4 to 4.2.0 and virtualenv < 21.14.10.
- **The CLI prints a document's text as text**, so a `.swn` someone else made can no longer disguise a link or set the terminal's title.
  `mjswan info`, `serve`, `publish` and `login` strip control characters and escape markup.
- **`mjswan skin map -o` writes the skin file's name as a string**, where a crafted file name could put code into the draft, which ran when the draft did.
- **`export_checkpoint` reads a checkpoint with torch's restricted unpickler first**, so a `.pt` from someone else's W&B run can no longer run code on the machine that builds.
  rsl_rl and mjlab checkpoints export as before.
- **A document's declared sizes no longer decide how much the viewer allocates**, where a few hundred bytes could exhaust the tab's heap.
  Buffers a policy sizes from the manifest share one budget, 10000 frames each and about 64 MB in all.
- **The first engine build runs nodeenv in the template directory**, so files in a folder someone else supplied can no longer run in its place or redirect the Node.js download.
- **The eslint pre-commit hook runs the template's locked eslint**, where a commit touching template JS/TS ran whatever eslint the registry served last.
  Run `npm ci` in the template before the hook can pass.
- **`mjswan serve` answers only for files inside the app directory**, so a symbolic link in a supplied directory no longer exposes the file it names.
  A directory listing now gets 404, and links within the directory still work.
- **`mjswan publish` refuses a symbolic link in the build** before anything is uploaded, where a link in a dist someone else handed over uploaded the file it named.
- **`save_document()` packs only the build's own files**, where a project id such as `..` or a symbolic link packed files from around the build.
- **`add_scene_hf` reads nothing from outside the downloaded repository**, where an absolute or `../` path in someone else's MJCF could publish a file from the developer's disk.
  Such a path, or an MJCF with a `<!DOCTYPE>`, raises `ValueError`.
- **A document can no longer hold the viewer's tab with one number or pattern**, such as a name regex or an `fps` of `1e309`.
  Name patterns refuse lookaround and backreferences, and an `fps` or substep count past its limit is refused.
