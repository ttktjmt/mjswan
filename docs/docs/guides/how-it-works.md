---
icon: octicons/cpu-16
---

# How the Build Works

A mjswan app has no server. Everything the browser needs (the model, the policy
network, and the MDP logic that surrounds it) is compiled into static files at build
time. This page explains what `builder.build()` produces and why, so that error messages
and artifact layouts read as intentional rather than mysterious.

If you only want to ship a viewer, you can skip this page. Read it when you are writing
your own observation or termination terms, debugging a build failure, or wondering how a
policy trained in [mjlab](mjlab.md) ends up behaving the same way in a browser tab.

## The problem

A trained policy is only half of an environment. The other half is the *MDP layer*: the
observations fed into the network, the action term that turns its output into actuator
commands, the termination conditions that end an episode, the events that randomize a
reset, and the commands a user steers with. In mjlab those are Python functions over
PyTorch tensors. In a browser there is no Python and no PyTorch.

mjswan's answer is to **trace those functions to ONNX at build time** and run them with
ONNX Runtime Web, the same runtime that already runs the policy network.

!!! info "Why not a DSL"
    A hand-written JSON DSL interpreted in TypeScript would need a second implementation
    of every mjlab operation, kept numerically in lockstep by hand.

## What that buys you

**You pass mjlab's own functions.** There is no mjswan reimplementation of
`base_ang_vel` or `bad_orientation` to import, and no lookup table mapping mjlab names
onto browser classes. The function object in your config *is* what gets traced:

```python
from mjlab.envs.mdp import observations as obs_fns
from mjswan.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

ObservationGroupCfg(
    terms={
        "base_ang_vel": ObservationTermCfg(func=obs_fns.base_ang_vel),
        "joint_pos": ObservationTermCfg(func=obs_fns.joint_pos_rel, scale=1.0),
    }
)
```

A term you write yourself is treated identically: same signature, same treatment, no
registration step.

**Nothing is silently dropped.** A term the tracer cannot express fails the build and
names itself. That matters more than it sounds: a missing observation silently shortens
the vector the policy was trained on, and a missing termination leaves the browser
without a reset condition the task is configured to have. Both would look like a working
build.

**Numbers are verified, not assumed.** A parity harness steps the real mjlab environment
and feeds the same states through the exported graphs, asserting every term's output
matches every step. Across the seven reference mjlab tasks (73 terms) the worst
disagreement is ~9e-08 (float32 rounding).

## The pipeline

```mermaid
flowchart TB
  subgraph build["Build time (Python)"]
    cfg["Task config<br/><i>mjlab env_cfg, or your own terms</i>"]
    env["Live tracing env<br/><i>real MuJoCo + entity data</i>"]
    trace["torch.onnx.export"]
    cfg --> trace
    env --> trace
    trace --> graphs["mdp/&lt;id&gt;/{obs,term,command,event}/<br/><i>.onnx graph bytes</i>"]
    trace --> meta["manifest.json<br/><i>slots, layout, pipelines</i>"]
  end

  subgraph run["Run time (browser)"]
    ort["ONNX Runtime Web<br/><i>term bodies + policy</i>"]
    native["TypeScript orchestration<br/><i>timers, concat, scale, history, reset</i>"]
    wasm["MuJoCo WASM<br/><i>physics</i>"]
    native <--> ort
    native <--> wasm
  end

  graphs --> ort
  meta --> native
```

### Term body vs. orchestration

The split is strict, and it is the key to understanding the artifacts:

| Manager | Term body (the math you wrote) | Orchestration (mjswan's TypeScript) |
|---|---|---|
| Observation | **ONNX**, fused into one graph per group | concatenate, clip, scale, history |
| Termination | **ONNX**, one bool lane per term | OR-reduce, terminated-vs-truncated split |
| Action | **none** for mjlab's own classes; **ONNX** for a task's own `process_actions`, state threaded explicitly | `raw * scale + offset`, clip; every substep: ramp, hold, command delay, PD, actuator write |
| Event | **ONNX**, run only when the trigger fires | interval countdown, startup-once, reset gating |
| Command | **ONNX**, state threaded explicitly | resample timer, held state, UI override |

An action term's `apply` is deliberately native: it is the hottest loop (once per physics
substep, not once per control step), and it must be synchronous. Only a task's own
`process`, once per control step, is a graph.

Only these five managers exist. Reward, curriculum, metrics, and recorders are training
concerns and mjswan is a playback tool, so a task's reward config is simply ignored: it
is never emitted into the bundle.

### Fusion

Terms in a group are traced into **one** graph rather than one graph per term. The
motivation is per-call overhead, not arithmetic: a JS→WASM crossing, tensor marshalling
and a promise round-trip cost the same whether the graph has one node or a hundred.

A real measurement, Velocity-Flat-G1: five observation terms compiled to five graphs of
**one node each**, three of them a bare `Identity`, because the term body was
`sensor.data`. At 50 Hz that is 250 ONNX Runtime calls per second whose entire arithmetic,
per step, is 58 float subtractions and 9 copied floats. Fused, it is one 59-node graph and
one call per control step. Fusion also removes duplicated slot work, since a slot feeding
two terms was read, converted to float32, and marshalled twice.

The governing rule is worth stating explicitly, because it is easy to misread:

> **Fusion changes how many graphs exist, never how often they are called.**

An event that fires once per episode still runs once per episode, fused or not. That is why
event fusion was measured and declined: across the reference tasks, `startup` has at most
four traced terms, each run once, and `reset` at most two.

Two group shapes deliberately do **not** fuse, and fall back to per-term graphs:

- a group holding a legacy custom-TypeScript term, whose body only exists in the browser;
- a group whose terms carry their own `history_length` / `history_steps`, because mjlab
  stacks history per term *before* concatenating, and a ring buffer over a fused vector
  would give step-major order where mjlab gives term-major.

### Input slots

A graph needs the simulation state it reads. The build records that as **slots** in the
manifest's MDP entry, and the browser's slot reader serves each one, mostly from
`mjModel` / `mjData`:

```json
"input_slots": [
  { "entity": "robot", "field": "joint_pos", "input": "robot__joint_pos", "shape": [1, 29] },
  { "entity": "robot", "field": "projected_gravity_b", "input": "robot__projected_gravity_b", "shape": [1, 3] }
]
```

Eight slot namespaces exist: an entity `data` field (as above), a named MuJoCo sensor's
`sensordata` window, a live command's state field, the episode step counter mjlab's
`time_out` reads (`{"env": "episode_length_buf"}`), the policy's last action mjlab's
`last_action` reads (`{"action": "action"}`), an action term's internals (a traced term's
state field, or any term's `_processed_actions`), the rows of an `mjModel` field an event
reads (below), and a raw `mjData` field:

```json
{ "sim": "cvel", "input": "sim__cvel", "shape": [1, 17, 6], "rows": [1, 4, 7] }
```

A structured mjlab sensor has no `sensordata` window, so each field a term reads is a slot of
its own (`{"sensor": "height_scan", "field": "distances"}`) and the build ships what the
browser needs to compute it: the rays of a `RayCastSensor`, the layout of a
`ContactSensor`'s windows, the size and geom groups of a `CameraSensor`, whose `rgb` the
browser renders. Like every slot it is fed as float32, and the graph casts a uint8 image
back before the term's own arithmetic.

A raw field is served whole unless the build could tell which rows the term indexes.
Then `rows` names them, in the order the graph takes them, and the graph gathers
nothing: `site_xmat` on a 2038-site model is 18,342 floats a step read whole, 153 for
the 17 sites a term uses. A read the build cannot pin down statically (an index computed
from data, a boolean mask) ships the whole field.

A term gets a `sim` slot in two ways. One is reading a raw `mjData` field, spelled
`entity.data.data.<field>` or `env.sim.data.<field>` (one object, one slot): a muscle
model's activation state, the sim time. The other is reading an `EntityData` property
the browser has no native reader for, which is *traced through*: mjlab's own property
math enters the graph and the raw fields it reads become `sim` slots. For the properties
the browser's slot reader does reproduce in TypeScript, the build emits the property's
value as one entity `data` slot instead and keeps the math out of the graph.

Anything constant in the browser's single env (an entity's indices and `is_fixed_base`,
`default_joint_pos`, `encoder_bias`, the scene's `env_origins`) is baked into the graph
instead of becoming a slot.

The action slot is the whole vector the policy last output, after `clip_actions`. A
term-scoped `last_action(action_name=...)` reads the same slot, and the graph slices that
action term's columns out of it.

An event that randomizes the model, as mjlab's `dr.*` do, reads and writes
`env.sim.model`. Each field it reads is a `model` slot naming its elements, since the
browser's model numbers them apart from the trace env's (a dof or `qpos` entry is its
joint's name and an offset); `"default": true` serves the compiled value mjlab's
`get_default_field` returns:

```json
{ "model": "geom_friction", "element": "geom", "names": ["robot/left_foot1_collision"], "input": "model__geom_friction", "shape": [1, 1, 3] }
```

Each write is a `kind: "model"` write target naming the field, the elements, and the cell
within its element's row each output value goes to. The browser records the compiled
values before writing, so an MDP switch restores them, and runs `mj_setConst` when the
event carries `set_const`.

mjlab's `generated_commands` reads a command slot, `{"command": "velocity", "field":
"command"}`, served from that command's current value. A plain scene's trace env holds no
term for a command only the browser drives, so while tracing the build gives it a zero
stand-in of the width it knows: the command's value inputs, or a traced command's state.

Before format 5, a document carried the last action and a command's value as **native
inputs** the orchestrator filled in; the engine still reads them.

### Randomness and state

Term bodies never draw their own random numbers. All randomness comes from a single
seeded PRNG in the TypeScript orchestrator and is passed into the graph as an explicit
`rand` input tensor; the graph's `rand_dim` declares how many values it consumes. The
seed is reachable from the engine API (`termSeed`) and reported back in its state
snapshot, so an app can persist the seed it ran with. The PRNG is reseeded from it at
every scene load and every switch to a policy with a different MDP, so the randomization a
policy starts from does not depend on how long the previous one ran.

Stateful terms (a velocity command holding a heading target, say) are exported the way
an RNN cell is: hidden state promoted to explicit input and output, with the orchestrator
holding it across frames. A reset is not a separate code path; it is the same graph
called with `resample_mask = 1`, and with `reset_mask = 1` for what a term's `reset` adds
(mjlab's `init_velocity_prob` start).

An event written as a class, as mjlab allows, is traced through the instance mjlab built
with the env, or a new one when the scene's events give it other params. An event graph
keeps no state between firings, so a class whose call changes its own state fails the
build, state inside a plain object it keeps included. So does one that keeps the sim's
arrays or a view of them (`env.sim.data.qpos[:]`, a raw warp array), or an entity inside
a plain object, from its `__init__`, since reading them would freeze at build time.

mjlab's command bodies narrow to the envs a draw selected (`env_ids[mask]`,
`mask.nonzero()`) and skip an empty set. The tracer keeps such a set whole and carries the
mask, so a write through it becomes a `where`, an entity write a gated one, and the
emptiness guard is always taken. A trace draws at each range's low end, which every
`draw <= p` selection passes, so each guarded branch makes it into the graph.

!!! note "Replay is approximate, not bit-for-bit"
    Traced term calls are asynchronous, and the runtime skips a call that is still
    in flight rather than blocking the frame. A skipped frame consumes one fewer draw,
    so later draws shift. Terminations are the exception: the step waits for their
    graphs, so a reset lands on the step it does in mjlab. Startup events run before
    the first frame and *are* fully reproducible; a command's resample schedule is
    drawn before the in-flight check and is timing-independent too. Inference adds
    nothing: every graph runs on the same wasm build on every machine.

## Artifact layout

[Output structure](../getting-started/core-concepts.md#output-structure) lists every file
a build writes. For an mjlab velocity task with eleven checkpoints of one run, one traced
command, two reset events and two terminations:

```
dist/
├── manifest.json                        # the one descriptor: format, version, projects → scenes → mdps / policies
└── mjlab_tasks/                         # <project-id>
    ├── licenses/
    │   └── LICENSE.unitree_g1           # the robot's license, once a project
    └── mjlab_velocity_flat_unitree_g1/  # <scene-id>
        ├── scene.mjz                    # the MuJoCo model
        ├── mdp/mdp_0/                   # the run's MDP, traced once for all eleven checkpoints
        │   ├── obs/actor.onnx               # fused observation group
        │   ├── term/terminations.onnx       # fused terminations: time_out, fell_over
        │   ├── command/twist.onnx           # traced command body (stateful)
        │   └── event/
        │       ├── reset_base.onnx
        │       └── reset_robot_joints.onnx
        └── policy/
            ├── model_1000.onnx          # the trained network, one per checkpoint
            └── …
```

The manifest's scene entry lists the MDPs and the policies; each policy entry names its
network (`"onnx": "policy/model_1000.onnx"`) and its MDP by id, and each MDP entry carries
the five term sets with their graph references (`"fused": "mdp/mdp_0/obs/actor.onnx"`).
Every path resolves against the scene directory, and every key is `snake_case`. A key
carrying its default is omitted: `in_keys` when it is `["actor"]`, `out_keys` when it is
`["action"]`. The manifest also stamps `format`, the layout's version (an engine refuses a
document newer than it knows), and `version`, the mjswan release that wrote it.

An MDP is written once however many policies share it. Two policies handed *different*
`MdpConfig`s get `mdp_0` and `mdp_1`, so a group or term name only has to be unique within
one MDP. The two fused groups above would otherwise land on the same file. Events sit in
the MDP like everything else: a policy switch swaps them, and the engine restores the model
values the previous MDP's events changed before running the new one's.

`app.save_document()` packs the manifest and the project directories (nothing of the
engine) into one `.swn` file, a ZIP of this same tree.

## What can fail, and what to do about it

### A term cannot be traced

The build fails and names the term. It never drops one: a missing observation shortens the
vector the policy was trained on, and a missing termination or event leaves the browser
without a reset condition the task is configured to have. Two ways out, both via
[`register_observation`][mjswan.register_observation] and its siblings:

1. **A trace-friendly replacement callable**: same signature, rewritten so
   `torch.onnx.export` can follow it. Reach for this when the task's own function is
   correct but not exportable *as written* (tensor-method RNG, data-dependent control
   flow). This is the usual answer.
2. **A `*Binding` with `ts_src`**: for logic ONNX cannot express at all. `ts_src` is the
   absolute path of a `.ts` file exporting the class named by `ts_name`; the builder
   injects it into the browser bundle. A binding *without* `ts_src` also fails the build:
   mjswan ships no built-in TypeScript term classes, so there is nothing to fall back on.

A name no term looks up, from any of the six `register_*` functions, warns once after the
build, naming the closest name the build did look up: a misspelled registration would
otherwise leave the task's own term running without a word.

Four event terms are exempt, because there is provably nothing for the browser to write:
`randomize_terrain` (one baked terrain, one origin), `encoder_bias` (the runtime applies it
from the policy config), `reset_scene_to_default` (the runtime's own reset already does
it), and a root-state write onto a **fixed-base** entity (which cannot move in mjlab
either: mjlab's manipulation tasks configure `reset_base` on their arms regardless).
Randomization that perturbs `mjModel` rather than `mjData` (geom friction, body COM, geom
colors) traces like any other event: its `env.sim.model` writes become graph outputs the
browser writes into its own model.

A command is a class, so its way out is
[`register_command`][mjswan.register_command]: a `CommandBinding` whose
`trace_override` rebinds the built term's methods before it is traced.
`examples/demo/main.py` does this for mjlab's `LiftingCommandCfg`, whose
`_update_command` calls `env.sim.forward()`, which the tracer refuses. Before a traced
command ships, the build runs its graph against the term's own body on draws that take
each selection both ways; a graph that disagrees fails the build the same way.

Every other graph is checked too. Before an observation, termination or event graph
ships, the build runs the term's own code on the trace inputs and on perturbed ones, and
fails where the graph disagrees: a value the body works out in Python (`.item()`, `bool()`
of a tensor, an `if` on a tensor, a counter) is fixed in the graph. The error names the
term and, where the tracer warned, the line. A read the tracer refuses fails the build even
behind a `getattr` default or `hasattr`, when mjlab's env has the attribute. A graph that
draws its own random numbers (`torch.rand` in a body) is not compared, but like every
graph it must pass `onnx.checker`'s full check, so a malformed graph fails the build
rather than the browser.

In practice tracing failures are rare, because mjlab must run thousands of parallel
environments on a GPU. That forces term bodies to avoid per-environment Python
`if`/`for` over tensor values in favour of masking, which is exactly the shape
`torch.onnx.export` needs.

### A scene has no tracing environment

Tracing needs a live environment to read shapes and resolve `SceneEntityCfg` patterns
into static indices. An [mjlab scene](mjlab.md) builds one from its task automatically. A
plain `add_scene()` scene has none, so a policy with traced terms on it raises. Supply
one explicitly:

```python
from mjswan.mjlab.env import build_single_entity_trace_env

scene = project.add_scene(name="Hovering Box", spec=build_spec(), control_dt=0.02)
scene.set_trace_env(build_single_entity_trace_env(build_spec))
```

`build_single_entity_trace_env` builds a minimal environment out of mjlab's own `Entity`
and `Scene` from a single model spec. It configures no managers and is never stepped: it
is only the tracer's read/write target.

!!! warning "`mjlab` and `torch` are build-time dependencies for traced terms"
    Tracing runs `torch.onnx.export` against a live mjlab environment, so a policy with
    observation or termination terms needs both installed at build time (`pip install
    'mjswan[mjlab]'`). Neither ships to the browser, and a *model-only* scene needs
    neither. See [Installation](../getting-started/installation.md).

### A scene with a policy has no `control_dt`

The MuJoCo model carries only the physics timestep. The rate the *policy* acts at
(mjlab's `timestep * decimation`) is not in the model, and nothing else can supply it. A
wrong control rate raises no error at playback; it just runs the policy at a speed it was
never trained for. So the build requires it:

```python
project.add_scene(name="Robot", spec=spec, control_dt=0.02)  # 50 Hz
```

`add_scene_mjlab` fills it in from the task.

## Next steps

- [MDP Terms](policy-config.md): the practical reference for the term kwargs
- [Using mjlab](mjlab.md): visualize a trained mjlab task
- [Python API](../api/core.md): every public symbol
