/**
 * A policy's traced actuator laws, run as mjlab's entity runs its actuators: action terms
 * write per-joint position, velocity and effort targets, and every substep each law turns
 * its joints' targets and state into their `ctrl`.
 *
 * Targets persist across substeps and control steps until an episode's reset zeroes them
 * (mjlab's `EntityData.clear_state`), so a joint no term drives is held toward zero, as
 * mjlab holds it. The reset also empties every history a law keeps, and mjlab's reset then
 * writes the controls once, its targets zero, before the first step: a law keeping a
 * history runs once more there, on the episode's first state.
 */

import { ActuatorGraph } from './evaluator';

/** The target an action term writes: mjlab's `joint_{pos,vel,effort}_target`. */
export type TargetKind = 'pos_target' | 'vel_target' | 'effort_target';

/** The target a term of *controlType* sets, as mjlab's term of that kind does. */
export function targetKind(controlType: string): TargetKind {
  if (controlType === 'joint_velocity') return 'vel_target';
  if (controlType === 'torque') return 'effort_target';
  return 'pos_target';
}

/** Where one joint's target lives: a law's input array and the joint's column in it. */
export interface TargetSlot {
  values: Float32Array;
  column: number;
}

/** One law and the model addresses of its joints, in its column order. */
export interface ResolvedActuator {
  name: string;
  graph: ActuatorGraph;
  qposAdr: readonly number[];
  qvelAdr: readonly number[];
  ctrlAdr: readonly number[];
}

export class ActuatorSet {
  private readonly byQpos = new Map<number, { actuator: ResolvedActuator; column: number }>();
  /** The targets a law keeping a history had, while it runs once on zero ones. */
  private readonly held = new Map<ActuatorGraph, Record<TargetKind, Float32Array>>();
  /** Whether the next `apply` starts an episode. */
  private starting = true;

  constructor(readonly actuators: readonly ResolvedActuator[]) {
    for (const actuator of actuators) {
      actuator.qposAdr.forEach((adr, column) => this.byQpos.set(adr, { actuator, column }));
      const { graph } = actuator;
      if (graph.keepsState) {
        const width = graph.inputs.pos.length;
        this.held.set(graph, {
          pos_target: new Float32Array(width),
          vel_target: new Float32Array(width),
          effort_target: new Float32Array(width),
        });
      }
    }
  }

  /** Where a term writes the *kind* target of the joint at *qposAdr*, or null when no law drives it. */
  targetOf(qposAdr: number, kind: TargetKind): TargetSlot | null {
    const found = this.byQpos.get(qposAdr);
    return found ? { values: found.actuator.graph.inputs[kind], column: found.column } : null;
  }

  /**
   * mjlab's `clear_state` and actuator reset, at an episode's start: every target back
   * to zero, and every history a law keeps emptied.
   */
  reset(): void {
    for (const { graph } of this.actuators) {
      graph.inputs.pos_target.fill(0);
      graph.inputs.vel_target.fill(0);
      graph.inputs.effort_target.fill(0);
      graph.resetState();
    }
    this.starting = true;
  }

  /** Every law on the state the last `mj_step` left, each writing its joints' `ctrl`. */
  apply(qpos: ArrayLike<number>, qvel: ArrayLike<number>, ctrl: { [index: number]: number }): void {
    if (this.starting) {
      this.starting = false;
      this.startHistories(qpos, qvel);
    }
    for (const { graph, qposAdr, qvelAdr, ctrlAdr } of this.actuators) {
      readState(graph, qposAdr, qvelAdr, qpos, qvel);
      const torque = graph.run();
      for (let c = 0; c < ctrlAdr.length; c++) {
        if (ctrlAdr[c] >= 0) ctrl[ctrlAdr[c]] = torque[c];
      }
    }
  }

  /**
   * mjlab's write of the controls as an episode starts, which `env.reset` makes after the
   * reset terms and before the first step: each law keeping a history runs once on the
   * episode's first state and zero targets, its torque unused, so its history starts from
   * that frame as mjlab's does. The terms' targets for the first substep are put back.
   */
  private startHistories(qpos: ArrayLike<number>, qvel: ArrayLike<number>): void {
    for (const { graph, qposAdr, qvelAdr } of this.actuators) {
      const held = this.held.get(graph);
      if (!held) continue;
      for (const kind of TARGET_KINDS) {
        held[kind].set(graph.inputs[kind]);
        graph.inputs[kind].fill(0);
      }
      readState(graph, qposAdr, qvelAdr, qpos, qvel);
      graph.run();
      for (const kind of TARGET_KINDS) graph.inputs[kind].set(held[kind]);
    }
  }
}

const TARGET_KINDS: readonly TargetKind[] = ['pos_target', 'vel_target', 'effort_target'];

/** The law's joints' positions and velocities, read off the model's state. */
function readState(
  graph: ActuatorGraph,
  qposAdr: readonly number[],
  qvelAdr: readonly number[],
  qpos: ArrayLike<number>,
  qvel: ArrayLike<number>,
): void {
  const { pos, vel } = graph.inputs;
  for (let c = 0; c < qposAdr.length; c++) {
    pos[c] = qpos[qposAdr[c]];
    vel[c] = qvel[qvelAdr[c]];
  }
}
