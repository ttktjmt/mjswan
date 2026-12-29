/**
 * mjlab's actuator command delay (`ActuatorCfg.delay_*`) for one env: each physics step
 * the actuator acts on the target issued `lag` steps ago, with `lag` drawn from
 * `[min_lag, max_lag]`. A port of `DelayBuffer` over `CircularBuffer` at batch size 1.
 */

import { LagSchedule, lagSpec, type LagConfig, type LagRng, type LagSpec } from '../lagSchedule';

/** One mjlab delay buffer: its setting and the term targets behind it. */
export interface DelaySpec extends LagSpec {
  /** Positions in the term's target list. */
  indices: number[];
}

/** The draws a delay makes; `SeededRng` provides them. */
export type DelayRng = LagRng;

/** The manifest's form of a {@link DelaySpec}, with joints by name. */
export interface DelayConfigEntry extends LagConfig {
  joints: string[];
}

export class CommandDelay {
  private readonly history: Float32Array[];
  private readonly schedule: LagSchedule;
  private pointer = 0;

  constructor(
    readonly spec: DelaySpec,
    rng: DelayRng,
  ) {
    const length = Math.max(spec.maxLag, 0) + 1;
    this.history = Array.from({ length }, () => new Float32Array(spec.indices.length));
    this.schedule = new LagSchedule(spec, rng);
    this.reset();
  }

  /**
   * Start over, as mjlab's entity reset does at an episode's start. It zeroes the targets
   * and writes them once before the next step, so the history starts as that zero frame
   * and the lag schedule has taken its first step.
   */
  reset(): void {
    for (const frame of this.history) frame.fill(0);
    this.schedule.reset();
    this.schedule.advance();
  }

  /** One physics step: push `values` at `spec.indices`, then replace them with the delayed ones. */
  apply(values: Float32Array): void {
    const { indices } = this.spec;
    const size = this.history.length;
    this.pointer = (this.pointer + 1) % size;
    const frame = this.history[this.pointer];
    for (let i = 0; i < indices.length; i++) frame[i] = values[indices[i]];
    this.schedule.advance();
    const source = this.history[(this.pointer - this.schedule.lag + size) % size];
    for (let i = 0; i < indices.length; i++) values[indices[i]] = source[i];
  }
}

/**
 * Each delay entry's joints resolved to positions among `targetNames`. An entry whose
 * joints are all elsewhere is dropped; an unknown joint warns, since its command would
 * then arrive undelayed.
 */
export function resolveDelays(
  entries: readonly DelayConfigEntry[] | undefined,
  targetNames: readonly string[],
  termKey: string,
): DelaySpec[] {
  const specs: DelaySpec[] = [];
  for (const entry of entries ?? []) {
    const indices: number[] = [];
    for (const joint of entry.joints ?? []) {
      const index = targetNames.indexOf(joint);
      if (index >= 0) indices.push(index);
      else console.warn(`[ActionManager] Action term "${termKey}": delay names "${joint}", which it does not drive.`);
    }
    if (indices.length === 0) continue;
    specs.push({ indices, ...lagSpec(entry) });
  }
  return specs;
}
