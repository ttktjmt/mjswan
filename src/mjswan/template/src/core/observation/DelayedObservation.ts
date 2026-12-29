/**
 * mjlab's observation delay (`ObservationTermCfg.delay_*`) for one env: a term's frame,
 * clipped and scaled, read `lag` control steps late, before its history stacks it. A port of
 * `DelayBuffer` over `CircularBuffer` at batch size 1, as `compute_group` drives it.
 */

import { LagSchedule, lagSpec, type LagConfig, type LagRng, type LagSpec } from '../lagSchedule';
import type { PolicyRunner } from '../policy/PolicyRunner';
import type { PolicyState } from '../policy/types';
import { ObservationBase, type ObservationConfig } from './ObservationBase';

/** A term's delay, or null where mjlab builds none (`delay_max_lag` 0). */
export function observationDelay(entry: ObservationConfig): LagSpec | null {
  const delay = (entry as { delay?: LagConfig }).delay;
  if (!delay || typeof delay !== 'object') return null;
  const spec = lagSpec(delay);
  return spec.maxLag > 0 ? spec : null;
}

export class DelayedObservation extends ObservationBase {
  private readonly schedule: LagSchedule;
  /** The last `maxLag + 1` frames, newest first; the first after a reset fills them all. */
  private frames: Float32Array[] = [];

  constructor(
    runner: PolicyRunner,
    config: ObservationConfig,
    private readonly base: ObservationBase,
    private readonly spec: LagSpec,
    rng: LagRng,
  ) {
    super(runner, config);
    this.schedule = new LagSchedule(spec, rng);
  }

  get size(): number {
    return this.base.size;
  }

  reset(state?: PolicyState): void {
    this.base.reset?.(state);
    this.frames = [];
    this.schedule.reset();
  }

  update(state: PolicyState): void {
    this.base.update?.(state);
  }

  preload(): Promise<void> {
    return this.base.preload?.() ?? Promise.resolve();
  }

  async compute(state: PolicyState): Promise<Float32Array> {
    // Before the await, so the terms draw in config order whichever graph answers first.
    this.schedule.advance();
    const { lag } = this.schedule;
    const frame = Float32Array.from(await this.base.compute(state));
    if (this.frames.length === 0) this.frames = new Array<Float32Array>(this.spec.maxLag + 1).fill(frame);
    else this.frames = [frame, ...this.frames.slice(0, -1)];
    return Float32Array.from(this.frames[lag]);
  }
}
