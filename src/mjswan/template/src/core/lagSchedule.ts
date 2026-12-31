/**
 * Which lag mjlab's `DelayBuffer` serves at each step, for one env: `_update_lags`, and the
 * phase its `reset` draws. The actuator command delay (`action/commandDelay.ts`) and the
 * observation delay (`observation/DelayedObservation.ts`) both run it.
 */

export interface LagSpec {
  minLag: number;
  maxLag: number;
  /** Chance of keeping the current lag when it would be redrawn. */
  holdProb: number;
  /** Steps between redraws; 0 redraws every step. */
  updatePeriod: number;
  /** Start the redraw schedule at a random phase, as mjlab staggers its envs. */
  perEnvPhase: boolean;
}

/** The manifest's form of a {@link LagSpec}: mjlab's `delay_*` fields. */
export interface LagConfig {
  min_lag?: number;
  max_lag?: number;
  hold_prob?: number;
  update_period?: number;
  per_env_phase?: boolean;
}

/** The draws a schedule makes; `SeededRng` provides them. */
export interface LagRng {
  next(): number;
}

export function lagSpec(config: LagConfig): LagSpec {
  const minLag = Math.max(0, Math.floor(config.min_lag ?? 0));
  return {
    minLag,
    maxLag: Math.max(minLag, Math.floor(config.max_lag ?? minLag)),
    holdProb: config.hold_prob ?? 0,
    updatePeriod: Math.max(0, Math.floor(config.update_period ?? 0)),
    perEnvPhase: config.per_env_phase ?? true,
  };
}

export class LagSchedule {
  /** The lag served now. */
  lag = 0;
  private stepCount = 0;
  private phase = 0;

  constructor(
    private readonly spec: LagSpec,
    private readonly rng: LagRng,
  ) {}

  /** Lag and step count back to 0, and a new phase where the schedule has one. */
  reset(): void {
    this.lag = 0;
    this.stepCount = 0;
    const { updatePeriod, perEnvPhase } = this.spec;
    this.phase = updatePeriod > 0 && perEnvPhase ? this.randint(0, updatePeriod - 1) : 0;
  }

  /** One step of the schedule. */
  advance(): void {
    const { minLag, maxLag, holdProb, updatePeriod } = this.spec;
    let redraw = updatePeriod > 0 ? (this.stepCount + this.phase) % updatePeriod === 0 : true;
    // mjlab draws the candidate every step, redraw or not, so the stream stays aligned.
    const candidate = this.randint(minLag, maxLag);
    if (holdProb > 0) redraw = this.rng.next() >= holdProb && redraw;
    if (redraw) this.lag = candidate;
    this.stepCount += 1;
  }

  private randint(low: number, high: number): number {
    return low + Math.floor(this.rng.next() * (high - low + 1));
  }
}
