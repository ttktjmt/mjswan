/**
 * Native Event-mode dispatch: the interval, reset and startup trigger *semantics* ported
 * from mjlab, expressed as scalars, not tensors.
 */
import { describe, expect, it } from 'vitest';

import { SeededRng } from '../../rng';
import { IntervalTrigger, ResetTrigger, StartupTrigger } from '../triggers';

describe('IntervalTrigger', () => {
  it('does not fire before the interval elapses', () => {
    const t = new IntervalTrigger({ intervalRangeS: [1.0, 1.0] }, new SeededRng(1));
    let fired = 0;
    for (let i = 0; i < 9; i++) if (t.tick(0.1)) fired++;
    expect(fired).toBe(0);
  });

  it('fires once the interval elapses, then resamples', () => {
    const t = new IntervalTrigger({ intervalRangeS: [1.0, 1.0] }, new SeededRng(1));
    let fired = 0;
    for (let i = 0; i < 12; i++) if (t.tick(0.25)) fired++;
    expect(fired).toBe(3);
  });

  it('samples the interval from its range', () => {
    const t = new IntervalTrigger({ intervalRangeS: [1.0, 3.0] }, new SeededRng(42));
    expect(t.secondsUntilNextFiring).toBeGreaterThanOrEqual(1.0);
    expect(t.secondsUntilNextFiring).toBeLessThan(3.0);
  });

  it('fires only once for a dt spanning several intervals (no catch-up burst)', () => {
    const t = new IntervalTrigger({ intervalRangeS: [0.1, 0.1] }, new SeededRng(3));
    expect(t.tick(1.0)).toBe(true);
    // The overshoot must not leave the timer negative and fire again next frame.
    expect(t.secondsUntilNextFiring).toBeGreaterThan(0);
  });

  it('starts each wait from its new draw, not less the overshoot, as mjlab does', () => {
    // mjlab's `EventManager.apply` assigns the draw: 0.3 s steps against 1.0 s fire every 4th.
    const t = new IntervalTrigger({ intervalRangeS: [1.0, 1.0] }, new SeededRng(1));
    const fired: number[] = [];
    for (let i = 1; i <= 20; i++) if (t.tick(0.3)) fired.push(i);
    expect(fired).toEqual([4, 8, 12, 16, 20]);
  });

  it("fires on the step the wait runs out, within mjlab's 1e-6 of zero", () => {
    // Ten 0.1 s steps leave 1.4e-16 of a second.
    const t = new IntervalTrigger({ intervalRangeS: [1.0, 1.0] }, new SeededRng(1));
    const fired: number[] = [];
    for (let i = 1; i <= 30; i++) if (t.tick(0.1)) fired.push(i);
    expect(fired).toEqual([10, 20, 30]);
  });

  it('does not fire while disarmed, and does not bank the wait', () => {
    const t = new IntervalTrigger({ intervalRangeS: [1.0, 1.0] }, new SeededRng(1));
    t.setArmed(false);
    let fired = 0;
    for (let i = 0; i < 40; i++) if (t.tick(0.25)) fired++;
    expect(fired).toBe(0);
    expect(t.isArmed).toBe(false);

    t.setArmed(true);
    expect(t.isArmed).toBe(true);
    expect(t.secondsUntilNextFiring).toBeCloseTo(1.0, 6);
    for (let i = 0; i < 3; i++) expect(t.tick(0.25)).toBe(false);
    expect(t.tick(0.25)).toBe(true);
  });

  it('arming an already-armed timer leaves its countdown alone', () => {
    const t = new IntervalTrigger({ intervalRangeS: [1.0, 1.0] }, new SeededRng(1));
    t.tick(0.75);
    t.setArmed(true);
    expect(t.secondsUntilNextFiring).toBeCloseTo(0.25, 6);
  });

  it('per-episode timers restart on reset; global timers keep running', () => {
    const perEpisode = new IntervalTrigger(
      { intervalRangeS: [1.0, 1.0], isGlobalTime: false },
      new SeededRng(1),
    );
    perEpisode.tick(0.9);
    expect(perEpisode.secondsUntilNextFiring).toBeCloseTo(0.1, 6);
    perEpisode.onReset();
    expect(perEpisode.secondsUntilNextFiring).toBeCloseTo(1.0, 6);

    const global = new IntervalTrigger(
      { intervalRangeS: [1.0, 1.0], isGlobalTime: true },
      new SeededRng(1),
    );
    global.tick(0.9);
    global.onReset();
    expect(global.secondsUntilNextFiring).toBeCloseTo(0.1, 6);
  });

  it('is reproducible from a seed (replay)', () => {
    const run = (): number[] => {
      const t = new IntervalTrigger({ intervalRangeS: [1.0, 3.0] }, new SeededRng(7));
      const firings: number[] = [];
      for (let i = 0; i < 200; i++) if (t.tick(0.05)) firings.push(i);
      return firings;
    };
    expect(run()).toEqual(run());
  });
});

describe('StartupTrigger', () => {
  it('fires exactly once', () => {
    const t = new StartupTrigger();
    expect(t.take()).toBe(true);
    expect(t.take()).toBe(false);
    expect(t.take()).toBe(false);
    expect(t.hasFired).toBe(true);
  });
});

describe('ResetTrigger', () => {
  it('fires on every reset when ungated', () => {
    const t = new ResetTrigger();
    expect(t.take()).toBe(true);
    expect(t.take()).toBe(true);
  });

  it('suppresses a reset that arrives too soon (min_step_count_between_reset)', () => {
    const t = new ResetTrigger({ minStepCountBetweenReset: 5 });
    expect(t.take()).toBe(true); // first reset always allowed
    expect(t.take()).toBe(false); // immediately after → gated
    for (let i = 0; i < 5; i++) t.step();
    expect(t.take()).toBe(true); // enough steps have passed
  });
});
