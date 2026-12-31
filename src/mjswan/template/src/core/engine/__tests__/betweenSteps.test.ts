/**
 * What is asked for by hand against the step it could collide with, through the real
 * `ControlStep`. The runtime needs WebGL to instantiate, so the loop here is its own in small:
 * a step begins by draining the requests, and pausing flushes them.
 */
import { describe, expect, it, vi } from 'vitest';

import { BetweenSteps } from '../betweenSteps';
import { ControlStep } from '../controlStep';

/** A graph's answer, a macrotask or more later. */
const later = (ms = 0) => new Promise<void>((resolve) => setTimeout(resolve, ms));

function simulation({ decimation = 2 } = {}) {
  const log: string[] = [];
  const sim = { running: false, settled: () => Promise.resolve() };
  const step: ControlStep = new ControlStep({
    decimation: () => decimation,
    begin: async () => {
      await requests.drain();
      log.push('begin');
      await later(); // Inference.
      log.push('act');
    },
    resume: () => requests.landed(),
    physics: (from, to) => (log.push(`physics ${from}-${to}`), false),
    end: async () => {
      await later(); // Terminations.
      log.push('end');
    },
    snapshot: () => {},
    halted: () => !sim.running,
  });
  const requests: BetweenSteps = new BetweenSteps({
    paused: () => !sim.running,
    stepUnderWay: () => step.underWay(),
    settled: () => sim.settled(),
  });
  const ask = (kind: 'reset' | 'event', name: string = kind) =>
    requests.request(kind, async () => {
      log.push(`${name} starts`);
      if (kind === 'reset') step.restart();
      await later(2);
      log.push(`${name} lands`);
    });
  /** `n` physics steps' worth of real time, as the loop spends it. */
  const spend = (n: number) => step.spend(n, 1, Infinity);
  const pause = () => {
    sim.running = false;
    requests.flush();
  };
  return { sim, log, requests, ask, spend, pause };
}

const STEP = ['begin', 'act', 'physics 0-2', 'end'];
const ran = (name: string) => [`${name} starts`, `${name} lands`];

describe('BetweenSteps', () => {
  it('has the first step after play wait for a reset asked for while paused', async () => {
    const { sim, log, ask, spend } = simulation();
    ask('reset');
    sim.running = true;
    await spend(2);
    expect(log).toEqual([...ran('reset'), ...STEP]);
  });

  it.each(['reset', 'event'] as const)('runs a %s asked for while the step a pause cut short finishes after it', async (kind) => {
    const { sim, log, ask, spend, pause } = simulation();
    sim.running = true;
    const finishing = spend(2);
    pause();
    ask(kind);
    await finishing;
    await later(10);
    expect(log).toEqual([...STEP, ...ran(kind)]);
  });

  it('runs what is asked for while the loop runs before the next step, never within one', async () => {
    const { sim, log, ask, spend } = simulation();
    sim.running = true;
    const running = spend(4);
    ask('event');
    await running;
    expect(log).toEqual([...STEP, ...ran('event'), ...STEP]);
  });

  it('runs what was asked for just before a pause without waiting for play', async () => {
    const { sim, log, ask, spend, pause } = simulation();
    sim.running = true;
    const finishing = spend(2);
    ask('event');
    pause();
    await finishing;
    await later(10);
    expect(log).toEqual([...STEP, ...ran('event')]);
  });

  it('runs one at a time, in the order asked', async () => {
    const { log, requests, ask } = simulation();
    ask('event', 'first');
    ask('reset');
    ask('event', 'last');
    await later();
    await requests.landed();
    expect(log).toEqual([...ran('first'), ...ran('reset'), ...ran('last')]);
  });

  it('waits for a command update under way, whose write would land over it', async () => {
    const { sim, log, requests, ask } = simulation();
    sim.settled = () => later(5).then(() => void log.push('command lands'));
    ask('reset');
    await later();
    await requests.landed();
    expect(log).toEqual(['command lands', ...ran('reset')]);
  });

  it('holds the rest of a step a pause left mid-way for an event under way', async () => {
    const { sim, log, ask, spend, pause } = simulation();
    sim.running = true;
    await spend(1);
    pause();
    ask('event');
    await later();
    sim.running = true;
    await spend(1);
    expect(log).toEqual(['begin', 'act', 'physics 0-1', ...ran('event'), 'physics 1-2', 'end']);
  });

  it('starts the step over after a reset that landed mid-way', async () => {
    const { sim, log, ask, spend, pause } = simulation();
    sim.running = true;
    await spend(1);
    pause();
    ask('reset');
    await later();
    sim.running = true;
    await spend(2);
    expect(log).toEqual(['begin', 'act', 'physics 0-1', ...ran('reset'), ...STEP]);
  });

  it('drops a waiting reset that another settles, and keeps the events', async () => {
    const { sim, log, requests, ask, spend } = simulation();
    sim.running = true;
    ask('reset');
    ask('event');
    expect(requests.cancelResets()).toBe(true);
    expect(requests.cancelResets()).toBe(false);
    await spend(2);
    expect(log).toEqual([...ran('event'), ...STEP]);
  });

  it('forgets what has not started once cleared, and waits for what has', async () => {
    const { log, requests, ask } = simulation();
    ask('event', 'first');
    ask('event', 'last');
    await later();
    requests.clear();
    await requests.landed();
    expect(log).toEqual(ran('first'));
  });

  it('goes on past one that throws', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { log, requests, ask } = simulation();
    requests.request('event', () => Promise.reject(new Error('no session')));
    ask('event');
    await later();
    await requests.landed();
    expect(log).toEqual(ran('event'));
    expect(warn).toHaveBeenCalledOnce();
    warn.mockRestore();
  });

  it('frees a paused request when the step it waits for throws', async () => {
    const log: string[] = [];
    const step = new ControlStep({
      decimation: () => 1,
      begin: () => later().then(() => Promise.reject(new Error('bad config'))),
      physics: () => false,
      end: async () => {},
      snapshot: () => {},
    });
    const requests = new BetweenSteps({
      paused: () => true,
      stepUnderWay: () => step.underWay(),
      settled: async () => {},
    });
    const failing = step.spend(1, 1, Infinity).catch((error: Error) => log.push(error.message));
    requests.request('reset', async () => void log.push('reset'));
    await failing;
    await later();
    expect(log).toContain('reset');
    expect(step.underWay()).toBeNull();
  });
});
