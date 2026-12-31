/**
 * An observation term's delay through `PolicyRunner`, against mjlab's own `DelayBuffer`
 * (`tests/dump_observation_delay_fixture.py`): on mjlab's draws, the policy reads the frame
 * mjlab served at every step, across a reset. A wrong lag is the right width, so nothing
 * else would say so.
 */
import { describe, expect, it } from 'vitest';

import { OnnxSessionCache, type OnnxSession } from '../../onnx/session';
import { PolicyRunner } from '../../policy/PolicyRunner';
import type { PolicyConfig, PolicyRunnerContext, PolicyState } from '../../policy/types';
import { SeededRng } from '../../rng';
import fixture from './fixtures/observationDelay.json';

type Case = {
  delay: Record<string, unknown>;
  episodes: Array<{ reset: number[]; steps: Array<{ served: number; draws: number[] }> }>;
};

const STATE = {} as PolicyState;

/** A traced term whose frame `i` holds `i`, with whatever its entry adds, in a runner. */
async function runner(entry: Record<string, unknown>, rng?: { next(): number }): Promise<PolicyRunner> {
  let frame = 0;
  const session = {
    run: async () => ({ obs: { data: Float32Array.of(++frame), dims: [1, 1] } }),
  } as unknown as OnnxSession;
  const onnxSessions = new OnnxSessionCache(() => Promise.resolve(session));
  await onnxSessions.load([{ name: 'obs/x.onnx', data: new ArrayBuffer(0) }]);
  const config = { observations: { actor: [{ name: 'x', onnx: 'obs/x.onnx', size: 1, ...entry }] } };
  const instance = new PolicyRunner(config as unknown as PolicyConfig, {
    onnxSessions,
    readOnnxSlot: () => null,
    rng,
  });
  await instance.init({} as PolicyRunnerContext);
  return instance;
}

const read = async (instance: PolicyRunner): Promise<number[]> =>
  Array.from((await instance.collectObservationsByKey(STATE)).actor);

describe('an observation delay', () => {
  it.each(Object.entries(fixture as Record<string, Case>))("serves mjlab's frames: %s", async (_name, { delay, episodes }) => {
    let draws: number[] = [];
    const next = () => {
      if (draws.length === 0) throw new Error('a draw mjlab did not make');
      return draws.shift()!;
    };
    const instance = await runner({ delay }, { next });
    for (const { reset, steps } of episodes) {
      draws = [...reset];
      instance.reset(STATE);
      expect(draws).toEqual([]);
      for (const step of steps) {
        draws = [...step.draws];
        expect(await read(instance)).toEqual([step.served]);
        expect(draws).toEqual([]);
      }
    }
  });

  it('comes after the clip and scale, and before the history', async () => {
    const entry = { clip: [0, 3], scale: 10, delay: { min_lag: 1, max_lag: 1 }, history_length: 2 };
    const instance = await runner(entry, new SeededRng(1));
    instance.reset(STATE);
    const seen: number[][] = [];
    for (let i = 0; i < 5; i++) seen.push(await read(instance));
    // Frames 1 to 5 clip to 3 and scale to 10 to 30; each is read a step late, then stacked.
    expect(seen).toEqual([[10, 10], [10, 10], [10, 20], [20, 30], [30, 30]]);
  });

  it('is none where mjlab builds none, and an error where nothing can draw it', async () => {
    const plain = await runner({ delay: { min_lag: 0, max_lag: 0 } });
    plain.reset(STATE);
    expect([await read(plain), await read(plain)]).toEqual([[1], [2]]);
    await expect(runner({ delay: { max_lag: 1 } })).rejects.toThrow(/"x" is delayed/);
  });
});
