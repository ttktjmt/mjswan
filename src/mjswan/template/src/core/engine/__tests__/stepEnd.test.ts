import { describe, expect, it } from 'vitest';

import { endStep, type StepEnd } from '../stepEnd';

/** An event's graph answers a macrotask later, as ONNX Runtime does. */
const later = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

function recording(resets: boolean): { step: StepEnd; calls: string[] } {
  const calls: string[] = [];
  return {
    calls,
    step: {
      terminate: async () => {
        await later();
        calls.push('terminate');
        return resets;
      },
      interval: async () => {
        await later();
        calls.push('interval');
      },
      reset: async () => {
        await later();
        calls.push('reset');
      },
      forward: () => calls.push('forward'),
      commands: (afterReset) => calls.push(afterReset ? 'commands after a reset' : 'commands'),
    },
  };
}

describe('endStep', () => {
  it("runs the step's interval events before its reset, and both before the command update", async () => {
    // mjlab 1.6.0's `ManagerBasedRlEnv.step`, each part landed before the next starts.
    const { step, calls } = recording(true);
    await endStep(step);
    expect(calls).toEqual(['terminate', 'interval', 'reset', 'forward', 'commands after a reset']);
  });

  it('runs the interval events before the forward and the command update on a step that does not reset', async () => {
    const { step, calls } = recording(false);
    await endStep(step);
    expect(calls).toEqual(['terminate', 'interval', 'forward', 'commands']);
  });
});
