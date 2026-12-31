/**
 * The part of a control step after the physics, in the order of mjlab's
 * `ManagerBasedRlEnv.step`:
 *
 *     termination  →  event(mode="interval")  →  reset  →  forward  →  command update
 *
 * An interval event runs on the state the physics left, and a reset writes over it. A command
 * update runs last, so what it writes (a clip's restart) is not pushed by that step's event.
 *
 * A free function, as `resetChain.ts` is, so the ordering has a test.
 */
export interface StepEnd {
  /** Resolves true when the step ends the episode. */
  terminate(): Promise<boolean>;
  interval(): Promise<void>;
  /** mjlab's `_reset_idx`. */
  reset(): Promise<void>;
  /** The step's one forward, which publishes what the events and the reset wrote. */
  forward(): void;
  /** `afterReset`: mjlab gives a reset env a `dt` of 0. */
  commands(afterReset: boolean): void;
}

export async function endStep(step: StepEnd): Promise<void> {
  const reset = await step.terminate();
  await step.interval();
  if (reset) await step.reset();
  step.forward();
  step.commands(reset);
}
