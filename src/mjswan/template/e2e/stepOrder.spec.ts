import { test, expect, type Page } from '@playwright/test';
import type { MjswanEngine } from '../src/engine';

/** What the specs reach into: the runtime behind the engine, its MDP's managers stubbed. */
type Internals = {
  runtime: Record<string, unknown> & {
    commandManager: { update: (dt: number, afterReset: boolean) => void };
    endControlStep(diverged: boolean): Promise<void>;
    beginControlStep(): Promise<void>;
    running: boolean;
  };
};

async function pausedEngine(page: Page): Promise<void> {
  await page.goto('/harness-interaction.html');
  await page.waitForFunction(() => window.__ready === true, undefined, { timeout: 90_000 });
  await page.evaluate(async () => {
    (window.__engine as MjswanEngine).pause();
    await new Promise((resolve) => setTimeout(resolve, 200));
  });
}

// mjlab's `ManagerBasedRlEnv.step`: interval events on the state the physics left, then the reset.
test("a step runs its interval events before its reset and its command update", async ({ page }) => {
  await pausedEngine(page);
  const calls = await page.evaluate(async () => {
    const { runtime } = window.__engine as unknown as Internals;
    const calls: string[] = [];
    const later = () => new Promise((resolve) => setTimeout(resolve, 5));
    runtime.eventManager = {
      tick: () => later().then(() => calls.push('interval event')),
      onReset: () => later().then(() => calls.push('reset event')),
      describe: () => [],
      controls: () => [],
    };
    runtime.terminationManager = {
      evaluate: async () => ({ done: true, frozen: [] }),
      reset: () => calls.push('termination reset'),
      describe: () => [],
    };
    runtime.policyStateBuilder = { build: () => ({}) };
    runtime.commandManager.update = (_dt, afterReset) => calls.push(`command update, after a reset: ${afterReset}`);
    await runtime.endControlStep(false);
    return calls;
  });
  expect(calls).toEqual([
    'interval event',
    'reset event',
    'termination reset',
    'command update, after a reset: true',
  ]);
});

test('the first step after play waits for a reset and an event asked for while paused', async ({ page }) => {
  await pausedEngine(page);
  const calls = await page.evaluate(async () => {
    const engine = window.__engine as MjswanEngine;
    const { runtime } = engine as unknown as Internals;
    const calls: string[] = [];
    const later = () => new Promise((resolve) => setTimeout(resolve, 50));
    runtime.eventManager = {
      onReset: () => later().then(() => calls.push('reset landed')),
      fire: () => later().then(() => calls.push('event landed')),
      describe: () => [],
      controls: () => [],
    };
    engine.reset();
    engine.events.fire('push');
    await runtime.beginControlStep(); // What `play` starts the loop with.
    calls.push('step');
    return calls;
  });
  expect(calls).toEqual(['reset landed', 'event landed', 'step']);
});
