import { test, expect, type Page } from '@playwright/test';
import type { MjswanEngine } from '../src/engine';

async function runHarness(page: Page, query = ''): Promise<{ result: Window['__harness']; pageErrors: string[] }> {
  const pageErrors: string[] = [];
  page.on('pageerror', (err) => pageErrors.push(String(err)));

  await page.goto(`/harness.html${query}`);
  await page.waitForFunction(() => window.__harness !== undefined, undefined, { timeout: 60_000 });
  return { result: await page.evaluate(() => window.__harness), pageErrors };
}

// Runtime-tier acceptance: a real browser loads the React-free harness, `createEngine`
// builds a scene from `.mjz` bytes, and the captured frame must be a non-blank render.
test('createEngine renders a scene from bytes, React-free', async ({ page }) => {
  const { result, pageErrors } = await runHarness(page);
  expect(result?.ok, result?.error).toBe(true);
  expect(result?.running).toBe(true);
  expect(result?.nonBlank, `luminance range ${JSON.stringify(result?.luminanceRange)}`).toBe(true);
  // An app has to be able to choose the term seed and read back the one in use, or a
  // recorded session has nothing to replay from. The harness's 0xc0ffee differs from
  // the built-in default, so a dropped option shows up rather than falling back.
  expect(result?.termSeed).toBe(0xc0ffee);
  expect(pageErrors).toEqual([]);
});

// `container.mjb`: `container.mjz` saved by the pinned Python mujoco, textures shrunk.
// An `.mjb` loads only in the MuJoCo that saved it: rewrite it when the pin moves.
test('createEngine renders the .mjb that add_scene(model=...) writes', async ({ page }) => {
  const { result, pageErrors } = await runHarness(page, '?scene=/fixtures/container.mjb&format=mjb');
  expect(result?.ok, result?.error).toBe(true);
  expect(result?.running).toBe(true);
  expect(result?.nonBlank, `luminance range ${JSON.stringify(result?.luminanceRange)}`).toBe(true);
  expect(pageErrors).toEqual([]);
});

// The switch path: the first scene's model is freed before the second loads.
test('createEngine renders after switching scenes', async ({ page }) => {
  const { result, pageErrors } = await runHarness(page, '?loads=2');
  expect(result?.ok, result?.error).toBe(true);
  expect(result?.running).toBe(true);
  expect(result?.nonBlank, `luminance range ${JSON.stringify(result?.luminanceRange)}`).toBe(true);
  expect(pageErrors).toEqual([]);
});

// `captureThumbnail` draws between two frames, so it takes the depth range of the new view.
test('a thumbnail taken right after the camera moves in clips nothing', async ({ page }) => {
  await page.goto('/harness-interaction.html');
  await page.waitForFunction(() => window.__ready === true, undefined, { timeout: 90_000 });
  const [moved, settled] = await page.evaluate(async () => {
    const engine = window.__engine as MjswanEngine;
    const frames = () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const luminance = async () => {
      const bitmap = await createImageBitmap(await engine.captureThumbnail({ maxDim: 64 }));
      const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext('2d')!;
      context.drawImage(bitmap, 0, 0);
      const { data } = context.getImageData(0, 0, bitmap.width, bitmap.height);
      return data.reduce((sum, value, i) => (i % 4 === 3 ? sum : sum + value), 0) / (data.length * 0.75);
    };
    engine.pause();
    engine.camera.setTracking(false);
    engine.camera.set({ lookat: [0, 0, 0.3], distance: 300, elevation: -20 });
    await frames();
    engine.camera.set({ distance: 1 });
    const now = await luminance();
    await frames();
    return [now, await luminance()];
  });
  expect(settled).toBeGreaterThan(8);
  expect(moved).toBeCloseTo(settled, 0);
});
