/** Camera poses as MuJoCo's free camera reads them, so an mjlab view opens on the same side. */
import { describe, expect, it } from 'vitest';

import { threeToMjcCoordinate } from '../../scene/coordinate';
import { NEAR_PLANE, cameraAngles, computeCameraPosition, nearPlane } from '../viewer_config';

function mujocoPosition(distance: number, elevation: number, azimuth: number): number[] {
  return threeToMjcCoordinate(computeCameraPosition([0, 0, 0], distance, elevation, azimuth)).toArray();
}

describe('computeCameraPosition', () => {
  it('places the camera where MuJoCo puts its free camera', () => {
    // mjv_updateScene with Go1's mjlab view (distance 1.5, elevation -10, azimuth 90).
    const [x, y, z] = mujocoPosition(1.5, -10, 90);
    expect(x).toBeCloseTo(0, 6);
    expect(y).toBeCloseTo(-1.477, 3);
    expect(z).toBeCloseTo(0.26, 3);
  });

  it('looks along +x at azimuth 0, from behind a robot that faces it', () => {
    const [x, y] = mujocoPosition(2, 0, 0);
    expect(x).toBeCloseTo(-2, 6);
    expect(y).toBeCloseTo(0, 6);
  });

  it('offsets from the look-at point', () => {
    const position = threeToMjcCoordinate(computeCameraPosition([1, 2, 3], 2, 0, 0));
    expect(position.toArray()).toEqual([expect.closeTo(-1), expect.closeTo(2), expect.closeTo(3)]);
  });
});

describe('cameraAngles', () => {
  it('reads back the pose computeCameraPosition placed', () => {
    for (const [elevation, azimuth] of [
      [-10, 90],
      [-30, -135],
      [20, 170],
      [-45, 0],
    ]) {
      const offset = threeToMjcCoordinate(computeCameraPosition([0, 0, 0], 3, elevation, azimuth));
      const angles = cameraAngles(offset);
      expect(angles.distance).toBeCloseTo(3, 6);
      expect(angles.elevation).toBeCloseTo(elevation, 6);
      expect(angles.azimuth).toBeCloseTo(azimuth, 6);
    }
  });
});

describe('nearPlane', () => {
  it("is MuJoCo's znear * extent at its opening view, 1.5 extents away", () => {
    expect(nearPlane(3, 0.01, false)).toBeCloseTo(0.01 * 2, 9);
  });

  it('moves with the orbit distance, never under the headset plane', () => {
    expect(nearPlane(15, 0.01, false)).toBeCloseTo(0.1, 9);
    expect(nearPlane(0.05, 0.01, false)).toBe(NEAR_PLANE);
  });

  it('stays at the headset plane in a session, whatever the orbit distance', () => {
    expect(nearPlane(15, 0.01, true)).toBe(NEAR_PLANE);
  });
});
