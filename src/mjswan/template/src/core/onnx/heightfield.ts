/**
 * A heightfield as mujoco_warp casts rays at it, which is how mjlab's `RayCastSensor` does:
 * its BVH (`build_hfield_bvh`) holds the top surface alone, and a ray that meets it first
 * from below misses the whole heightfield (`ray_mesh_with_bvh` takes the nearest face, then
 * culls a back one). `mj_ray` hits the solid under it too, its base box and its sides.
 */

type MjModel = import('mujoco').MjModel;
type MjData = import('mujoco').MjData;

/** MuJoCo's `mjGEOM_HFIELD`. */
export const HFIELD = 1;
/** How far from the surface a hit may lie and still be on it, in metres. */
const ON_SURFACE = 1e-6;

/** What `mj_ray` hit: the surface from above or from below, or the solid's base or a side. */
export type HeightfieldHit = 'above' | 'below' | 'solid';

/** Which of them a hit `distance` along the ray from `origin` is. */
export type SurfaceTest = (
  origin: ArrayLike<number>,
  direction: ArrayLike<number>,
  distance: number,
) => HeightfieldHit;

/** The test for one heightfield geom, its arrays read once for every ray of a cast. */
export function surfaceTest(mjModel: MjModel, mjData: MjData, geom: number): SurfaceTest {
  const id = mjModel.geom_dataid[geom];
  const [sx, sy, sz] = mjModel.hfield_size.slice(id * 4, id * 4 + 3) as unknown as number[];
  const nrow = mjModel.hfield_nrow[id];
  const ncol = mjModel.hfield_ncol[id];
  const adr = mjModel.hfield_adr[id];
  const data = mjModel.hfield_data;
  const pos = mjData.geom_xpos.slice(geom * 3, geom * 3 + 3);
  const mat = mjData.geom_xmat.slice(geom * 9, geom * 9 + 9);
  const dx = (2 * sx) / (ncol - 1);
  const dy = (2 * sy) / (nrow - 1);
  const height = (row: number, col: number): number => data[adr + row * ncol + col] * sz;
  /** `v`'s component along the geom's own axis `i`: `geom_xmat` is row-major. */
  const along = (i: number, v: ArrayLike<number>): number =>
    mat[i] * v[0] + mat[3 + i] * v[1] + mat[6 + i] * v[2];

  return (origin, direction, distance) => {
    const at = [0, 1, 2].map((k) => origin[k] + direction[k] * distance - pos[k]);
    const x = along(0, at);
    const y = along(1, at);
    if (Math.abs(x) > sx + ON_SURFACE || Math.abs(y) > sy + ON_SURFACE) return 'solid';
    // Columns run along x and rows along y.
    const col = Math.min(Math.max(Math.floor((x + sx) / dx), 0), ncol - 2);
    const row = Math.min(Math.max(Math.floor((y + sy) / dy), 0), nrow - 2);
    const fx = (x + sx) / dx - col;
    const fy = (y + sy) / dy - row;
    const z00 = height(row, col);
    const z11 = height(row + 1, col + 1);
    // Each cell's triangles are (00, 01, 11) and (00, 11, 10), sloping by `ax` and `ay` a cell.
    const lower = fx >= fy;
    const corner = lower ? height(row, col + 1) : height(row + 1, col);
    const ax = lower ? corner - z00 : z11 - corner;
    const ay = lower ? z11 - corner : corner - z00;
    if (Math.abs(along(2, at) - (z00 + fx * ax + fy * ay)) > ON_SURFACE) return 'solid';
    // Against the triangle's upward normal, `(-ax / dx, -ay / dy, 1)`.
    const climb = (along(0, direction) * ax) / dx + (along(1, direction) * ay) / dy;
    return along(2, direction) < climb ? 'above' : 'below';
  };
}
