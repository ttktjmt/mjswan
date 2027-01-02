/** The `mjModel` fields a geom's colour is resolved from. */
export interface GeomRgbaModel {
  geom_rgba: ArrayLike<number>;
  geom_matid: ArrayLike<number>;
  mat_rgba: ArrayLike<number>;
}

export type Rgba = [number, number, number, number];

/**
 * The colour MuJoCo draws geom `g` in, as its `setMaterial` resolves it: the material's,
 * unless the geom's own `rgba` differs from the default (0.5, 0.5, 0.5, 1), which then wins.
 * MuJoCo draws nothing for a result whose alpha is 0.
 */
export function geomRgba(model: GeomRgbaModel, g: number): Rgba {
  return drawnRgba(model.geom_rgba, g, model.geom_matid[g], model.mat_rgba);
}

/** `geomRgba` for anything MuJoCo colours so: row `i` of its own `rgba`, or material `matId`'s. */
export function drawnRgba(rgba: ArrayLike<number>, i: number, matId: number, matRgba: ArrayLike<number>): Rgba {
  const own = row(rgba, i);
  const isDefault = own[0] === 0.5 && own[1] === 0.5 && own[2] === 0.5 && own[3] === 1;
  return matId < 0 || !isDefault ? own : row(matRgba, matId);
}

const row = (rgba: ArrayLike<number>, i: number): Rgba => [
  rgba[i * 4],
  rgba[i * 4 + 1],
  rgba[i * 4 + 2],
  rgba[i * 4 + 3],
];
