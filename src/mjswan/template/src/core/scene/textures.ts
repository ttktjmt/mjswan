import * as THREE from 'three';
import type { MainModule, MjModel } from 'mujoco';

/** The largest texture and cube face the GPU takes, as `WebGLRenderer.capabilities` gives them. */
export type TextureLimits = Pick<THREE.WebGLCapabilities, 'maxTextureSize' | 'maxCubemapSize'>;

const NO_LIMITS: TextureLimits = { maxTextureSize: Infinity, maxCubemapSize: Infinity };

interface CreateTextureParams {
  mujoco: MainModule;
  mjModel: MjModel;
  texId: number;
  /** A cube texture's faces, as indices into MuJoCo's order (+X, -X, +Y, -Y, +Z, -Z). */
  cubeFaceOrder?: number[];
  limits?: TextureLimits;
}

function expandChannelsToRGBA(src: Uint8Array, dest: Uint8Array, nchannel: number): void {
  const pixelCount = dest.length / 4;

  switch (nchannel) {
    case 1:
      for (let p = 0; p < pixelCount; p++) {
        const l = src[p];
        dest[p * 4 + 0] = l;
        dest[p * 4 + 1] = l;
        dest[p * 4 + 2] = l;
        dest[p * 4 + 3] = 255;
      }
      break;
    case 2:
      for (let p = 0; p < pixelCount; p++) {
        const l = src[p * 2 + 0];
        const a = src[p * 2 + 1];
        dest[p * 4 + 0] = l;
        dest[p * 4 + 1] = l;
        dest[p * 4 + 2] = l;
        dest[p * 4 + 3] = a;
      }
      break;
    case 3:
      for (let p = 0; p < pixelCount; p++) {
        dest[p * 4 + 0] = src[p * 3 + 0];
        dest[p * 4 + 1] = src[p * 3 + 1];
        dest[p * 4 + 2] = src[p * 3 + 2];
        dest[p * 4 + 3] = 255;
      }
      break;
    case 4:
      dest.set(src);
      break;
    default:
      for (let p = 0; p < pixelCount; p++) {
        const l = p < src.length ? src[p] : 0;
        dest[p * 4 + 0] = l;
        dest[p * 4 + 1] = l;
        dest[p * 4 + 2] = l;
        dest[p * 4 + 3] = 255;
      }
  }
}

/**
 * The size an image fits `limit` at, its sides kept in ratio: three shrinks an image or a
 * canvas over the GPU's limit, but uploads a `DataTexture` as it is, and the upload fails.
 */
function fit(texId: number, width: number, height: number, limit: number): [number, number] {
  const longest = Math.max(width, height);
  if (longest <= limit) return [width, height];
  const w = Math.max(1, Math.round((width * limit) / longest));
  const h = Math.max(1, Math.round((height * limit) / longest));
  console.warn(`Texture ${texId} is ${width}x${height}, over this GPU's limit of ${limit}: drawn at ${w}x${h}`);
  return [w, h];
}

/**
 * For each of `to` pixels along a side of `from`: the `first` source pixel it covers, then, from
 * `start`, the `part` of that one and of each next one it covers. Counted in 1 / (from * to)
 * of the side, every edge falls on a whole number, so every sum below is whole and exact.
 */
function coverage(from: number, to: number) {
  const first = new Int32Array(to);
  const start = new Int32Array(to + 1);
  const parts: number[] = [];
  for (let o = 0; o < to; o++) {
    const a = o * from;
    const b = a + from;
    first[o] = Math.floor(a / to);
    start[o] = parts.length;
    for (let i = first[o]; i * to < b; i++) parts.push(Math.min(b, (i + 1) * to) - Math.max(a, i * to));
  }
  start[to] = parts.length;
  return { first, start, part: Float64Array.from(parts) };
}

/**
 * An image of any channel count scaled down to `w` by `h`, each pixel the mean of the area
 * it covers: a source pixel it covers in part counts by the part covered.
 */
function shrink(src: Uint8Array, width: number, height: number, channels: number, w: number, h: number): Uint8Array {
  const across = coverage(width, w);
  const down = coverage(height, h);
  const rowLength = width * channels;
  const rows = new Float64Array(rowLength);
  const dst = new Uint8Array(w * h * channels);
  for (let y = 0, d = 0; y < h; y++) {
    rows.fill(0);
    for (let k = down.start[y], s = down.first[y] * rowLength; k < down.start[y + 1]; k++) {
      const part = down.part[k];
      for (let i = 0; i < rowLength; i++, s++) rows[i] += src[s] * part;
    }
    for (let x = 0; x < w; x++) {
      const end = across.start[x + 1];
      for (let c = 0; c < channels; c++, d++) {
        let sum = 0;
        for (let k = across.start[x], i = across.first[x] * channels + c; k < end; k++, i += channels) {
          sum += rows[i] * across.part[k];
        }
        dst[d] = Math.round(sum / (width * height));
      }
    }
  }
  return dst;
}

function create2DTexture(mjModel: MjModel, texId: number, limit: number): THREE.DataTexture | null {
  const width = mjModel.tex_width ? Number(mjModel.tex_width[texId]) : 0;
  const height = mjModel.tex_height ? Number(mjModel.tex_height[texId]) : 0;
  if (!width || !height) {
    return null;
  }

  const texAdr = mjModel.tex_adr ? Number(mjModel.tex_adr[texId]) : 0;
  const nchannel = mjModel.tex_nchannel ? Number(mjModel.tex_nchannel[texId]) : 0;

  if (nchannel < 1 || nchannel > 4) {
    console.warn(`Invalid channel count ${nchannel} for texture ${texId}`);
    return null;
  }

  const pixelCount = width * height;
  const srcByteCount = pixelCount * nchannel;

  if (!mjModel.tex_data || mjModel.tex_data.length < texAdr + srcByteCount) {
    console.warn(`Insufficient texture data for texture ${texId}`);
    return null;
  }

  const src = mjModel.tex_data.subarray(texAdr, texAdr + srcByteCount);
  const [w, h] = fit(texId, width, height, limit);
  const textureData = new Uint8Array(w * h * 4);
  expandChannelsToRGBA(w < width || h < height ? shrink(src, width, height, nchannel, w, h) : src, textureData, nchannel);

  const texture = new THREE.DataTexture(textureData, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.needsUpdate = true;
  texture.flipY = false;
  texture.anisotropy = 4;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;

  return texture;
}

/** Reverses each row of a square RGBA face in place. */
function mirrorRows(face: Uint8Array, size: number): void {
  const pixels = new Uint32Array(face.buffer, face.byteOffset, face.length / 4);
  for (let row = 0; row < pixels.length; row += size) pixels.subarray(row, row + size).reverse();
}

/**
 * The faces go to WebGL as bytes, as a 2D texture's do: a 2D canvas between them can hand
 * WebGL an empty face, or another face's image, with no error (Firefox for Android).
 * `mirror` reverses each face's rows: MuJoCo's cubemap is seen from outside, a skybox from inside.
 */
function createCubeTexture(
  mjModel: MjModel,
  texId: number,
  faceOrder = [3, 2, 0, 1, 4, 5],
  mirror = false,
  maxCubemapSize = Infinity,
): THREE.CubeTexture | null {
  const width = mjModel.tex_width ? Number(mjModel.tex_width[texId]) : 0;
  const height = mjModel.tex_height ? Number(mjModel.tex_height[texId]) : 0;

  if (!width || !height) {
    return null;
  }

  const faceSize = width;
  let faceHeight: number;
  let isRepeated: boolean;

  if (height === width) {
    isRepeated = true;
    faceHeight = height;
  } else if (height === 6 * width) {
    isRepeated = false;
    faceHeight = width;
  } else {
    console.warn(`Invalid dimensions for cube texture texId ${texId}: ${width}x${height}`);
    return null;
  }

  if (faceSize !== faceHeight) {
    console.warn(`Non-square faces for cube texture texId ${texId}`);
    return null;
  }

  const texAdr = mjModel.tex_adr ? Number(mjModel.tex_adr[texId]) : 0;
  const nchannel = mjModel.tex_nchannel ? Number(mjModel.tex_nchannel[texId]) : 0;

  const facePixelCount = faceSize * faceHeight;
  const faceSrcByteCount = facePixelCount * nchannel;
  const [targetSize] = fit(texId, faceSize, faceHeight, maxCubemapSize);

  const faces: Uint8Array[] = [];

  for (let faceIdx = 0; faceIdx < 6; faceIdx++) {
    const faceOffset = texAdr + (isRepeated ? 0 : faceIdx * faceSrcByteCount);

    if (!mjModel.tex_data || mjModel.tex_data.length < faceOffset + faceSrcByteCount) {
      console.warn(`Insufficient texture data for cube face ${faceIdx} in texId ${texId}`);
      return null;
    }

    const src = mjModel.tex_data.subarray(faceOffset, faceOffset + faceSrcByteCount);
    const face = targetSize < faceSize ? shrink(src, faceSize, faceSize, nchannel, targetSize, targetSize) : src;
    const faceData = new Uint8Array(targetSize * targetSize * 4);
    expandChannelsToRGBA(face, faceData, nchannel);
    // Mirroring after the shrink gives the same pixels: each pixel's span is mirrored too.
    if (mirror) mirrorRows(faceData, targetSize);
    faces.push(faceData);
  }

  const images = faceOrder.map((i) => new THREE.DataTexture(faces[i], targetSize, targetSize));
  const cubeTexture = new THREE.CubeTexture(images as unknown as HTMLImageElement[]);

  cubeTexture.needsUpdate = true;
  cubeTexture.format = THREE.RGBAFormat;
  cubeTexture.flipY = false;
  cubeTexture.magFilter = THREE.LinearFilter;
  cubeTexture.minFilter = THREE.LinearFilter;
  cubeTexture.generateMipmaps = false;

  return cubeTexture;
}

/**
 * MuJoCo's Filament renderer decodes an sRGB texture as it is sampled, and reads any other
 * (`linear`, or `auto` on an image that does not say) as written; its classic renderer
 * does so for a 2D texture, and uploads a cube or skybox as stored (`SceneGraphics.apply`).
 */
function colorSpaceOf(mujoco: MainModule, mjModel: MjModel, texId: number): THREE.ColorSpace {
  const srgb = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB.value;
  return Number(mjModel.tex_colorspace?.[texId]) === srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
}

export function createTexture({
  mujoco,
  mjModel,
  texId,
  cubeFaceOrder,
  limits = NO_LIMITS,
}: CreateTextureParams): THREE.Texture | null {
  if (!mjModel || texId < 0) {
    return null;
  }

  const type = mjModel.tex_type ? Number(mjModel.tex_type[texId]) : mujoco.mjtTexture.mjTEXTURE_2D.value;

  let texture: THREE.Texture | null = null;
  if (type === mujoco.mjtTexture.mjTEXTURE_2D.value) {
    texture = create2DTexture(mjModel, texId, limits.maxTextureSize);
  } else if (type === mujoco.mjtTexture.mjTEXTURE_CUBE.value) {
    texture = createCubeTexture(mjModel, texId, cubeFaceOrder, false, limits.maxCubemapSize);
  } else {
    console.warn(`Unsupported texture type ${type} for texId: ${texId}`);
  }
  if (texture) texture.colorSpace = colorSpaceOf(mujoco, mjModel, texId);
  return texture;
}

export function createSkyboxTexture(
  mujoco: MainModule,
  mjModel: MjModel,
  limits = NO_LIMITS,
): THREE.CubeTexture | null {
  if (!mjModel.tex_type) {
    return null;
  }
  for (let i = 0; i < mjModel.ntex; i++) {
    if (Number(mjModel.tex_type[i]) === mujoco.mjtTexture.mjTEXTURE_SKYBOX.value) {
      // Use identity face order: MuJoCo stores skybox faces with +Z (index 2) as up and -Z (index 3) as down,
      // which maps directly to Three.js +Y (index 2) up and -Y (index 3) down in the CubeTexture layout.
      const cube = createCubeTexture(mjModel, i, [0, 1, 2, 3, 4, 5], true, limits.maxCubemapSize);
      if (cube) cube.colorSpace = colorSpaceOf(mujoco, mjModel, i);
      return cube;
    }
  }
  return null;
}

/**
 * An sRGB cube texture decoded into linear half floats, read as written: what Filament
 * draws an sRGB sky as.
 */
export function linearCube(cube: THREE.CubeTexture): THREE.CubeTexture {
  const decode = new Uint16Array(256);
  const colour = new THREE.Color();
  for (let i = 0; i < 256; i++) {
    decode[i] = THREE.DataUtils.toHalfFloat(colour.setRGB(i / 255, i / 255, i / 255, THREE.SRGBColorSpace).r);
  }
  const faces = (cube.image as unknown as THREE.DataTexture[]).map(({ image }) => {
    const { data, width, height } = image as { data: Uint8Array; width: number; height: number };
    const half = new Uint16Array(data.length);
    for (let i = 0; i < data.length; i += 4) {
      half[i] = decode[data[i]];
      half[i + 1] = decode[data[i + 1]];
      half[i + 2] = decode[data[i + 2]];
      half[i + 3] = THREE.DataUtils.toHalfFloat(data[i + 3] / 255);
    }
    return new THREE.DataTexture(half, width, height, THREE.RGBAFormat, THREE.HalfFloatType);
  });
  const linear = new THREE.CubeTexture(faces as unknown as HTMLImageElement[]);
  linear.format = THREE.RGBAFormat;
  linear.type = THREE.HalfFloatType;
  linear.colorSpace = THREE.LinearSRGBColorSpace;
  linear.flipY = cube.flipY;
  linear.magFilter = THREE.LinearFilter;
  linear.minFilter = THREE.LinearFilter;
  linear.generateMipmaps = false;
  linear.needsUpdate = true;
  return linear;
}
