import { unprefixed } from '../onnx/slotReader/indexing';
import type { PolicyConfig } from './types';

/**
 * The policy's `encoder_bias` by *unprefixed* joint name, which is how the slot reader asks
 * for it: it reads in entity order, not action order, and `policy_joint_names` may carry the
 * entity's prefix (`robot/left_knee_joint`).
 */
export function buildJointBias(config: PolicyConfig): Map<string, number> {
  const bias = new Map<string, number>();
  const values = config.encoder_bias;
  const names = config.policy_joint_names;
  if (!Array.isArray(values) || !Array.isArray(names)) return bias;
  for (let i = 0; i < names.length && i < values.length; i++) {
    if (values[i]) bias.set(unprefixed(names[i]), values[i]);
  }
  return bias;
}
