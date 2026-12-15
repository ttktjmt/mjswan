import { useEffect, useState } from 'react';
import { Checkbox, ColorInput, Select } from '@mantine/core';

import { activationColors, hexToMuscleRgb, muscleRgbToHex, type MuscleView } from '../engine';
import { CommandSection } from './CommandSection';
import { LabeledInput } from './LabeledInput';

type Rgb = [number, number, number];

const TYPES = [
  { value: 'normal', label: 'Normal' },
  { value: 'volumetric', label: 'Volumetric' },
];

/** Half-typed hex stays in the box until it parses. */
function MuscleColorInput({ id, rgb, onChange }: { id: string; rgb: readonly number[]; onChange: (rgb: Rgb) => void }) {
  const hex = muscleRgbToHex(rgb);
  const [text, setText] = useState(hex);
  useEffect(() => setText(hex), [hex]);
  return (
    <ColorInput
      id={id}
      value={text}
      onChange={(value) => {
        setText(value);
        const parsed = hexToMuscleRgb(value);
        if (parsed) onChange(parsed);
      }}
      size="xs"
      withEyeDropper={false}
      popoverProps={{ zIndex: 1000 }}
    />
  );
}

/** The Scene section's **Muscle** folder: how the muscles are drawn (`engine.muscles`). */
export function MuscleSection({ view, onChange }: { view: MuscleView; onChange: (view: Partial<MuscleView>) => void }) {
  const [relaxed, active] = activationColors(view);
  return (
    <CommandSection label="Muscle" expandByDefault={true}>
      <LabeledInput id="muscle-type" label="Type">
        <Select
          id="muscle-type"
          data={TYPES}
          value={view.type}
          onChange={(value) => {
            if (value === 'normal' || value === 'volumetric') onChange({ type: value });
          }}
          size="xs"
          radius="xs"
          allowDeselect={false}
          styles={{ input: { minHeight: '1.625rem', height: '1.625rem', padding: '0.5em' } }}
          comboboxProps={{ zIndex: 1000 }}
        />
      </LabeledInput>
      <LabeledInput id="muscle-activation" label="Activation Color">
        <Checkbox
          id="muscle-activation"
          checked={view.activationColor}
          onChange={(event) => onChange({ activationColor: event.currentTarget.checked })}
          size="xs"
        />
      </LabeledInput>
      {view.activationColor && (
        <>
          <LabeledInput id="muscle-relaxed" label="0%">
            <MuscleColorInput id="muscle-relaxed" rgb={relaxed} onChange={(rgb) => onChange({ relaxedRgb: rgb })} />
          </LabeledInput>
          <LabeledInput id="muscle-active" label="100%">
            <MuscleColorInput id="muscle-active" rgb={active} onChange={(rgb) => onChange({ activeRgb: rgb })} />
          </LabeledInput>
        </>
      )}
    </CommandSection>
  );
}
