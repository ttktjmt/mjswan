import { Fragment, type ReactNode } from 'react';
import { Checkbox } from '@mantine/core';

import type { DebugVisDescriptor } from '../engine';
import type { ViewerGuiNode } from '../manifest';
import { CommandSection } from './CommandSection';
import { LabeledInput } from './LabeledInput';
import { SliderRow } from './SliderRow';

/** The slot mjlab's Debug Viz folder lists its drawings in (`mjlab/gui.py`). */
export const DEBUG_VIS_SLOT = 'debug_vis';

/** Wires a recorded control to the engine. */
export interface ViewerGuiBinding {
  value: number | boolean;
  onChange: (value: number | boolean) => void;
}

/** A recorded control's key: its folders, then its label (`Scene/Camera/FOV (°)`). */
export function viewerGuiPath(folders: string[], label: string): string {
  return [...folders, label].join('/');
}

/** Controls of mjswan's own in a recorded folder: before its child `before`, or last without one. */
export interface ViewerGuiInsert {
  /** The folder's path (`Scene`). */
  folder: string;
  before: string;
  content: ReactNode;
}

/** Whether the recorded tree has a folder at `path` (`Scene`). */
export function hasViewerGuiFolder(nodes: ViewerGuiNode[], path: string): boolean {
  const [label, ...rest] = path.split('/');
  const folder = nodes.find((node) => node.type === 'folder' && node.label === label);
  return folder?.type === 'folder' && (rest.length === 0 || hasViewerGuiFolder(folder.children, rest.join('/')));
}

/**
 * mjlab's viewer GUI as recorded. A control without a binding (mjlab's "All envs": the
 * browser runs one env) shows its default, disabled, so the section still reads as mjlab's.
 */
export function ViewerGuiSection({
  nodes,
  bindings,
  debugVis,
  onDebugVisChange,
  insert,
  folders = [],
}: {
  nodes: ViewerGuiNode[];
  bindings: Record<string, ViewerGuiBinding>;
  debugVis: DebugVisDescriptor[];
  onDebugVisChange: (id: string, enabled: boolean) => void;
  insert?: ViewerGuiInsert | null;
  folders?: string[];
}) {
  const here = insert && insert.folder === folders.join('/') ? insert : null;
  const at = here ? nodes.findIndex((node) => node.type === 'folder' && node.label === here.before) : -1;
  return (
    <>
      {nodes.map((node, index) => {
        if (node.type === 'folder') {
          return (
            <Fragment key={`${node.label}-${index}`}>
              {index === at && here?.content}
              <CommandSection label={node.label} expandByDefault={true}>
                <ViewerGuiSection
                  nodes={node.children}
                  bindings={bindings}
                  debugVis={debugVis}
                  onDebugVisChange={onDebugVisChange}
                  insert={insert}
                  folders={[...folders, node.label]}
                />
              </CommandSection>
            </Fragment>
          );
        }
        if (node.type === 'slot') {
          if (node.name !== DEBUG_VIS_SLOT) return null;
          return debugVis.map((entry) => (
            <LabeledInput key={entry.id} id={`debugvis:${entry.id}`} label={entry.label}>
              <Checkbox
                id={`debugvis:${entry.id}`}
                checked={entry.enabled}
                onChange={(event) => onDebugVisChange(entry.id, event.currentTarget.checked)}
                size="xs"
              />
            </LabeledInput>
          ));
        }
        const path = viewerGuiPath(folders, node.label);
        const binding = bindings[path];
        const id = `viewer:${path}`;
        if (node.type === 'checkbox') {
          return (
            <LabeledInput key={id} id={id} label={node.label}>
              <Checkbox
                id={id}
                title={node.hint}
                checked={binding ? Boolean(binding.value) : Boolean(node.default)}
                onChange={(event) => binding?.onChange(event.currentTarget.checked)}
                disabled={!binding}
                size="xs"
              />
            </LabeledInput>
          );
        }
        return (
          <SliderRow
            key={id}
            id={id}
            label={node.label}
            value={binding ? Number(binding.value) : (node.default ?? 0)}
            min={node.min ?? 0}
            max={node.max ?? 1}
            step={node.step}
            onChange={(value) => binding?.onChange(value)}
            disabled={!binding}
          />
        );
      })}
      {here && at < 0 && here.content}
    </>
  );
}
