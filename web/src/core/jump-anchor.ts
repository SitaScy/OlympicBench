import type { OlyrHeader } from './types';

// 1000-point simulation targets in metres. The .olyr container version does
// not identify the rules used to judge an attempt.
export const JUMP_ANCHORS: Record<string, number> = { long_jump: 8.95, high_jump: 2.45, pole_vault: 6.31 };
const LEGACY: Record<string, number> = { long_jump: 2.4, high_jump: 1.72, pole_vault: 1.2 };

type Entrant = { replay: { header: Pick<OlyrHeader, 'event' | 'scoring_revision' | 'benchmark_version'> } };

/** Only display a shared target when all recordings have identifiable, matching rules. */
export function jumpAnchor(entrants: readonly Entrant[]): { metres: number; label: string } | null {
  const first = entrants[0]?.replay.header;
  if (!first) return null;
  const id = first.event.id;
  const legacy = !first.scoring_revision && first.benchmark_version === '1.3.0';
  if (!legacy && first.scoring_revision !== 'course-anchors-v2') return null;
  if (!entrants.every(({ replay: { header } }) =>
    header.event.id === id && header.scoring_revision === first.scoring_revision &&
    (!legacy || header.benchmark_version === first.benchmark_version))) return null;
  const metres = (legacy ? LEGACY : JUMP_ANCHORS)[id];
  if (!Number.isFinite(metres)) return null;
  const label = legacy ? 'Legacy sim target' : '1000 pts';
  return { metres, label: `${label} · ${metres.toFixed(2)} m` };
}
