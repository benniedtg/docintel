"use client";

import { ChunkSizeField, SwitchRow, TableSummariesRow } from "@/components/ConfigPanel";
import { ParseModeField } from "@/components/ParseModeField";
import { CHUNK_SIZE } from "@/lib/api";
import type { NotebookConfig } from "@/lib/types";

export const DEFAULT_NOTEBOOK_CONFIG: NotebookConfig = {
  parsing: { mode: "fast" },
  enhance: { summarize_figures: true, correct: [] },
  retrieval: { chunking: { mode: "variable", size: 1000 }, table_summaries: false },
};

export const sizeValid = (size: number) => Number.isInteger(size) && size >= CHUNK_SIZE.min && size <= CHUNK_SIZE.max;

/** A notebook's configuration, chosen before any file: the parse mode, figure summaries, chunk size and table
 *  summaries. `visionUnavailable`: why Vision cannot be chosen, when the server said so. */
export function NotebookConfigFields({ config, onChange, visionUnavailable = null, idPrefix }: {
  config: NotebookConfig;
  onChange: (config: NotebookConfig) => void;
  visionUnavailable?: string | null;
  idPrefix: string;
}) {
  const size = config.retrieval.chunking.size;
  return (
    <div className="space-y-4 text-sm">
      <ParseModeField
        id={`${idPrefix}-mode`}
        name={`${idPrefix}-parse-mode`}
        mode={config.parsing.mode}
        onChange={(mode) => onChange({ ...config, parsing: { ...config.parsing, mode } })}
        unavailable={visionUnavailable ? { vision: visionUnavailable } : undefined}
      />
      <SwitchRow
        id={`${idPrefix}-figures`}
        title="Figure summaries"
        description="Describe figures when a vision model is available."
        on={config.enhance.summarize_figures}
        onToggle={() => onChange({ ...config, enhance: { ...config.enhance, summarize_figures: !config.enhance.summarize_figures } })}
      />
      <TableSummariesRow
        id={`${idPrefix}-summaries`}
        on={config.retrieval.table_summaries}
        onToggle={() => onChange({ ...config, retrieval: { ...config.retrieval, table_summaries: !config.retrieval.table_summaries } })}
      />
      <ChunkSizeField
        size={size}
        error={!sizeValid(size)}
        onChange={(n) => onChange({ ...config, retrieval: { ...config.retrieval, chunking: { ...config.retrieval.chunking, size: n } } })}
      />
    </div>
  );
}
