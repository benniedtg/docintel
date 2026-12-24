import type { JobStatus } from "@/lib/types";

export type DocStatus = JobStatus | "uploaded";

const STYLES: Record<DocStatus, string> = {
  uploaded: "bg-shade text-ink-muted ring-1 ring-inset ring-edge",
  queued: "bg-shade text-ink-muted",
  running: "bg-shade text-ink",
  succeeded: "bg-shade text-ink",
  partial: "bg-warn/15 text-warn",
  failed: "bg-red-400/15 text-red-300",
  canceled: "bg-shade text-ink-muted",
};

export function StatusBadge({ status }: { status: DocStatus }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium ${STYLES[status]}`}>
      {status === "running" && <span className="size-1.5 animate-pulse rounded-full bg-ink" />}
      {status === "succeeded" && <span aria-hidden="true">✓</span>}
      {status}
    </span>
  );
}
