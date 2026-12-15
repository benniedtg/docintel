import type { JobStatus } from "@/lib/types";

export type DocStatus = JobStatus | "uploaded";

const STYLES: Record<DocStatus, string> = {
  uploaded: "bg-shade text-ink-muted ring-1 ring-inset ring-edge",
  queued: "bg-shade text-ink-muted",
  running: "bg-sky-400/15 text-sky-300",
  succeeded: "bg-emerald-400/15 text-emerald-300",
  partial: "bg-amber-400/15 text-amber-300",
  failed: "bg-red-400/15 text-red-300",
  canceled: "bg-shade text-ink-muted",
};

export function StatusBadge({ status }: { status: DocStatus }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium ${STYLES[status]}`}>
      {status === "running" && <span className="size-1.5 animate-pulse rounded-full bg-sky-500" />}
      {status}
    </span>
  );
}
