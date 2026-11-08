import type { JobStatus } from "@/lib/types";

export type DocStatus = JobStatus | "uploaded";

const STYLES: Record<DocStatus, string> = {
  uploaded: "bg-zinc-100 text-zinc-600 ring-1 ring-inset ring-zinc-200",
  queued: "bg-zinc-100 text-zinc-600",
  running: "bg-sky-100 text-sky-700",
  succeeded: "bg-emerald-100 text-emerald-700",
  partial: "bg-amber-100 text-amber-800",
  failed: "bg-red-100 text-red-700",
  canceled: "bg-zinc-100 text-zinc-500",
};

export function StatusBadge({ status }: { status: DocStatus }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium ${STYLES[status]}`}>
      {status === "running" && <span className="size-1.5 animate-pulse rounded-full bg-sky-500" />}
      {status}
    </span>
  );
}
