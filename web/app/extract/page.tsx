import { Suspense } from "react";

import { BatchProcessForm } from "@/components/BatchProcessForm";
import { BatchProcessView } from "@/components/BatchProcessView";
import { Viewer } from "@/components/Viewer";

export default function ExtractPage({ searchParams }: PageProps<"/extract">) {
  // The selected batch or document is only known at request time.
  return (
    <Suspense fallback={<p className="p-6 text-sm text-ink-muted">Loading…</p>}>
      <Extract searchParams={searchParams} />
    </Suspense>
  );
}

/** No document yet: upload it. Otherwise the document's pages beside the Extract panel. */
async function Extract({ searchParams }: Pick<PageProps<"/extract">, "searchParams">) {
  const { batch, document } = await searchParams;
  if (typeof batch === "string") return <BatchProcessView key={batch} id={batch} />;
  if (typeof document === "string") return <Viewer key={document} id={document} extract />;
  return <BatchProcessForm kind="extract" />;
}
