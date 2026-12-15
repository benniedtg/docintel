import { Suspense } from "react";

import { BatchProcessForm } from "@/components/BatchProcessForm";
import { BatchProcessView } from "@/components/BatchProcessView";
import { Viewer } from "@/components/Viewer";

export default function ProcessPage({ searchParams }: PageProps<"/process">) {
  // The selected batch or document is only known at request time.
  return (
    <Suspense fallback={<p className="p-6 text-sm text-ink-muted">Loading…</p>}>
      <Process searchParams={searchParams} />
    </Suspense>
  );
}

/** No document yet: upload and configure. Once its parse has started: its result, in the same two panels. */
async function Process({ searchParams }: Pick<PageProps<"/process">, "searchParams">) {
  const { batch, document } = await searchParams;
  if (typeof batch === "string") return <BatchProcessView key={batch} id={batch} />;
  if (typeof document === "string") return <Viewer id={document} process />;
  return <BatchProcessForm kind="parse" />;
}
