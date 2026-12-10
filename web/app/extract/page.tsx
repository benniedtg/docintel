import { Suspense } from "react";

import { BatchProcessForm } from "@/components/BatchProcessForm";
import { BatchProcessView } from "@/components/BatchProcessView";
import { ProcessView } from "@/components/ProcessView";
import { Viewer } from "@/components/Viewer";

export default function ExtractPage({ searchParams }: PageProps<"/extract">) {
  // ?document= is only known at request time, so it is read inside Suspense.
  return (
    <Suspense fallback={<p className="p-6 text-sm text-zinc-500">Loading…</p>}>
      <Extract searchParams={searchParams} />
    </Suspense>
  );
}

/** No document yet: upload it. Otherwise the document's pages beside the Extract panel. */
async function Extract({ searchParams }: Pick<PageProps<"/extract">, "searchParams">) {
  const { batch, document, single } = await searchParams;
  if (typeof batch === "string") return <BatchProcessView key={batch} id={batch} />;
  if (typeof document === "string") return <Viewer id={document} extract />;
  return single === "1" ? <ProcessView kind="extract" /> : <BatchProcessForm kind="extract" />;
}
