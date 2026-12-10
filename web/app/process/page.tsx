import { Suspense } from "react";

import { BatchProcessForm } from "@/components/BatchProcessForm";
import { BatchProcessView } from "@/components/BatchProcessView";
import { ProcessView } from "@/components/ProcessView";
import { Viewer } from "@/components/Viewer";

export default function ProcessPage({ searchParams }: PageProps<"/process">) {
  // ?document= is only known at request time, so it is read inside Suspense.
  return (
    <Suspense fallback={<p className="p-6 text-sm text-zinc-500">Loading…</p>}>
      <Process searchParams={searchParams} />
    </Suspense>
  );
}

/** No document yet: upload and configure. Once its parse has started: its result, in the same two panels. */
async function Process({ searchParams }: Pick<PageProps<"/process">, "searchParams">) {
  const { batch, document, single } = await searchParams;
  if (typeof batch === "string") return <BatchProcessView key={batch} id={batch} />;
  if (typeof document === "string") return <Viewer id={document} process />;
  return single === "1" ? <ProcessView /> : <BatchProcessForm kind="parse" />;
}
