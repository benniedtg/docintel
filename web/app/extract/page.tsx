import { Suspense } from "react";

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
  const { document } = await searchParams;
  return typeof document === "string" ? <Viewer id={document} extract /> : <ProcessView kind="extract" />;
}
