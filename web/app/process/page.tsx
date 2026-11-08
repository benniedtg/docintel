import { Suspense } from "react";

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
  const { document } = await searchParams;
  return typeof document === "string" ? <Viewer id={document} process /> : <ProcessView />;
}
