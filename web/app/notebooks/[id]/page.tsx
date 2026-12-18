import { Suspense } from "react";

import { NotebookView } from "@/components/NotebookView";

export default function NotebookPage({ params }: PageProps<"/notebooks/[id]">) {
  // The notebook id is only known at request time, so the view waits for it inside Suspense.
  return (
    <Suspense fallback={<p className="p-6 text-sm text-ink-muted">Loading…</p>}>
      <Notebook params={params} />
    </Suspense>
  );
}

async function Notebook({ params }: Pick<PageProps<"/notebooks/[id]">, "params">) {
  const { id } = await params;
  return <NotebookView id={id} />;
}
