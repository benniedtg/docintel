import { Suspense } from "react";

import { Viewer } from "@/components/Viewer";

export default function DocumentPage({ params }: PageProps<"/documents/[id]">) {
  // The document id is only known at request time, so the viewer waits for it inside Suspense.
  return (
    <Suspense fallback={<p className="p-6 text-sm text-ink-muted">Loading…</p>}>
      <DocumentViewer params={params} />
    </Suspense>
  );
}

async function DocumentViewer({ params }: Pick<PageProps<"/documents/[id]">, "params">) {
  const { id } = await params;
  return <Viewer id={id} />;
}
