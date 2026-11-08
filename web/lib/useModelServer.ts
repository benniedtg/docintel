"use client";

import { useEffect, useState } from "react";

import { getModelServer } from "@/lib/api";
import type { ModelServer } from "@/lib/types";

const POLL_MS = 15_000;

/** The model server's state while `watch` holds, refreshed every 15 s. Null until known, or when not watched. */
export function useModelServer(watch: boolean): ModelServer | null {
  const [server, setServer] = useState<ModelServer | null>(null);
  useEffect(() => {
    if (!watch) return;
    let ignore = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = () =>
      getModelServer()
        .then((s) => {
          if (ignore) return;
          setServer(s);
          if (s.state !== "unmanaged") timer = setTimeout(poll, POLL_MS); // run by hand: nothing changes here
        })
        .catch(() => {
          if (!ignore) timer = setTimeout(poll, POLL_MS);
        });
    poll();
    return () => {
      ignore = true;
      clearTimeout(timer);
    };
  }, [watch]);
  return watch ? server : null;
}
