"use client";

import { useEffect, useState } from "react";

import { getMe, SCOPE_DELETE } from "@/lib/api";

/** Whether Studio's API key may delete documents (Delete is shown only then). */
export function useCanDelete(): boolean {
  const [canDelete, setCanDelete] = useState(false);
  useEffect(() => {
    let ignore = false;
    getMe()
      .then((me) => !ignore && setCanDelete(me.scopes.includes(SCOPE_DELETE)))
      .catch(() => !ignore && setCanDelete(false));
    return () => {
      ignore = true;
    };
  }, []);
  return canDelete;
}
