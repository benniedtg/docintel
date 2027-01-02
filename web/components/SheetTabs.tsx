import { useEffect, useRef } from "react";

/** The sheets' names in a strip, the open one marked and kept in view. */
export function SheetTabs({ names, titles = names, open, onOpen }: {
  names: string[];
  titles?: string[];
  open: number;
  onOpen: (at: number) => void;
}) {
  const tab = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    tab.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [open]);
  return (
    <div role="tablist" aria-label="Sheets" className="flex shrink-0 gap-1 overflow-x-auto border-t border-edge px-2 py-1.5">
      {names.map((name, i) => (
        <button
          key={name}
          ref={i === open ? tab : undefined}
          type="button"
          role="tab"
          aria-selected={i === open}
          title={titles[i]}
          onClick={() => onOpen(i)}
          className={`shrink-0 whitespace-nowrap rounded-md px-2 py-1 text-xs ${
            i === open ? "bg-accent/15 font-medium text-accent" : "text-ink-muted hover:bg-shade hover:text-ink"
          }`}
        >
          {name}
        </button>
      ))}
    </div>
  );
}
