"use client";

import type { ParseMode } from "@/lib/types";

const PARSE_MODES: { mode: ParseMode; label: string; hint: string }[] = [
  { mode: "fast", label: "Fast", hint: "Fastest option. Best for simple, text-only documents." },
  { mode: "vision", label: "Vision", hint: "A vision model reads every page. Slower; best for scans and complex tables." },
];

/** The Fast / Vision choice. `unavailable`: modes that cannot be chosen, each with its reason. */
export function ParseModeField({ id, name, mode, onChange, unavailable = {} }: {
  id: string;
  name: string;
  mode: ParseMode;
  onChange: (mode: ParseMode) => void;
  unavailable?: Partial<Record<ParseMode, string>>;
}) {
  return (
    <div role="radiogroup" aria-labelledby={id} className="space-y-2">
      <p id={id} className="font-medium">Parsing</p>
      <div className="grid grid-cols-2 gap-2">
        {PARSE_MODES.map((option) => {
          const reason = unavailable[option.mode];
          return (
            <label key={option.mode} className={"rounded-xl p-3 transition has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent " +
              (reason ? "cursor-not-allowed opacity-70 neu-inset" : "cursor-pointer " + (mode === option.mode ? "text-accent neu-pressed" : "neu-raised-sm hover:text-ink"))}>
              <input type="radio" name={name} value={option.mode} checked={mode === option.mode} disabled={!!reason}
                onChange={() => onChange(option.mode)} className="sr-only" />
              <span className="block font-medium">{option.label}</span>
              <span className="block text-xs text-ink-muted">{reason ?? option.hint}</span>
            </label>
          );
        })}
      </div>
    </div>
  );
}
