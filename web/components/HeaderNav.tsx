"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Documents" },
  { href: "/notebooks", label: "Notebooks" },
];

const linkClass = (current: boolean) =>
  `border-b-2 px-3 py-1 text-sm font-medium ${current ? "border-accent text-accent" : "border-transparent text-ink-muted hover:text-ink"}`;

/** The header's page links with nothing marked: shown while a page with an unknown id is prerendered. */
export function HeaderLinks() {
  return (
    <nav aria-label="Main" className="flex items-center gap-1">
      {LINKS.map((l) => (
        <Link key={l.href} href={l.href} className={linkClass(false)}>
          {l.label}
        </Link>
      ))}
    </nav>
  );
}

/** The header's page links, the current section marked: Documents on `/` and `/documents/*`, Notebooks under `/notebooks`. */
export function HeaderNav() {
  const pathname = usePathname();
  const section = pathname === "/" || pathname.startsWith("/documents/") ? "/" : pathname.startsWith("/notebooks") ? "/notebooks" : null;
  return (
    <nav aria-label="Main" className="flex items-center gap-1">
      {LINKS.map((l) => {
        const current = l.href === section;
        return (
          <Link key={l.href} href={l.href} aria-current={current ? "page" : undefined} className={linkClass(current)}>
            {l.label}
          </Link>
        );
      })}
    </nav>
  );
}
