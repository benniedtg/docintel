import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Link from "next/link";
import { Suspense } from "react";

import { HeaderLinks, HeaderNav } from "@/components/HeaderNav";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Lexer Studio",
  description: "Upload documents and inspect parsed blocks against the source page.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="flex h-full flex-col bg-surface text-ink">
        <header className="relative z-10 flex h-12 shrink-0 items-center gap-3 border-b border-edge bg-panel px-4">
          <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
            <span aria-hidden="true" className="rounded-md bg-accent px-1.5 py-0.5 font-mono text-xs text-on-accent">[L]</span>
            Lexer <span className="font-normal text-ink-muted">Studio</span>
          </Link>
          <Suspense fallback={<HeaderLinks />}>
            <HeaderNav />
          </Suspense>
        </header>
        <div className="min-h-0 flex-1">{children}</div>
      </body>
    </html>
  );
}
