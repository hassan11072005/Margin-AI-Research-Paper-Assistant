import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Margin — AI Research Paper Assistant",
  description:
    "A hand-annotated research desk for arXiv papers: browse the library, read structured summaries, ask grounded questions with citations, and discover related work.",
};

export const viewport: Viewport = {
  themeColor: "#F7F0E2",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
