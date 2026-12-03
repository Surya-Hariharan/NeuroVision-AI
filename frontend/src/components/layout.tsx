import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";
import { Link, useLocation } from "wouter";
import type { ModelStatus } from "@/features/lesion";

const STATUS: Record<ModelStatus, string> = {
  checking: "Checking server",
  ready: "Model ready",
  "no-model": "No trained model",
  offline: "Server offline",
};

const PAGES = [{ href: "/review", label: "Review" }, { href: "/history", label: "History" }, { href: "/model", label: "Model" }];

/** index.html sets the starting theme before the first paint. */
function ThemeToggle() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  useEffect(() => { document.documentElement.classList.toggle("dark", dark); }, [dark]);
  const label = dark ? "Use light theme" : "Use dark theme";
  return (
    <button type="button" aria-label={label} title={label} className="grid size-11 place-items-center rounded-lg text-muted-foreground hover:bg-muted hover:text-foreground"
      onClick={() => { setDark(!dark); localStorage.setItem("theme", dark ? "light" : "dark"); }}>
      {dark ? <Sun aria-hidden className="size-4" /> : <Moon aria-hidden className="size-4" />}
    </button>
  );
}

type Props = { children: React.ReactNode; status?: ModelStatus; onRefresh?: () => void; fill?: boolean };

/** `fill` keeps the page to the window height on wide screens, for the scan viewer. */
export function Layout({ children, status, onRefresh, fill = false }: Props) {
  const [location] = useLocation();
  const current = location === "/lesion-review" ? "/review" : location === "/about" ? "/model" : location;
  return (
    <div className={`flex min-h-screen flex-col ${fill ? "xl:h-screen" : ""}`}>
      <header className="flex h-14 shrink-0 items-center gap-3 border-b bg-card px-4 sm:gap-8 sm:px-6">
        <Link href="/" className="font-bold tracking-tight max-[420px]:sr-only">NeuroVision</Link>
        <nav aria-label="Pages" className="flex h-full gap-1 sm:gap-2">
          {PAGES.map(({ href, label }) => (
            <Link key={href} href={href} aria-current={current === href ? "page" : undefined}
              className="flex items-center border-b-2 border-transparent px-2 text-sm text-muted-foreground hover:text-foreground aria-[current=page]:border-primary aria-[current=page]:text-foreground">
              {label}
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-1 text-[13px] sm:gap-3">
          <span className="text-muted-foreground max-md:hidden">Research use only</span>
          {status && (
            <button type="button" onClick={onRefresh} title="Check the analysis server again" className="flex min-h-11 items-center gap-2 rounded-lg px-2 hover:bg-muted">
              <span aria-hidden className={`size-2 rounded-full ${status === "ready" ? "bg-ready" : status === "checking" ? "bg-muted-foreground" : "bg-warning"}`} />
              <span role="status" className="max-sm:sr-only">{STATUS[status]}</span>
            </button>
          )}
          <ThemeToggle />
        </div>
      </header>
      <main className="flex min-h-0 flex-1 flex-col">{children}</main>
    </div>
  );
}
