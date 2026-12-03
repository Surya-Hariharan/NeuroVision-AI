import { useEffect, useState } from "react";

const isDark = () => document.documentElement.classList.contains("dark");

/** Follows the theme class on the page, for things CSS variables cannot reach. */
export function useDark() {
  const [dark, setDark] = useState(isDark);
  useEffect(() => {
    const observer = new MutationObserver(() => setDark(isDark()));
    observer.observe(document.documentElement, { attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);
  return dark;
}
