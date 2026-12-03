/** Small SVG line chart. It draws at the measured width, so labels keep their size on every screen. */
import { useEffect, useRef, useState } from "react";

export type Series = { name: string; color: string; values: number[] };

const AXIS = "fill-muted-foreground text-[11px]";

export function LineChart({ series, labels, caption }: { series: Series[]; labels: number[]; caption: string }) {
  const host = useRef<HTMLElement>(null);
  const [width, setWidth] = useState(600);
  const [active, setActive] = useState<number | null>(null);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(240, Math.round(entry.contentRect.width))));
    observer.observe(host.current!);
    return () => observer.disconnect();
  }, []);

  const all = series.flatMap((item) => item.values);
  const low = Math.min(...all);
  const high = Math.max(...all);
  const pad = (high - low) * 0.12 || 0.05;
  const bottom = Math.max(0, low - pad);
  const top = high + pad;
  const right = width - 12;
  const x = (i: number) => (labels.length > 1 ? 44 + (i * (right - 44)) / (labels.length - 1) : (44 + right) / 2);
  const y = (v: number) => 10 + (1 - (v - bottom) / (top - bottom)) * 180;
  const ticks = [0, 0.5, 1].map((t) => bottom + t * (top - bottom));
  const shown = labels.length > 8 ? [0, Math.floor((labels.length - 1) / 2), labels.length - 1] : labels.map((_, i) => i);
  const at = active ?? labels.length - 1;

  return (
    <figure ref={host} className="min-w-0">
      <svg width={width} height="236" className="block max-w-full" role="img" aria-label={`${caption}. Use the left and right arrow keys to read each epoch.`} tabIndex={0}
        onPointerLeave={() => setActive(null)} onBlur={() => setActive(null)}
        onKeyDown={(event) => {
          const move = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
          if (move) { event.preventDefault(); setActive(Math.min(labels.length - 1, Math.max(0, at + move))); }
        }}
        onPointerMove={(event) => {
          const offset = event.clientX - event.currentTarget.getBoundingClientRect().left;
          setActive(labels.reduce((best, _, i) => (Math.abs(x(i) - offset) < Math.abs(x(best) - offset) ? i : best), 0));
        }}>
        {ticks.map((tick) => (
          <g key={tick}>
            <line x1="44" x2={right} y1={y(tick)} y2={y(tick)} className="stroke-border" />
            <text x="36" y={y(tick) + 4} textAnchor="end" className={AXIS}>{tick.toFixed(2)}</text>
          </g>
        ))}
        {shown.map((i) => <text key={i} x={x(i)} y="210" textAnchor="middle" className={AXIS}>{labels[i]}</text>)}
        <text x={(44 + right) / 2} y="230" textAnchor="middle" className={AXIS}>Epoch</text>
        {active !== null && <line x1={x(active)} x2={x(active)} y1="10" y2="190" className="stroke-muted-foreground" strokeDasharray="3 3" />}
        {series.map((item) => (
          <g key={item.name}>
            <polyline fill="none" stroke={item.color} strokeWidth="2" strokeLinejoin="round" points={item.values.map((v, i) => `${x(i)},${y(v)}`).join(" ")} />
            {item.values.map((v, i) => <circle key={i} cx={x(i)} cy={y(v)} r={i === active ? 4.5 : labels.length > 15 ? 0 : 3} fill={item.color} />)}
          </g>
        ))}
      </svg>
      <figcaption aria-live="polite" className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-[13px] text-muted-foreground">
        <span>Epoch {labels[at]}</span>
        {series.map((item) => <span key={item.name} className="flex items-center gap-2"><span aria-hidden className="size-2.5 rounded-sm" style={{ background: item.color }} />{item.name} <span className="tabular-nums text-foreground">{item.values[at]?.toFixed(3)}</span></span>)}
      </figcaption>
    </figure>
  );
}
