/** Shared motion: a layered parallax background, scroll reveals and pointer-following controls. */
import { ReactNode, useEffect } from "react";
import { motion, MotionValue, useMotionValue, useReducedMotion, useScroll, useSpring, useTransform } from "framer-motion";

const GLIDE = { stiffness: 70, damping: 20, mass: 0.7 };
export const EASE = [0.22, 1, 0.36, 1] as const;

/** Pointer position from -0.5 to 0.5 across the window, smoothed. Still when reduced motion is asked for. */
function usePointer() {
  const x = useMotionValue(0);
  const y = useMotionValue(0);
  const still = useReducedMotion();
  useEffect(() => {
    if (still) return;
    const move = (event: PointerEvent) => {
      x.set(event.clientX / window.innerWidth - 0.5);
      y.set(event.clientY / window.innerHeight - 0.5);
    };
    window.addEventListener("pointermove", move, { passive: true });
    return () => window.removeEventListener("pointermove", move);
  }, [still, x, y]);
  return { x: useSpring(x, GLIDE), y: useSpring(y, GLIDE) };
}

type LayerProps = {
  pointer: { x: MotionValue<number>; y: MotionValue<number> };
  scroll: MotionValue<number>;
  /** Pixels moved by the pointer across the window. Larger looks nearer. */
  depth: number;
  /** Share of the scroll distance the layer travels upward. */
  drift: number;
  className: string;
};

function Layer({ pointer, scroll, depth, drift, className }: LayerProps) {
  const still = useReducedMotion();
  const x = useTransform(pointer.x, (value) => value * depth);
  const y = useTransform([pointer.y, scroll], ([offset, scrolled]: number[]) => (still ? 0 : offset * depth - scrolled * drift));
  return <motion.div style={{ x, y }} className={`absolute will-change-transform ${className}`} />;
}

/** Soft light in the three tissue colours over a fine grid, each at its own depth. */
export function Backdrop() {
  const pointer = usePointer();
  const { scrollY } = useScroll();
  const scroll = useSpring(scrollY, GLIDE);
  const shared = { pointer, scroll };
  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
      <Layer {...shared} depth={-14} drift={0.05} className="backdrop-grid -inset-x-10 -top-10 h-[200vh]" />
      <Layer {...shared} depth={46} drift={0.18} className="orb orb-blue -right-[15vw] -top-[20vh] size-[70vw]" />
      <Layer {...shared} depth={-70} drift={0.32} className="orb orb-teal -left-[20vw] top-[35vh] size-[55vw]" />
      <Layer {...shared} depth={100} drift={0.5} className="orb orb-gold left-[55vw] top-[85vh] size-[34vw]" />
    </div>
  );
}

/** Content rises into place the first time it scrolls into view. */
export function Reveal({ children, delay = 0, className }: { children: ReactNode; delay?: number; className?: string }) {
  return (
    <motion.div className={className} initial={{ opacity: 0, y: 32 }} whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "0px 0px -60px 0px" }} transition={{ duration: 0.8, delay, ease: EASE }}>
      {children}
    </motion.div>
  );
}

/** Leans its content toward the mouse and lets it glide back. */
export function Magnetic({ children }: { children: ReactNode }) {
  const x = useMotionValue(0);
  const y = useMotionValue(0);
  const still = useReducedMotion();
  const style = { x: useSpring(x, { stiffness: 180, damping: 14 }), y: useSpring(y, { stiffness: 180, damping: 14 }) };
  return (
    <motion.div style={style} className="inline-flex max-sm:w-full [&>*]:max-sm:w-full"
      onPointerMove={(event) => {
        if (still || event.pointerType !== "mouse") return;
        const box = event.currentTarget.getBoundingClientRect();
        x.set((event.clientX - box.left - box.width / 2) * 0.22);
        y.set((event.clientY - box.top - box.height / 2) * 0.35);
      }}
      onPointerLeave={() => { x.set(0); y.set(0); }}>
      {children}
    </motion.div>
  );
}
