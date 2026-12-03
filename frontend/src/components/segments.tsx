import { useId } from "react";
import { motion } from "framer-motion";

type Props<T extends string> = {
  label: string;
  value: T;
  onChange: (value: T) => void;
  options: readonly { key: T; label: string; disabled?: boolean }[];
};

/** A segmented control whose highlight glides to the chosen option. */
export function Segments<T extends string>({ label, value, options, onChange }: Props<T>) {
  const id = useId();
  return (
    <div role="group" aria-label={label} className="segments">
      {options.map((option) => (
        <button key={option.key} type="button" aria-pressed={value === option.key} disabled={option.disabled}
          onClick={() => onChange(option.key)} className="segment">
          {value === option.key && <motion.span layoutId={id} aria-hidden className="absolute inset-0 rounded-md bg-card shadow-sm" transition={{ type: "spring", stiffness: 420, damping: 34 }} />}
          <span className="relative">{option.label}</span>
        </button>
      ))}
    </div>
  );
}
