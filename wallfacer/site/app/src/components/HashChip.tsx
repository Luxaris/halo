import { useState } from "react";

/** A sha256 shown as its first 16 hex; click (or Enter) copies the full hash. */
export function HashChip({ hash, label }: { hash: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    void navigator.clipboard?.writeText(hash).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1200);
    });
  };
  return (
    <button
      type="button"
      className="hash-chip"
      data-json="hash"
      onClick={copy}
      aria-label={`${hash.slice(0, 16)}: copy the full sha256${label ? ` of ${label}` : ""}`}
      title={hash}
    >
      {hash.slice(0, 16)}
      <span className="hash-chip-state" aria-live="polite">
        {copied ? " copied" : ""}
      </span>
    </button>
  );
}
