import type { ReactNode } from "react";

/**
 * A registered name or identifier that happens to contain a digit (H1, T2, Gate 0, a file path, a version): a
 * label, not a result, so the digit check treats it as structural.
 */
export function Term({ children, code = false }: { children: ReactNode; code?: boolean }) {
  return code ? (
    <code className="term" data-structural="name">
      {children}
    </code>
  ) : (
    <span className="term" data-structural="name">
      {children}
    </span>
  );
}

/** The name of the submitted adapter, WF-1. */
export function WF() {
  return <Term>WF-1</Term>;
}
