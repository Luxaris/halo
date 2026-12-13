import { useEffect, useState } from "react";

/** Shell commands in a <pre data-structural="code">, with a copy button. The clipboard is touched only on click. */
export function CodeBlock({ code, label }: { code: string; label: string }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");

  useEffect(() => {
    if (state === "idle") return;
    const t = window.setTimeout(() => setState("idle"), 1600);
    return () => window.clearTimeout(t);
  }, [state]);

  const copy = () => {
    const clip = navigator.clipboard;
    if (!clip) {
      setState("failed");
      return;
    }
    clip.writeText(code).then(
      () => setState("copied"),
      () => setState("failed"),
    );
  };

  return (
    <div className="codeblock">
      <div className="codeblock-bar">
        <span className="codeblock-label">{label}</span>
        <button
          type="button"
          className="codeblock-copy"
          onClick={copy}
          aria-label={`Copy ${label}`}
        >
          {state === "copied" ? "Copied" : state === "failed" ? "Copy failed" : "Copy"}
        </button>
      </div>
      <pre data-structural="code" tabIndex={0} aria-label={label}>
        <code>{code}</code>
      </pre>
    </div>
  );
}
