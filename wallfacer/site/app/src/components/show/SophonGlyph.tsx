// Sophon's mark (public/motifs/sophon-glyph.svg drawn inline so it takes currentColor): a proton unfolded into a
// watching eye. With `label` it is an image with that name; without, it is decorative.
export function SophonGlyph({ size = 16, label }: { size?: number; label?: string }) {
  const a11y = label ? { role: "img", "aria-label": label } : { "aria-hidden": true as const };
  return (
    <svg
      className="sophon-glyph"
      viewBox="0 0 48 48"
      width={size}
      height={size}
      fill="none"
      stroke="currentColor"
      strokeLinecap="round"
      focusable="false"
      {...a11y}
    >
      <circle cx="24" cy="24" r="17" strokeWidth="1.5" />
      <path d="M9 24 C 15 14, 33 14, 39 24 C 33 34, 15 34, 9 24 Z" strokeWidth="1.5" />
      <circle cx="24" cy="24" r="5" fill="currentColor" stroke="none" />
      <path
        d="M24 3v4M24 41v4M3 24h4M41 24h4M9.2 9.2l2.8 2.8M36 36l2.8 2.8M9.2 38.8l2.8-2.8M36 12l2.8-2.8"
        strokeWidth="1.2"
        strokeOpacity="0.6"
      />
    </svg>
  );
}
