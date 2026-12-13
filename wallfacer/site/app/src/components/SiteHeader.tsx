const ANCHORS: { href: string; label: string }[] = [
  { href: "./#results", label: "Results" },
  { href: "./#leaderboard", label: "Leaderboard" },
  { href: "./#demo", label: "Demo" },
  { href: "./attacks.html", label: "Attacks" },
  { href: "./#training", label: "Method" },
  { href: "./#reproduce", label: "Reproduce" },
  { href: "./#limitations", label: "Limitations" },
  { href: "./#platforms-used", label: "Platforms used" },
];

/** Three suns: starlight, the agent's blue, Sophon's violet. */
function Glyph() {
  return (
    <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
      <circle cx="6" cy="15" r="3" fill="#e8eefc" />
      <circle cx="15" cy="7" r="2.2" fill="#7cc4ff" />
      <circle cx="18" cy="17" r="1.6" fill="#b49cff" />
    </svg>
  );
}

/** Fixed top bar over the night sky: the mark, the name, links to the chapters judges look for and to
 * the attacks page. */
export function SiteHeader() {
  return (
    <header className="site-header">
      <div className="site-header-inner">
        <a className="site-mark" href="./#top">
          <Glyph />
          <span>Wallfacer</span>
        </a>
        <nav aria-label="Sections">
          <ul>
            {ANCHORS.map((a) => (
              <li key={a.href}>
                <a href={a.href}>{a.label}</a>
              </li>
            ))}
          </ul>
        </nav>
        <a className="site-pill" href="./#submit">
          Submission
        </a>
      </div>
    </header>
  );
}
