import { LinkOrPending } from "@/components/SubmissionCard";
import { build, links } from "@/lib/data";

/** Footer: team lead, source links, asset credits (assets/LICENSES.md) and the fan-reference disclaimer. */
export function Footer() {
  return (
    <footer className="site-footer">
      <div className="site-footer-inner">
        <p className="footer-lead">Team lead: @Luxaris</p>
        <p>
          This page is the designed version of the writeup. The plain{" "}
          <LinkOrPending name="report" /> has the same content in one column.
        </p>
        {build.public_sha ? (
          <p>
            Text and numbers were read from commit{" "}
            <a href={`https://github.com/Luxaris/halo/commit/${build.public_sha}`}>
              <code data-json="build">{build.public_sha.slice(0, 12)}</code>
            </a>{" "}
            of the public repository.
          </p>
        ) : null}
        <nav aria-label="Sources">
          <ul className="footer-links">
            {Object.keys(links).map((name) => (
              <li key={name}>
                <LinkOrPending name={name} />
              </li>
            ))}
          </ul>
        </nav>
        <p>
          Type: Geist and Geist Mono, each under the SIL Open Font License, served from this site.
          Motifs (the three-suns mark, the figure-eight orbit, the Sophon glyph, the divider and the
          social card) are original work made for this project; the orbits are numerical
          integrations of real three-body solutions. Credit for reuse: Wallfacer project. Earth
          imagery: NASA Visible Earth (Blue Marble), by NASA Goddard Space Flight Center, Reto
          Stöckli and Robert Simmon; public domain.
        </p>
        <p className="footer-disclaimer">
          A fan reference. Not affiliated with or endorsed by Netflix, Liu Cixin, Tencent, or Tor
          Books.
        </p>
      </div>
    </footer>
  );
}
