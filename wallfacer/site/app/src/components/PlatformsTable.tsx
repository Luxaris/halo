import { platforms } from "@/lib/data";

/**
 * The required Platforms used table: one row per entry of `partner_tracks` in competition/submission.yaml, with
 * that platform's text from the manifest's `partner.used` (platforms.json, written by sync_data.py).
 */
export function PlatformsTable() {
  return (
    <div className="table-scroll wide platforms-table" tabIndex={0} role="region" aria-label="Platforms used">
      <table className="tbl">
        <thead>
          <tr>
            <th scope="col">Platform</th>
            <th scope="col">Partner track</th>
            <th scope="col">What we used it for</th>
          </tr>
        </thead>
        <tbody>
          {platforms.map((p) => (
            <tr key={p.track}>
              <th scope="row">{p.platform}</th>
              <td data-label="Partner track">
                <code data-json="manifest">{p.track}</code>
              </td>
              <td data-label="What we used it for" data-json="manifest">
                {p.text}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
