import { Chapter } from "@/components/Chapter";
import { FromReport, MdBlocks } from "@/components/Md";
import { PlatformsTable } from "@/components/PlatformsTable";
import { report } from "@/lib/data";

/** The required section, titled exactly "Platforms used" (competition rules). */
export function Ch01Platforms() {
  const other = report.writeup.sections["platforms-used"]!.blocks.filter(
    (b) => b.type === "p" && b.text.startsWith("Other platforms"),
  );
  return (
    <Chapter turn={null} title="Platforms used" id="platforms-used">
      <p>
        The submission enters these partner tracks. Each row is the platform&rsquo;s entry in the
        submission manifest, with what ran there and what it cost.
      </p>
      <PlatformsTable />
      <h3>Other platforms and tools</h3>
      <MdBlocks blocks={other} />
      <FromReport section="section Platforms used" />
    </Chapter>
  );
}
