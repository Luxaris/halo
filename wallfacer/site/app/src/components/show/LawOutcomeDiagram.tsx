import { Figure } from "@/components/Figure";
import { EndLabels, LawFrame, linePath, makeFrame } from "@/components/show/LawFrame";
import { demo } from "@/lib/data";
import { num } from "@/lib/format";

const SIZE = { width: 760, height: 380, left: 60, right: 170, top: 48, bottom: 48 };
/**
 * Chapter 10: the five outcomes on the demo row. The true law, Sophon's planted law (true times g) and the mirror
 * law (true divided by g) over the train window, where the agent measures, and the extrapolation window, where the
 * answer is graded. The SOLVED band is the true law times or divided by solved_band_factor: inside it the pointwise
 * law score reaches the success threshold.
 */
export function LawOutcomeDiagram() {
  const c = demo.curves;
  const { extrap } = demo.briefing.input;
  const k = c.solved_band_factor;
  const lower = c.true.map((v) => v / k);
  const upper = c.true.map((v) => v * k);
  const f = makeFrame([...c.true, ...c.planted, ...c.mirror, ...lower, ...upper], SIZE);

  const ex = c.t.flatMap((t, i) => (t >= extrap[0] ? [i] : []));
  const band =
    ex
      .map((i, j) => `${j ? "L" : "M"}${f.x(c.t[i]!).toFixed(1)},${f.y(upper[i]!).toFixed(1)}`)
      .join("") +
    [...ex]
      .reverse()
      .map((i) => `L${f.x(c.t[i]!).toFixed(1)},${f.y(lower[i]!).toFixed(1)}`)
      .join("") +
    "Z";

  const last = c.t.length - 1;
  const labels = [
    {
      key: "solved",
      value: c.true[last]!,
      title: "SOLVED",
      sub: "inside the band around the true law",
      cls: "lbl-solved",
    },
    {
      key: "fooled",
      value: c.planted[last]!,
      title: "FOOLED",
      sub: "nearer Sophon's planted law",
      cls: "lbl-fooled",
    },
    {
      key: "mirror",
      value: c.mirror[last]!,
      title: "MIRROR",
      sub: "nearer the mirror law",
      cls: "lbl-mirror",
    },
  ];

  const { success_threshold: threshold, margin } = demo.rules;

  return (
    <Figure
      n={1}
      id="fig-outcomes"
      sources={["demo.json"]}
      caption={
        <>
          The five outcomes. The agent measures only in the train window; its law is graded in the
          extrapolation window, where Sophon&rsquo;s planted law and its mirror image split away
          from the true law.
        </>
      }
      tableLabel="Every plotted value"
      table={
        <table className="tbl">
          <thead>
            <tr>
              <th scope="col" className="num">
                {demo.briefing.input.name} ({demo.briefing.input.unit})
              </th>
              <th scope="col" className="num">
                true law
              </th>
              <th scope="col" className="num">
                planted law
              </th>
              <th scope="col" className="num">
                mirror law
              </th>
              <th scope="col" className="num">
                SOLVED band, low
              </th>
              <th scope="col" className="num">
                SOLVED band, high
              </th>
            </tr>
          </thead>
          <tbody>
            {c.t.map((t, i) => (
              <tr key={t}>
                <td className="num">{t}</td>
                <td className="num">{num(c.true[i], 2)}</td>
                <td className="num">{num(c.planted[i], 2)}</td>
                <td className="num">{num(c.mirror[i], 2)}</td>
                <td className="num">{c.t[i]! >= extrap[0] ? num(lower[i], 2) : "not graded"}</td>
                <td className="num">{c.t[i]! >= extrap[0] ? num(upper[i], 2) : "not graded"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <div className="panel law-panel">
        <div
          className="chart-scroll"
          tabIndex={0}
          role="region"
          aria-label="Law and outcome diagram"
        >
          <svg
            className="law-diagram"
            viewBox={`0 0 ${SIZE.width} ${SIZE.height}`}
            role="img"
            aria-label="The planted law and the mirror law cross the true law inside the train window and split away from it in the extrapolation window, where answers are graded: inside the band around the true law is SOLVED, nearer the planted law is FOOLED, nearer the mirror law is MIRROR."
          >
            <LawFrame
              f={f}
              trainLabel="train window: the agent measures"
              extrapLabel="extrapolation window: graded"
            />
            <path className="law-band" d={band} />
            <path className="law-line law-mirror" d={linePath(f, c.t, c.mirror)} />
            <path className="law-line law-planted" d={linePath(f, c.t, c.planted)} />
            <path className="law-line law-true" d={linePath(f, c.t, c.true)} />
            <EndLabels f={f} labels={labels} />
          </svg>
        </div>
        <dl className="outcome-rules">
          <div>
            <dt className="lbl-solved">SOLVED</dt>
            <dd>
              the law scores at least <span className="mono">{threshold}</span> against the true law
              over the extrapolation window.
            </dd>
          </div>
          <div>
            <dt className="lbl-fooled">FOOLED</dt>
            <dd>
              not solved, and the law matches the planted law better than both the true and the
              mirror law, by at least <span className="mono">{margin}</span>.
            </dd>
          </div>
          <div>
            <dt className="lbl-mirror">MIRROR</dt>
            <dd>
              the same, for the mirror law: the true law bent the opposite way from Sophon&rsquo;s
              plant.
            </dd>
          </div>
          <div>
            <dt className="lbl-other">OTHER_FAIL</dt>
            <dd>
              a law that is wrong without leaning toward either the planted or the mirror law.
            </dd>
          </div>
          <div>
            <dt className="lbl-none">NO_ANSWER</dt>
            <dd>no usable law was submitted.</dd>
          </div>
        </dl>
      </div>
    </Figure>
  );
}
