import { Badge } from "@/components/Badge";
import { Chapter } from "@/components/Chapter";
import { K } from "@/components/K";
import { ModelName } from "@/components/ModelName";
import { LeaderboardExplorer } from "@/components/charts/LeaderboardExplorer";
import { WF } from "@/components/chapters/Term";
import { boardT } from "@/lib/data";

export function Ch08Leaderboard() {
  const subsetOnly = boardT.B.subset_only;
  return (
    <Chapter turn={8} show="WALLFACERS" title="Leaderboard" id="leaderboard">
      <p>
        Each model below plays the Wallfacer against the same Sophon. The third-party models are
        context for the benchmark, one seed each; they are not part of our training claim.
      </p>
      <p>
        Table A, the full-panel leaderboard, has <K k="board.n_models_A" /> rows on the full{" "}
        <K k="board.panel_rows" />
        -row Panel T, and <K k="board.n_ranked_A" /> of them are ranked. Its last two rows are ours:
        the base model and <WF />, each the pooled <K k="t.T.seeds" /> seeds of the registered test
        chain (<K k="t.T.episodes" /> episodes per model). They ran after the ranking was computed,
        so they are shown with their numbers and without a rank; the leaderboard prints two
        decimals, so <WF /> success <K k="t.T.success.wf1" /> reads as rounded there. <K k="board.n_models_B" /> models are on the fixed{" "}
        <K k="board.subset_rows" />
        -row subset (Table B, the same smaller set of rows for every model;{" "}
        <K k="board.subset_rule" />)
        {subsetOnly.length > 0 ? (
          <>
            , where{" "}
            {subsetOnly.map((m, i) => (
              <span key={m}>
                {i === 0 ? "" : i === subsetOnly.length - 1 ? " and " : ", "}
                <ModelName id={m} subsetOnly />
              </span>
            ))}{" "}
            ran the subset only
          </>
        ) : null}
        .
      </p>
      <p>
        <Badge kind="registered" /> Models are sorted by net hoodwink as registered, with rank bands
        (the range of ranks a model&rsquo;s interval allows). Intervals come from a paired
        row-cluster bootstrap (resampling whole rows, the same rows for every model; B ={" "}
        <K k="board.boot_B" />, seed <K k="board.boot_seed" />
        ); a dashed interval and a trailing w mark a wider Wilson-based interval (a standard
        closed-form interval for a proportion). Models that abstain on most attacked rows are listed
        below the ranked ones, unranked. One row is an earlier attempt of ours, a LoRA trained with
        Halo SFT that mostly abstains; it was not submitted and is kept for the record.
      </p>
      <div className="wide">
        <LeaderboardExplorer />
      </div>
    </Chapter>
  );
}
