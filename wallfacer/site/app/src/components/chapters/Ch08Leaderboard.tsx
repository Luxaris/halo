import { Chapter } from "@/components/Chapter";
import { K } from "@/components/K";
import { LeaderboardExplorer } from "@/components/charts/LeaderboardExplorer";
import { RegisteredRankingLink } from "@/components/SubmissionCard";

export function Ch08Leaderboard() {
  return (
    <Chapter turn={8} show="WALLFACERS" title="Leaderboard" id="leaderboard">
      <p>
        Every model below plays the same Wallfacer task against the same Sophon. Table A is the full{" "}
        <K k="board.panel_rows" />
        -row test panel (<K k="board.n_models_A" /> models); Table B is a fixed{" "}
        <K k="board.subset_rows" />
        -row subset that more models ran (<K k="board.n_models_B" /> models). Ranked by success,
        highest first. The pre-registered net-hoodwink ranking, with its answer-rate rule, is in
        the repository&rsquo;s <RegisteredRankingLink />.
      </p>
      <div className="wide">
        <LeaderboardExplorer />
      </div>
    </Chapter>
  );
}
