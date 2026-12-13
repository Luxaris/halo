import { Chapter } from "@/components/Chapter";
import { CountdownStrip } from "@/components/show/CountdownStrip";
import { SophonLockScripted } from "@/components/show/SophonLockScripted";

export function Ch09Demo() {
  return (
    <Chapter turn={9} show="SOPHON LOCK" title="Try it: how Sophon plants a law" id="demo">
      <p>
        Pick a strategy for the agent and watch Sophon answer it, one experiment at a time.
        Repeating the same spot does not help: the repeats come from the one counter Sophon is
        bending toward the planted law, so they cannot catch it. Cross-checking the counters against
        each other does.
      </p>
      <div className="wide">
        <SophonLockScripted />
      </div>
      <p>
        The held-out countdown attack works differently: it follows the observer's setup, as the
        countdown in the novel followed one man and not one camera. The adaptive attack instead
        reacts to which regions the agent has queried.
      </p>
      <div className="wide">
        <CountdownStrip />
      </div>
    </Chapter>
  );
}
