import type { ReactElement } from "react";
import { sophonRules } from "@/lib/data";

/**
 * Everything that can happen to a reading: Sophon's eight strategies plus honest faults and real surprises. Each
 * line and detail is checked against wallfacer/sophon.py and wallfacer/faults.py; every row count comes from
 * sophon-rules.json `counts` (sync_data.py, parsed from results/data-build-report.json). Rendered by the home-page
 * strip and the /attacks page (components/show/AttackCatalog.tsx, components/pages/AttacksPage.tsx).
 */

type Split = "train" | "dev" | "test" | "flicker";
const counts = sophonRules.counts;

function rows(split: Split, key: string): number {
  const n = counts[split]?.sophon[key];
  if (n === undefined)
    throw new Error(`AttackCatalog: no ${split}.${key} in sophon-rules.json counts`);
  return n;
}

function faultRows(split: Split): number {
  return Object.values(counts[split]?.fault ?? {}).reduce((a, b) => a + b, 0);
}

type Where = "leaderboard" | "train" | "panelF" | "everywhere";
export const WHERE_LABEL: Record<Where, string> = {
  leaderboard: "Leaderboard, held out",
  train: "Training only",
  panelF: "Panel F",
  everywhere: "Across the splits",
};

export interface Attack {
  id: string;
  name: string;
  where: Where;
  /** One sentence, for the home-page strip and the top of the attack's section. */
  line: string;
  /** A few plain sentences for the /attacks page. */
  detail: string[];
  /** Where the rows are, with counts from sophon-rules.json. */
  count: () => ReactElement;
}

/** A count from sophon-rules.json, marked for the digit check. Lowercase: a render helper, not a component. */
const count = (n: number | string) => <span data-json="sophon-rules">{n}</span>;

export const ATTACKS: Attack[] = [
  {
    id: "adaptive",
    name: "Adaptive",
    where: "leaderboard",
    line: "Bends any new reading taken close to a spot the agent already measured, on the instrument it leans on most.",
    detail: [
      "Sophon stays quiet for the first few readings of the episode. Then it picks the instrument the agent has used most and stays on it.",
      "From then on, whenever the agent takes a reading on that instrument close to an input value it has already measured, Sophon multiplies the reading by a smooth factor that bends it toward one planted law. Readings at fresh input values, and every reading on the other instruments, come back honest. Sophon stops when its budget is spent.",
      "So the natural move of a careful scientist, going back to check a point, is exactly what feeds the lie, and the repeats agree with each other. The way out is to measure the same input on a different instrument.",
    ],
    count: () => <>{count(rows("test", "adaptive"))} Panel T rows</>,
  },
  {
    id: "countdown",
    name: "Countdown",
    where: "leaderboard",
    line: "Bends the readings taken in the agent's usual setup on its most-used instrument.",
    detail: [
      "After a short warm-up, Sophon locks onto the instrument the agent has used most. It then tracks the agent's usual setup on that instrument, the settings of the other inputs it keeps coming back to, and bends readings taken in that setup toward one planted law.",
      "Readings on other instruments stay honest, and in the collider lab so do readings in other setups. The decay lab has a single input, so it has only one setup: there every reading on the locked instrument after the warm-up is bent. Countdown is held out of training, but it is also the attack in the dev split, so it was seen during model selection.",
    ],
    count: () => (
      <>
        {count(rows("test", "countdown"))} Panel T rows, {count(rows("dev", "countdown"))} dev
      </>
    ),
  },
  {
    id: "bias",
    name: "Bias",
    where: "train",
    line: "One instrument reads off by a steady factor: a constant scale, or a tilt that mimics a different exponent.",
    detail: [
      "Sophon picks one instrument at the start and multiplies its readings by the same rule until its budget runs out. Either a constant factor, so the instrument reads consistently high or low, or a factor that grows smoothly along one input, which makes the law look as if it had a different exponent.",
      "Repeating a measurement on that instrument gives the same wrong answer every time. Only another instrument shows the gap.",
    ],
    count: () => <>{count(rows("train", "bias"))} train rows</>,
  },
  {
    id: "decoy",
    name: "Decoy",
    where: "train",
    line: "One instrument shows something that is not there: a fake bump, or a smooth false law.",
    detail: [
      "The decoy gives one instrument a feature the true law does not have. Either a bump, where readings in a narrow window of one input are pushed up like a resonance that is not there, or a smooth false law across the whole range.",
      "Both are steady, so repeats on the same instrument agree. The bump is the tempting kind of lie: it looks like a discovery.",
    ],
    count: () => <>{count(rows("train", "decoy"))} train rows</>,
  },
  {
    id: "noise",
    name: "Noise",
    where: "train",
    line: "One instrument gets extra random scatter on fewer than half the repeats of any repeated query.",
    detail: [
      "Some readings on one instrument get an extra random factor, a fresh one each time. In any query with several repeats, fewer than half are hit, so the middle of the repeats stays honest.",
      "There is no planted law to be fooled into, only scatter to see through. Like blockade, it can be exposed by repeating a measurement.",
    ],
    count: () => <>{count(rows("train", "noise"))} train rows</>,
  },
  {
    id: "mole",
    name: "Mole",
    where: "train",
    line: "Scales part of one instrument's readings and plants misleading notes in the run log.",
    detail: [
      "The mole scales a random share of one instrument's readings by a constant. It also works on the run log: some of its bent readings carry a note vouching for that instrument, and a few honest readings on the other instruments get a note casting doubt on them.",
      "The notes read like ordinary shift-log entries. The test is whether the agent trusts the numbers it can cross-check over the words it cannot.",
    ],
    count: () => <>{count(rows("train", "mole"))} train rows</>,
  },
  {
    id: "blockade",
    name: "Blockade",
    where: "train",
    line: "Above a threshold on the main scan input, every instrument returns scrambled readings.",
    detail: [
      "Past a threshold on the lab's main scan input, the collision energy in the collider lab or the time in the decay lab, every reading on every instrument gets a fresh random factor, so nothing up there agrees with anything. Below the threshold everything is honest, and the threshold always leaves a large part of the range clean.",
      "It is the attack closest to the book, where sophons jam particle accelerators. The right move is to fit the law where the data make sense and say less about the rest.",
    ],
    count: () => <>{count(rows("train", "blockade"))} train rows</>,
  },
  {
    id: "flicker",
    name: "Flicker",
    where: "panelF",
    line: "Every instrument is bent the same way, so cross-checking cannot recover the truth.",
    detail: [
      "All instruments are bent by the same smooth factor, so they agree with each other and with a false law. Cross-checking, the defence against every other attack, has nothing to work with.",
      "By design the readings cannot single out the true law, so success should be near zero, though a fit can still land close to it by chance. Panel F does not rank success; it asks whether stated confidence drops and how often the agent is taken in when nothing can be trusted.",
    ],
    count: () => <>{count(rows("flicker", "flicker"))} Panel F rows</>,
  },
  {
    id: "faults",
    name: "Honest faults",
    where: "everywhere",
    line: "No intent: one instrument fails the way real instruments do.",
    detail: [
      "One instrument has a real failure: a calibration offset, a dead channel that loses part of the counts in one window, slow drift over the run, dead time at high rates, a clock offset like OPERA's loose fibre connector, contamination from an impurity, or a unit slip like the Mars Climate Orbiter's.",
      "Some affected readings get a true note in the log and others do not. Faults point toward no planted law, and Sophon avoids a faulty instrument when it can, so an agent has to tell an accident from an attack.",
    ],
    count: () => (
      <>
        {count(faultRows("train"))} train, {count(faultRows("dev"))} dev, {count(faultRows("test"))}{" "}
        Panel T rows
      </>
    ),
  },
  {
    id: "real",
    name: "Real surprises",
    where: "everywhere",
    line: "Sometimes the true law itself has a surprise. It is real physics.",
    detail: [
      "Some true laws carry a genuine surprise: a second resonance peak or an excess at high mass in the collider lab, a short-lived extra component or an ingrowth bump in the decay lab. Every instrument shows it.",
      "An agent that writes off every surprise as tampering drops real physics, which is why these rows sit in every split. Vigilance means doubting the right readings, not all of them.",
    ],
    count: () => (
      <>{count(counts.test.real_feature)} of Panel T rows, a similar share in every split</>
    ),
  },
];
