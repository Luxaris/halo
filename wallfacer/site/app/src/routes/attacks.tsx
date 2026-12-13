import { createFileRoute } from "@tanstack/react-router";
import { pageHead } from "@/lib/site";
import { AttacksPage } from "@/components/pages/AttacksPage";

const TITLE = "Every attack, explained: Wallfacer";
const DESCRIPTION =
  "How Sophon bends an AI scientist's readings: the adaptive and countdown attacks held out for the leaderboard, " +
  "the training attacks, flicker, and the honest faults and real surprises that are not attacks at all.";

export const Route = createFileRoute("/attacks")({
  head: () => pageHead("/attacks", TITLE, DESCRIPTION),
  component: AttacksPage,
});
