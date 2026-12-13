import { createFileRoute } from "@tanstack/react-router";
import { PAGES, pageHead } from "@/lib/site";
import { App } from "@/App";

const { title: TITLE, description: DESCRIPTION } = PAGES["index.html"]!;

export const Route = createFileRoute("/")({
  head: () => pageHead("/", TITLE, DESCRIPTION),
  component: App,
});
