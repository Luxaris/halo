// Client entry of the static export (index.html): hydrates the markup scripts/prerender.tsx wrote into #root.
import { hydrateRoot } from "react-dom/client";
import { App } from "@/App";
import "@/styles.css";

hydrateRoot(document.getElementById("root")!, <App />);
