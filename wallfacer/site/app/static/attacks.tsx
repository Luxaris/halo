// Client entry of the static export (attacks.html).
import { hydrateRoot } from "react-dom/client";
import { AttacksPage } from "@/components/pages/AttacksPage";
import "@/styles.css";

hydrateRoot(document.getElementById("root")!, <AttacksPage />);
