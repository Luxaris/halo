// Fullscreen for one element: the Fullscreen API with the webkit prefix (desktop Safari, iPad), and on iPhone Safari,
// which has no element fullscreen, a CSS fallback: `pseudo` is true and the caller pins the element over the whole
// viewport (position: fixed; inset: 0). Esc exits either way; page scroll is locked while the fallback is on.
import { useCallback, useEffect, useState, type RefObject } from "react";

type FsDoc = Document & {
  webkitFullscreenElement?: Element | null;
  webkitExitFullscreen?: () => Promise<void> | void;
};
type FsEl = HTMLElement & { webkitRequestFullscreen?: () => Promise<void> | void };
type Lockable = ScreenOrientation & { lock?: (o: string) => Promise<void> };

const fsElement = () =>
  document.fullscreenElement ?? (document as FsDoc).webkitFullscreenElement ?? null;

export function useFullscreen<T extends HTMLElement>(ref: RefObject<T | null>) {
  const [native, setNative] = useState(false);
  const [pseudo, setPseudo] = useState(false);

  useEffect(() => {
    const on = () => setNative(!!ref.current && fsElement() === ref.current);
    document.addEventListener("fullscreenchange", on);
    document.addEventListener("webkitfullscreenchange", on);
    return () => {
      document.removeEventListener("fullscreenchange", on);
      document.removeEventListener("webkitfullscreenchange", on);
    };
  }, [ref]);

  useEffect(() => {
    if (!pseudo) return;
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPseudo(false);
    };
    const html = document.documentElement;
    const overflow = html.style.overflow;
    html.style.overflow = "hidden";
    document.addEventListener("keydown", key);
    return () => {
      html.style.overflow = overflow;
      document.removeEventListener("keydown", key);
    };
  }, [pseudo]);

  const enter = useCallback(() => {
    const el = ref.current as FsEl | null;
    if (!el) return;
    const req = el.requestFullscreen
      ? () => el.requestFullscreen({ navigationUI: "hide" })
      : el.webkitRequestFullscreen
        ? () => el.webkitRequestFullscreen!()
        : null;
    if (!req) {
      setPseudo(true);
      return;
    }
    Promise.resolve(req())
      .then(() => (screen.orientation as Lockable | undefined)?.lock?.("landscape").catch(() => {}))
      .catch(() => setPseudo(true));
  }, [ref]);

  const exit = useCallback(() => {
    setPseudo(false);
    if (!fsElement()) return;
    const d = document as FsDoc;
    if (document.exitFullscreen) document.exitFullscreen().catch(() => {});
    else d.webkitExitFullscreen?.();
  }, []);

  const full = native || pseudo;
  const toggle = useCallback(() => (full ? exit() : enter()), [full, enter, exit]);
  return { full, pseudo, toggle, exit };
}

/** Expand / collapse icons shared by the hero and the explainer. */
export const FS_ICON = {
  enter: "M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10",
  exit: "M6 2.5V6H2.5M13.5 6H10V2.5M10 13.5V10h3.5M2.5 10H6v3.5",
};
