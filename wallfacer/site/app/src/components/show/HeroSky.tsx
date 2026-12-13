import { OrbitHero } from "@/components/motion/OrbitHero";

// The hero sky: OrbitHero (components/motion, by FableMotion) integrates published periodic three-body orbits live,
// with chaotic eras between them and the planet Trisolaris, and shows its own caption (era, orbit, civilization).
// Kept behind this one component so the hero animation can be swapped without touching the page.

/** Full-bleed sky for the hero: the live orbits plus the vignette that keeps the copy readable. */
export function HeroSky() {
  return (
    <>
      <OrbitHero />
      <div className="sky-vignette" aria-hidden="true" />
    </>
  );
}
