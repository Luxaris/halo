/**
 * The site's public origin, used for canonical URLs, absolute social-card URLs, robots.txt and sitemap.xml.
 */
export const SITE_ORIGIN = "https://von-neumann-wallfacer-writeup.static.hf.space";

/** The routes with content, for the sitemap and canonical links. */
export const SITE_ROUTES = ["/", "/attacks"] as const;

export const OG_IMAGE = {
  url: `${SITE_ORIGIN}/motifs/og-card.png`,
  width: "1200",
  height: "630",
  alt: "Three suns on a figure-eight orbit, with the title Wallfacer",
};

/** Head tags every content route shares: canonical, Open Graph and Twitter card with the same image. */
export function pageHead(path: string, title: string, description: string, share = description) {
  const url = `${SITE_ORIGIN}${path}`;
  return {
    meta: [
      { title },
      { name: "description", content: description },
      { property: "og:type", content: "article" },
      { property: "og:site_name", content: "Wallfacer" },
      { property: "og:url", content: url },
      { property: "og:title", content: title },
      { property: "og:description", content: share },
      { property: "og:image", content: OG_IMAGE.url },
      { property: "og:image:width", content: OG_IMAGE.width },
      { property: "og:image:height", content: OG_IMAGE.height },
      { property: "og:image:alt", content: OG_IMAGE.alt },
      { name: "twitter:card", content: "summary_large_image" },
      { name: "twitter:title", content: title },
      { name: "twitter:description", content: share },
      { name: "twitter:image", content: OG_IMAGE.url },
      { name: "twitter:image:alt", content: OG_IMAGE.alt },
    ],
    links: [{ rel: "canonical", href: url }],
  };
}

/** Title and description of each page of the static export, by file name. */
export const PAGES: Record<string, { title: string; description: string }> = {
  "index.html": {
    title: "Wallfacer: Can an AI scientist be trained not to believe a lying instrument?",
    description:
      "A benchmark where an adversary called Sophon plants fake physical laws in an AI scientist's instruments, a " +
      "model post-trained on it with Halo, and its registered test results, wins and costs alike.",
  },
  "attacks.html": {
    title: "Every attack, explained: Wallfacer",
    description:
      "How Sophon bends an AI scientist's readings: the adaptive and countdown attacks held out for the leaderboard, " +
      "the training attacks, flicker, and the honest faults and real surprises that are not attacks at all.",
  },
};
