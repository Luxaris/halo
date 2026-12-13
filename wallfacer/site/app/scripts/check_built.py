"""Checks on the built static site (every file of the folder that would be uploaded). Exits 1 on any finding.

    python scripts/check_built.py dist-static

1. no secret or private detail in any file, 2. the rules of the competition writeup (required section and line, no
unfinished or placeholder text, no em dash), 3. the pages load nothing from another host, 4. every internal link has
a target. Patterns that would themselves be private (names, places, handles) are read from a tab-separated file
outside the repo, `WF_PRIVATE_PATTERNS` (default ~/.cache/wallfacer/secrets/site_private_patterns.tsv: one
`label<TAB>regex` per line); the check fails if that file is missing.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup

TEXT_SUFFIXES = {".html", ".js", ".css", ".json", ".webmanifest", ".svg", ".txt", ".md", ".xml"}
PRIVATE_PATTERNS = Path(os.environ.get("WF_PRIVATE_PATTERNS", Path.home() / ".cache/wallfacer/secrets/site_private_patterns.tsv"))
FORBIDDEN = [
    ("hf token", r"hf_[A-Za-z0-9]{20,}"),
    ("api key", r"\b(?:sk-[A-Za-z0-9_\-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|nvapi-\w{20,})"),
    ("bearer", r"Bearer [A-Za-z0-9_\-\.=+/~]{16,}"),
    ("private key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("home path", r"/home/[a-z]|/Users/[A-Za-z]|C:\\\\Users"),
[REMOVED: private]
[REMOVED: private]
[REMOVED: private]
    ("wandb", r"wandb\.ai/|wandb_entity|WANDB_"),
    ("placeholder", r"PENDING|wallfacer\.example|lorem ipsum|\bTODO\b|\bTBD\b|available at launch"),
    ("lovable", r"lovable"),
    ("em dash", "\u2014"),
]
# Hosts a page may link to (never load from).
LINK_HOSTS = {"huggingface.co", "github.com", "arxiv.org", "reitermk.github.io"}


def main() -> int:
    root = Path(sys.argv[1])
    bad: list[str] = []
    if PRIVATE_PATTERNS.exists():
        FORBIDDEN.extend(tuple(line.split("\t", 1)) for line in PRIVATE_PATTERNS.read_text().splitlines() if "\t" in line)
    else:
        bad.append(f"private pattern file missing: {PRIVATE_PATTERNS}")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    token_file = Path.home() / ".cache/wallfacer/secrets/hf-von-neumann.token"
    token = token_file.read_text().strip() if token_file.exists() else None

    print(f"== {len(files)} files ==")
    for p in files:
        if p.stat().st_size > 10_000_000:
            bad.append(f"{p}: larger than 10 MB")
        if p.suffix not in TEXT_SUFFIXES:
            continue
        body = p.read_text(errors="replace")
        if token and token in body:
            bad.append(f"{p}: holds the Hugging Face token")
        for name, pat in FORBIDDEN:
            for m in re.finditer(pat, body, re.I if name not in ("placeholder", "place or school") else 0):
                ctx = body[max(0, m.start() - 40) : m.end() + 40].replace("\n", " ")
                bad.append(f"{p.relative_to(root)}: {name}: ...{ctx}...")
                break

    for page in ("index.html", "attacks.html"):
        soup = BeautifulSoup((root / page).read_text(), "lxml")
        ids = {el["id"] for el in soup.select("[id]")}
        # nothing loaded from another host
        for el in soup.select("[src], link[href]"):
            url = el.get("src") or el.get("href")
            if re.match(r"(?:https?:)?//", url) and el.get("rel") != ["canonical"]:
                bad.append(f"{page}: loads {url}")
            elif not re.match(r"(?:https?:)?//", url) and not (root / url.split("#")[0].split("?")[0]).exists():
                bad.append(f"{page}: missing file {url}")
        hosts = set()
        for a in soup.select("a[href]"):
            href = a["href"]
            if href.startswith("#"):
                if href[1:] not in ids:
                    bad.append(f"{page}: no target for {href}")
            elif re.match(r"https?://", href):
                host = re.match(r"https?://([^/]+)", href).group(1)
                hosts.add(host)
                if host not in LINK_HOSTS:
                    bad.append(f"{page}: link to an unlisted host {href}")
            else:
                path, _, frag = href.partition("#")
                target = root / ("index.html" if path in ("./", "") else path)
                if not target.exists():
                    bad.append(f"{page}: no file for {href}")
                if frag and target.exists() and target.suffix == ".html":
                    tids = {el["id"] for el in BeautifulSoup(target.read_text(), "lxml").select("[id]")}
                    if frag not in tids:
                        bad.append(f"{page}: no target for {href}")
        print(f"{page}: {len(soup.select('a[href]'))} links, external hosts {sorted(hosts)}")
        if page == "index.html":
            text = soup.get_text(" ")
            h2 = [re.sub(r"\s+", " ", h.get_text()).strip() for h in soup.find_all("h2")]
            print("h2:", h2)
            if h2.count("Platforms used") != 1:
                bad.append("index.html: not exactly one h2 titled 'Platforms used'")
            if "Team lead: @Luxaris" not in text:
                bad.append("index.html: no line 'Team lead: @Luxaris'")
            if not soup.select_one('a[href="./report.html"]'):
                bad.append("index.html: no link to report.html")
            plat = soup.select_one("#platforms-used")
            ptext = plat.get_text(" ") if plat else ""
            for name in ("Modal", "Nebius Token Factory", "Baseten", "White Circle"):
                if name not in ptext:
                    bad.append(f"index.html: Platforms used does not name {name}")
            if not re.search(r"SUBSET\s*100\s*ROWS", text):
                bad.append("index.html: no SUBSET 100 ROWS mark")
            # text a reader cannot see: only labels for screen readers are allowed, and they are listed here
            hidden = soup.select("[hidden], [style*='display:none'], [style*='display: none'], [style*='visibility:hidden'], [style*='font-size:0']")
            for el in hidden:
                bad.append(f"index.html: hidden element {str(el)[:120]}")
            sr = sorted({re.sub(r"\s+", " ", el.get_text()).strip() for el in soup.select(".lb-sr, .sr-only, .visually-hidden")})
            print("screen-reader-only labels:", sr)

    js_hosts = set()
    for p in files:
        if p.suffix == ".js":
            js_hosts |= set(re.findall(r"https?://([A-Za-z0-9.\-]+)", p.read_text(errors="replace")))
    print("hosts named in the scripts (links and library messages, none fetched):", sorted(js_hosts))
    for h in js_hosts:
        if re.search(r"googleapis|gstatic|cdn|unpkg|jsdelivr|analytics|sentry|segment|posthog", h):
            bad.append(f"script names a third-party host {h}")

    print(f"\n{len(bad)} findings")
    for b in bad:
        print("  FINDING", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
