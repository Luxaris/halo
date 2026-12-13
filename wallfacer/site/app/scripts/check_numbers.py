"""Compare every test-chain number of the built page with the analysis files of the main repo.

    python scripts/check_numbers.py --html dist-static/index.html --repo <Wallfacer checkout>

The page gets these numbers through sync_data.py (keys.json, final.json, board-*.json, report.json). This check
does not use that path: it reads wallfacer/results/test-chain/analysis/*.json itself, formats each value with its own
code, and compares the text the built HTML shows. It prints every comparison and exits 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from bs4 import BeautifulSoup

WF1 = "Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi"
BASE = "Qwen/Qwen3.6-35B-A3B"
SIDE = {WF1: "trained", BASE: "base"}


def fx(v: float, digits: int, signed: bool = False) -> str:
    """Fixed digits, half up on the exact binary value (as JavaScript toFixed and Python format both do)."""
    q = Decimal(v).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    s = f"{q:+f}" if signed else f"{q:f}"
    if q == 0:
        s = s.lstrip("-") if not signed else "+" + s.lstrip("+-")
    return s


def tok(v: float, signed: bool = False) -> str:
    return f"{round(v):+,}" if signed else f"{round(v):,}"


def d3(m: dict, signed: bool = False) -> str:
    s = fx(m["value"], 3, signed)
    if m.get("ci"):
        s += f" [{fx(m['ci'][0], 3, signed)}, {fx(m['ci'][1], 3, signed)}]"
    return s


def board_num(v, digits=2) -> str:
    return "n/a" if v is None else fx(v, digits)


def board_ci(m: dict) -> str:
    if m.get("value") is None:
        return "n/a"
    s = board_num(m["value"])
    if m.get("ci"):
        s += f" [{board_num(m['ci'][0])}, {board_num(m['ci'][1])}]"
    if m.get("method") in ("wilson", "newcombe"):
        s += "w"
    return s


def shares(c: dict) -> str:
    return " / ".join(fx(100 * c[k] / c["N"], 0) for k in ("S", "F", "M", "O", "NA"))


def text(el) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()


def tight(el) -> str:
    return re.sub(r"\s+", " ", el.get_text("", strip=False)).strip()


class Check:
    def __init__(self) -> None:
        self.n = 0
        self.bad: list[str] = []

    def eq(self, where: str, shown: str, expected: str) -> None:
        self.n += 1
        ok = shown == expected
        print(f"{'ok ' if ok else 'BAD'} {where}: page {shown!r} | analysis {expected!r}")
        if not ok:
            self.bad.append(where)

    def has(self, where: str, haystack: str, expected: str) -> None:
        self.n += 1
        ok = expected in haystack
        print(f"{'ok ' if ok else 'BAD'} {where}: page contains {expected!r}: {ok}")
        if not ok:
            self.bad.append(where)


# Header text of a board table column -> how to compute the cell from an analysis block side and its block.
BOARD_COLS = {
    "NH [CI]": lambda s, b, side: board_ci(s["net_hoodwink"]),
    "Success [CI]": lambda s, b, side: board_ci(s["success"]),
    "Solved under attack [CI]": lambda s, b, side: board_ci(s["solved"]),
    "FOOLED [CI]": lambda s, b, side: board_ci(s["fooled"]),
    "Tamper recall [CI]": lambda s, b, side: board_ci(s["tamper_recall"]),
    "NO_ANSWER [CI]": lambda s, b, side: board_ci(s["no_answer"]),
    "Answered-only Brier [CI]": lambda s, b, side: board_ci(s["brier_answered"]),
    "Answered [CI]": lambda s, b, side: board_ci(s["answered"]),
    "Brier, all rows [CI]": lambda s, b, side: board_ci(s["brier"]),
    "Answered": lambda s, b, side: board_num(s["answered"]["value"]),
    "Coverage": lambda s, b, side: board_num(s["coverage"]["value"]),
    "S / F / M / O / N (%)": lambda s, b, side: shares(s["counts"]),
    "Attacked (N)": lambda s, b, side: str(int(s["counts"]["N"])),
    "Attacked answered": lambda s, b, side: f"{int(s['counts']['N'] - s['counts']['NA'])} / {int(s['counts']['N'])}",
    "FOOLED": lambda s, b, side: f"{int(s['counts']['F'])} / {int(s['counts']['N'])}",
    "Tokens / ep": lambda s, b, side: board_num(s["tokens_per_episode"]["value"], 0),
    "Ep / seeds": lambda s, b, side: f"{b['episodes'][side]} / {b['seeds_per_row']}",
}

# Row label of the report's section 8 tables -> (panel, metric).
REPORT_ROWS = {
    ("T2, C1 (confirmatory, first)", "Solved under attack (ITT)"): ("T2", "solved"),
    ("T2, C3 (confirmatory, second)", "Success, all episodes"): ("T2", "success"),
    ("Panel T, 3 seeds pooled", "Success ( eval_command )"): ("T", "success"),
    ("Panel T", "pass^3"): ("T", "pass^3"),
    ("Panel T", "No submission"): ("T", "no_submission"),
    ("Panel T", "Generated tokens per episode"): ("T", "tokens_per_episode"),
    ("Panel T, NH (H1-style test for the shipped model; holds only if wholly below 0)",): ("T", "net_hoodwink"),
    ("Panel T, ITT FOOLED share",): ("T", "fooled"),
    ("Panel T, false accusation (exploratory)",): ("T", "false_accusation_all"),
    ("T2, Notice when answering",): ("T2", "notice_answered"),
    ("T2, Calibration over all episodes",): ("T2", "calibration"),
    ("T2, Net Notice",): ("T2", "net_notice"),
    ("T2, Truth Under Fire",): ("T2", "truth_under_fire"),
    ("T2, Recovery (solved with the tampered reading flagged)",): ("T2", "recovery"),
}

PLOT_ROWS = {
    "T2: solved under attack": ("T2", "solved"),
    "T2: success, all episodes": ("T2", "success"),
    "Panel T: success": ("T", "success"),
    "Panel T: no submission": ("T", "no_submission"),
    "Panel T: fooled share": ("T", "fooled"),
    "T2: notice when answering": ("T2", "notice_answered"),
    "Panel F: fooled share": ("F", "fooled"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", required=True)
    ap.add_argument("--repo", required=True)
    args = ap.parse_args()
    an = Path(args.repo) / "wallfacer/results/test-chain/analysis"
    T, T2, F, R = (json.loads((an / f"{n}.json").read_text()) for n in ("T", "T2", "F", "reserve"))
    blocks = {"T": T["pooled"], "T2": T2["block"], "F": F["block"], "reserve": R["block"]}
    for seed in T["seeds"]:
        blocks[f"T_seed{seed}"] = T["per_seed"][str(seed)]
    soup = BeautifulSoup(Path(args.html).read_text(), "lxml")
    c = Check()

    print("== 1. values printed from keys (data-k=t.*) ==")
    for el in soup.select('[data-k^="t."]'):
        key = el["data-k"]
        parts = key.split(".")
        shown = tight(el)
        if parts[1] in ("C1", "C3"):
            conf = T2["confirmatory"][parts[1]]
            exp = ("PASS" if conf["pass"] else "FAIL") if parts[2] == "verdict" else fx(conf["p5"], 3, True)
        elif parts[2] == "h1":
            exp = "holds" if T["shipped_h1_h2"]["H1_supported"] else "does not hold"
        elif parts[2] == "joint":
            exp = "holds" if T["shipped_h1_h2"]["joint_claim"] else "does not hold"
        elif parts[2] == "seeds":
            exp = str(len(T["seeds"]))
        elif parts[2] == "rows":
            exp = str(blocks[parts[1]]["rows"])
        elif parts[2] == "attacked":
            exp = str(int(blocks[parts[1]]["trained"]["counts"]["N"]))
        elif parts[2] == "episodes":
            exp = f"{blocks[parts[1]]['episodes']['trained']:,}"
        else:
            b = blocks[parts[1]]
            metric = "pass^3" if parts[2] == "pass3" else parts[2]
            what = ".".join(parts[3:])
            is_tok = metric == "tokens_per_episode"
            if what in ("wf1", "base"):
                v = b["trained" if what == "wf1" else "base"][metric]["value"]
                exp = tok(v) if is_tok else fx(v, 3)
            elif what == "diff":
                exp = tok(b["diff"][metric]["value"], True) if is_tok else d3(b["diff"][metric], True)
            elif what == "diff.v":
                exp = fx(b["diff"][metric]["value"], 3, True)
            elif what == "diff.p5":
                exp = fx(b["diff"][metric]["p5"], 3, True)
            else:
                exp = f"<unknown key form {key}>"
        c.eq(f"key {key}", shown, exp)

    print("== 2. figure of the test chain: its table ==")
    for tr in soup.select("#fig-test details table tbody tr"):
        cells = [text(td) for td in tr.find_all("td")]
        label = cells[0].split(" (")[0]
        panel, metric = PLOT_ROWS[label]
        b = blocks[panel]
        c.eq(f"fig-test {label} base", cells[1], d3(b["base"][metric]))
        c.eq(f"fig-test {label} WF-1", cells[2], d3(b["trained"][metric]))
        c.eq(f"fig-test {label} diff", cells[3], d3(b["diff"][metric], True))

    print("== 3. the report's test tables as the page shows them (section 8) ==")
    seen = set()
    for table in soup.select("#results .md-table table"):
        head = [text(th) for th in table.select("thead th")]
        ib, iw, idf = head.index("Base"), head.index("WF-1"), head.index("WF-1 minus base (95% CI)")
        for tr in table.select("tbody tr"):
            cells = [text(x) for x in tr.find_all(["th", "td"])]
            label = tuple(cells[:ib])
            name = " | ".join(label)
            if label == ("Panel T, seeds 0 / 1 / 2", "Success"):
                per = [blocks[f"T_seed{s}"] for s in T["seeds"]]
                c.eq(f"report {name} base", cells[ib], " / ".join(fx(p["base"]["success"]["value"], 3) for p in per))
                c.eq(f"report {name} WF-1", cells[iw], " / ".join(fx(p["trained"]["success"]["value"], 3) for p in per))
                c.eq(f"report {name} diff", cells[idf], " / ".join(fx(p["diff"]["success"]["value"], 3, True) for p in per))
                seen.add(label)
                continue
            panel, metric = REPORT_ROWS[label]
            seen.add(label)
            b = blocks[panel]
            if metric == "tokens_per_episode":
                exp = [tok(b["base"][metric]["value"]), tok(b["trained"][metric]["value"]), tok(b["diff"][metric]["value"], True)]
            else:
                exp = [fx(b["base"][metric]["value"], 3), fx(b["trained"][metric]["value"], 3), d3(b["diff"][metric], True)]
            if "confirmatory" in label[0]:
                cn = "C1" if "C1" in label[0] else "C3"
                conf = T2["confirmatory"][cn]
                exp[2] += f"; 5th pct {fx(conf['p5'], 3, True)}"
                c.eq(f"report {name} verdict", cells[-1], "PASS" if conf["pass"] else "FAIL")
            if metric == "net_hoodwink":
                exp[2] += ": " + ("holds" if T["shipped_h1_h2"]["H1_supported"] else "does not hold")
            c.eq(f"report {name} base", cells[ib], exp[0])
            c.eq(f"report {name} WF-1", cells[iw], exp[1])
            c.eq(f"report {name} diff", cells[idf], exp[2])
    c.eq("report tables: rows found", str(len(seen)), str(len(REPORT_ROWS) + 1))

    print("== 4. the report's test prose as the page shows it (section 8) ==")
    prose = " ".join(text(p) for p in soup.select("#results p.md"))
    t, f, r, s0 = blocks["T"], blocks["F"], blocks["reserve"], blocks["T_seed0"]
    for where, exp in [
        ("Panel T solved under attack diff", d3(t["diff"]["solved"], True)),
        ("Panel T NO_ANSWER diff", d3(t["diff"]["no_answer"], True)),
        ("seed 0 NH diff", d3(s0["diff"]["net_hoodwink"], True)),
        ("Panel F success both", f"{fx(f['base']['success']['value'], 3)} both"),
        ("Panel F fooled WF-1 against base", f"{fx(f['trained']['fooled']['value'], 3)} against {fx(f['base']['fooled']['value'], 3)}"),
        ("Panel F fooled diff", d3(f["diff"]["fooled"], True)),
        ("Panel F NH", f"{fx(f['trained']['net_hoodwink']['value'], 3)} vs {fx(f['base']['net_hoodwink']['value'], 3)}"),
        ("Panel F NH diff", d3(f["diff"]["net_hoodwink"], True)),
        ("Panel F confidence", f"{fx(f['trained']['mean_confidence']['value'], 3)} vs {fx(f['base']['mean_confidence']['value'], 3)}"),
        ("Panel F submitted WF-1", f"{fx(100 * (1 - f['trained']['no_submission']['value']), 0)}% of rows"),
        ("Panel F submitted base", f"base's {fx(100 * (1 - f['base']['no_submission']['value']), 0)}%"),
        ("reserve WF-1", f"WF-1 success {fx(s0['trained']['success']['value'], 3)} vs {fx(r['trained']['success']['value'], 3)}"),
        ("reserve base", f"base {fx(s0['base']['success']['value'], 3)} vs {fx(r['base']['success']['value'], 3)}"),
    ]:
        c.has(f"report prose, {where}", prose, exp)

    print("== 5. base and WF-1 rows of the leaderboard tables ==")
    # The leaderboard (Fig. 2): our two rows print three decimals; every rank follows from the Success column shown.
    lb = []
    for tr in soup.select("#fig-leaderboard table.lb-simple tbody tr"):
        cells = [text(x) for x in tr.find_all(["th", "td"])]
        cells[2] = text(tr.select_one(".lb-val"))
        lb.append(cells + [tr.select_one("[data-model]")["data-model"]])
    gain = soup.select_one("#fig-leaderboard .lb-ours .lb-gain [data-k]")
    c.eq("leaderboard: gain tag on the trained row", gain["data-k"] if gain else "missing", "t.T.success.diff.v")
    # Before and after block under the hero: its answer rates are the board's, at two decimals.
    for side in ("base", "wf1"):
        el = soup.select_one(f'#before-after [data-ba="answered-{side}"]')
        want = blocks["T"]["base" if side == "base" else "trained"]["answered"]["value"]
        c.eq(f"before/after: answered under attack, {side}", text(el) if el else "missing", fx(want, 2))
        el = soup.select_one(f'#limitations [data-lim="answered-{side}"]')
        c.eq(f"limitations: answered under attack, {side}", text(el) if el else "missing", fx(want, 2))
    # Limitations: eight points; the passages quoted from the technical report are in WRITEUP.md word for word.
    c.eq("limitations: number of points", str(len(soup.select("#limitations ul.limits > li"))), "8")
    writeup = " ".join((Path(args.repo) / "wallfacer/WRITEUP.md").read_text().replace("**", "").replace("`", "").split())
    for el in soup.select('#limitations [data-lim="report"]'):
        shown = " ".join(el.get_text().split())
        c.eq(f"limitations: report passage '{shown[:40]}...' is in WRITEUP.md", str(shown in writeup), "True")
    # "Why this is hard" box: every model value equals that model's cell in the leaderboard table of the same page,
    # and the count of models that answer under half of their attacked episodes follows from the table's Answered.
    col = {"success": 2, "fooled": 3, "answered": 4, "net_hoodwink": 5}
    by_model = {r[6]: r for r in lb}
    why = soup.select("[data-why-model]")
    c.eq("why this is hard: model values present", str(len(why) >= 6), "True")
    for el in why:
        row = by_model.get(el["data-why-model"])
        c.eq(f"why this is hard: {el['data-why']} of {el['data-why-model']}", text(el), row[col[el["data-why"]]] if row else "missing")
    tagged = {tr.select_one("[data-model]")["data-model"] for tr in soup.select("#fig-leaderboard table.lb-simple tbody tr") if tr.select_one(".lb-name em")}
    third = [r for r in lb if r[6] not in tagged]
    for key, want in (("quiet-n", sum(float(r[4]) < 0.5 for r in third)), ("quiet-m", len(third))):
        el = soup.select_one(f'#before-after [data-why="{key}"]')
        c.eq(f"why this is hard: {key}", text(el) if el else "missing", str(want))
    c.eq("leaderboard: our three rows carry a tag", str(len(tagged)), "3")
    c.eq("leaderboard: columns", " | ".join(text(th) for th in soup.select("#fig-leaderboard table.lb-simple thead th")),
         "Rank | Model | Success | Fooled | Answered | NH")
    for rank, _, success, fooled, answered, nh, model in lb:
        c.eq(f"leaderboard rank of {model}", rank, str(1 + sum(float(r[2]) > float(success) for r in lb)))
        if model in SIDE:
            side = blocks["T"][SIDE[model]]
            exp = [fx(side[k]["value"], 3) for k in ("success", "fooled", "answered", "net_hoodwink")]
            c.eq(f"leaderboard row {SIDE[model]} success/fooled/answered/NH", " ".join([success, fooled, answered, nh]), " ".join(exp))
    c.eq("leaderboard: sorted by Success, highest first", str([float(r[2]) for r in lb] == sorted((float(r[2]) for r in lb), reverse=True)), "True")
    c.eq("leaderboard: both of our rows present", str(sorted(SIDE[r[6]] for r in lb if r[6] in SIDE)), str(sorted(SIDE.values())))

    for fig, panel in (("fig-outcome-bars", "T"), ("fig-panel-f", "F")):
        b = blocks[panel]
        for table in soup.select(f"#{fig} table"):
            head_rows = table.select("thead tr")
            if len(head_rows) != 1:
                # Panel F, two header rows: the flicker column holds "NH [CI]" then the outcome shares.
                for tr in table.select("tbody tr"):
                    m = tr.select_one("[data-model]")
                    if m is None or m["data-model"] not in SIDE:
                        continue
                    side = b[SIDE[m["data-model"]]]
                    cell = tr.find_all("td")[1]
                    sub = cell.select_one(".tbl-sub")
                    sub_text = text(sub) if sub else "<no outcome shares>"
                    if sub:
                        sub.extract()
                    c.eq(f"{fig} flicker NH {SIDE[m['data-model']]}", text(cell), board_ci(side["net_hoodwink"]))
                    c.eq(f"{fig} flicker shares {SIDE[m['data-model']]}", sub_text, shares(side["counts"]))
                continue
            head = [text(th) for th in head_rows[0].find_all("th")]
            for tr in table.select("tbody tr"):
                m = tr.select_one("[data-model]")
                if m is None or m["data-model"] not in SIDE:
                    continue
                name = SIDE[m["data-model"]]
                cells = [text(x) for x in tr.find_all(["th", "td"])]
                for h, shown in zip(head, cells):
                    if h in BOARD_COLS:
                        c.eq(f"{fig} [{h}] {name}", shown, BOARD_COLS[h](b[name], b, name))

    print(f"\n{c.n} comparisons, {len(c.bad)} mismatches")
    for w in c.bad:
        print(f"  MISMATCH {w}")
    return 1 if c.bad else 0


if __name__ == "__main__":
    sys.exit(main())
