"""Test chain plumbing on the VM (stdlib only). Reads only episode counts and the error flag, never a score.

    tc_retry.py count TRAJ                 "N episodes, E errors"
    tc_retry.py smoke S SMOKE_TSV          exit 1 unless every smoke job exited 0 with all its rows and no error
    tc_retry.py retry S JOBS_TSV K         print retry-round-K jobs: per chunk (with its earlier retries), the rows
                                           with no error-free episode yet, as a new data file and job (section 8)
"""

import json
import sys
from pathlib import Path


def episodes(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("type") == "episode":
            out.append(r)
    return out


def errored(ep: dict) -> bool:
    return bool(ep.get("generation_error") or (ep.get("info") or {}).get("error"))


def prompt(ep: dict) -> str:
    user = next((m for m in ep.get("messages") or [] if m.get("role") == "user"), {})
    return str(user.get("content"))


def jobs(tsv: Path) -> list[list[str]]:
    return [line.split("\t") for line in tsv.read_text().splitlines() if line.strip()]


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "count":
        eps = episodes(Path(sys.argv[2]))
        print(f"{len(eps)} episodes, {sum(map(errored, eps))} errors")
        return
    s = Path(sys.argv[2])
    if cmd == "smoke":
        ok = True
        for name, model, _, _, rows, _, d in jobs(Path(sys.argv[3])):
            done = s / "runs" / d / f"{name}.done"
            eps = episodes(s / "runs" / d / f"{name}.trajectories.jsonl")
            code = done.read_text().strip() if done.exists() else "missing"
            good = code == "0" and len(eps) == int(rows) and not any(map(errored, eps))
            print(f"smoke {model}: exit {code}, {len(eps)} of {rows} episodes, {sum(map(errored, eps))} errors")
            ok &= good
        sys.exit(0 if ok else 1)
    k = int(sys.argv[4])
    groups: dict[tuple[str, str], list[list[str]]] = {}
    for j in jobs(Path(sys.argv[3])):
        base = j[0].split(".retry")[0]
        groups.setdefault((j[6], base), []).append(j)
    for (d, base), js in groups.items():
        first = next(j for j in js if j[0] == base)
        rows = [x for x in (s / "data" / first[3]).read_text().splitlines() if x.strip()]
        fine = set()
        for j in js:
            for ep in episodes(s / "runs" / d / f"{j[0]}.trajectories.jsonl"):
                if not errored(ep):
                    fine.add(prompt(ep))
        todo = [x for x in rows if str(json.loads(x).get("prompt")) not in fine]
        if not todo:
            continue
        f = f"{d}.{base}.retry{k}.jsonl"
        (s / "data" / f).write_text("".join(x + "\n" for x in todo))
        print("\t".join([f"{base}.retry{k}", first[1], first[2], f, str(len(todo)), first[5], d]))


if __name__ == "__main__":
    main()
