"""How much video does it need, and does it refuse when it should?   python honest.py"""
import json
import os
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import two_dots
from check import HERE, LENS, mark, people, same_people
from geometry import lens


def case(job):
    kind, start, seconds, late = job
    day, rate = ("03-05", 0.2) if kind == "empty hall" else ("03-12", 1.0)
    a, b = people(day, "a", rate), people(day, "b", rate)
    same = same_people(a, b) if kind == "right" else None
    a = {t: v for t, v in a.items() if start <= t < start + seconds}
    b = {round(t - late, 2): v for t, v in b.items() if start <= t - late < start + seconds}
    if kind == "one person":  # keep only whoever is nearest to one chosen person's place in each picture
        a, b = ({t: tuple(x[:1] for x in v) for t, v in p.items()} for p in (a, b))
    result = two_dots.answer(a, b, lens(LENS["a"]), lens(LENS["b"]))
    row = {"kind": kind, "start": start, "seconds": seconds, "late": late, "sure": result["sure"], "why": result["why"],
           **{k: result[k] for k in ("moments", "better", "spread", "halves") if k in result}}
    return {**row, **(mark(result["numbers"], same) if kind == "right" and "numbers" in result else {})}


if __name__ == "__main__":
    jobs = [("empty hall", 0, 301, 0)] + [("wrong time", 0, 200, late) for late in (20, 45, 70, 95)]
    jobs += [("right", start, seconds, 0) for seconds, starts in ((10, (0, 60, 120, 180, 240)), (20, (0, 60, 120, 180, 240)),
             (40, (0, 60, 120, 180, 240)), (75, (0, 75, 150, 225)), (150, (0, 150))) for start in starts]
    with Pool(5) as pool:
        rows = pool.map(case, jobs, chunksize=1)
    (HERE / "output" / "honest.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["kind"], f"{r['start']}s +{r['seconds']}s late {r['late']}", "SURE" if r["sure"] else "can't tell:", r["why"],
              *(f"{k} {r[k]:.2f}" for k in ("better", "position_error_m", "angle_error_deg", "dots_apart_median_m") if k in r))
