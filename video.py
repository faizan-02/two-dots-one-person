"""Draw the demo video: both cameras, and the floor map before and after.

python video.py --output output/two-dots.mp4          (--picture 20 saves one picture instead)
"""
import argparse
import json
import multiprocessing
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import follow
import two_dots
from looks import looks
from geometry import bend, lens, straighten
from people import find

HERE = Path(__file__).resolve().parent
START, END, FPS = 150, 210, 30
CLIP = {"a": "footage/hall-03-12-G299.avi", "b": "footage/hall-03-12-G330.avi"}
EMPTY = {"a": "footage/hall-03-05-G299.avi", "b": "footage/hall-03-05-G330.avi"}
LENS = {"a": lens(next((HERE / "cameras").glob("*G299.krtd"))), "b": lens(next((HERE / "cameras").glob("*G330.krtd")))}
PANEL, INK, SOFT, LINE = (11, 16, 27), (240, 244, 250), (150, 163, 184), (36, 48, 72)
ONE, TWO, BAD, GOOD = (46, 196, 255), (255, 176, 58), (255, 104, 104), (72, 219, 151)
COLOURS = [(46, 196, 255), (255, 159, 67), (72, 219, 151), (255, 107, 129), (165, 137, 255), (255, 214, 72), (120, 224, 233), (255, 140, 214),
           (150, 230, 90), (255, 128, 80), (110, 160, 255), (230, 230, 230)]
# "Before": camera 2 is turned and moved away from where it really is. Made up for the demo; the footage has no real mix-up
KNOCK = {"turn": np.radians(7), "x": 2.6, "y": -2.2}
# Stands close to the camera, always blurred as a whole
STANDS = {"a": [[(180, 1079), (0, 1079), (0, 1000), (420, 1000), (960, 1079)], [(1600, 1079), (1840, 900), (1919, 800), (1919, 1079)]],
          "b": [[(0, 500), (330, 560), (360, 640), (700, 900), (900, 1079), (0, 1079)]]}


@lru_cache
def font(size, bold=False):
    for name in (("seguisb.ttf" if bold else "segoeui.ttf"), ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def knocked(numbers):
    wrong = np.array(numbers, float)
    wrong[6] += KNOCK["turn"]
    wrong[7] += KNOCK["x"]
    wrong[8] += KNOCK["y"]
    return wrong


class FloorMap:
    """The floor from above. Both cameras stand on the left, one below and one above."""
    M, LEFT, SIZE = 21.0, 1.6, (540, 372)

    def __init__(self, numbers):
        a, b = two_dots.cameras(numbers)
        up = (b.centre - a.centre)[:2]
        self.middle, self.up = (a.centre + b.centre)[:2] / 2, up / np.linalg.norm(up)
        self.right = np.array([self.up[1], -self.up[0]])
        if a.R.T[:2, 2] @ self.right < 0:  # both cameras look to the right on the map
            self.right = -self.right

    def place(self, spots):
        d = np.asarray(spots, float).reshape(-1, 2) - self.middle
        return np.c_[(d @ self.right - self.LEFT) * self.M, self.SIZE[1] / 2 - (d @ self.up) * self.M]

    def picture(self, side, camera, frame):
        """The empty floor as one camera sees it, seen from above."""
        w, h = self.SIZE
        x, y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        spots = self.middle + (x.ravel() / self.M + self.LEFT)[:, None] * self.right + ((h / 2 - y.ravel()) / self.M)[:, None] * self.up
        points = np.c_[spots, np.zeros(len(spots))]
        ahead = ((points - camera.centre) @ camera.R.T)[:, 2] > 0.5
        straight = camera.see(points)
        ok = ahead & (np.abs(straight[:, 0]) < 0.95) & (np.abs(straight[:, 1]) < 0.6)
        pixels = np.full((len(spots), 2), -1e4, np.float32)
        pixels[ok] = bend(straight[ok], LENS[side])
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.array(follow.FLOOR[side])], 255)
        grid = pixels.reshape(h, w, 2)
        colour = cv2.remap(frame, grid[..., 0], grid[..., 1], cv2.INTER_AREA, borderValue=0)
        inside = cv2.remap(mask, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderValue=0) / 255.0
        far = np.linalg.norm(spots - camera.centre[:2], axis=1).reshape(h, w)
        return colour.astype(float), inside * 1 / far ** 2


def floor_picture(map_, cameras):
    total, weight = 0, 0
    for side, camera in zip("ab", cameras):
        video = cv2.VideoCapture(str(HERE / EMPTY[side]))
        video.set(cv2.CAP_PROP_POS_FRAMES, 300)
        frame = video.read()[1]
        colour, w = map_.picture(side, camera, frame)
        w = np.sqrt(w)  # share the floor fairly evenly, so a mismatch shows as double lines
        total, weight = total + colour * w[..., None], weight + w
    seen = weight > 1e-4
    seen[:, -42:] = False  # beyond the end of the court
    out = np.where(seen[..., None], total / np.maximum(weight, 1e-9)[..., None], 0) * 0.62
    out[~seen] = np.array(PANEL[::-1]) * 1.5
    return Image.fromarray(out.astype(np.uint8)[:, :, ::-1])


def hide_head(frame, box, share=0.34):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    bottom = y1 + np.clip(0.75 * w, 0.2 * h, (0.85 if w > 0.75 * h else 0.45) * h)
    x1, y1, x2, y2 = int(max(0, x1 - 0.05 * w)), int(max(0, y1 - 0.06 * h)), int(min(frame.shape[1], x2 + 0.05 * w)), int(min(frame.shape[0], bottom))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    part = frame[y1:y2, x1:x2]
    strength = max(4, (y2 - y1) / 4)
    small = cv2.resize(part, (max(2, round((x2 - x1) * 2 / strength)), max(2, round((y2 - y1) * 2 / strength))), interpolation=cv2.INTER_AREA)
    blurred = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2), (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
    mask = np.zeros(part.shape[:2], np.float32)
    cv2.ellipse(mask, ((x2 - x1) // 2, (y2 - y1) // 2), ((x2 - x1) // 2 + 1, (y2 - y1) // 2 + 1), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 2)[..., None]
    frame[y1:y2, x1:x2] = (mask * blurred + (1 - mask) * part).astype(np.uint8)


def at(rows, time, longest=1.05):
    """A box or a spot at any moment, filled in between two sightings."""
    times = [r[0] for r in rows]
    i = int(np.searchsorted(times, time, side="right"))
    if i == 0:
        return None
    if i == len(rows):
        return np.asarray(rows[-1][1]) if time - times[-1] < 0.21 else None
    if times[i] - times[i - 1] > longest:
        return None
    share = (time - times[i - 1]) / (times[i] - times[i - 1])
    return (1 - share) * np.asarray(rows[i - 1][1]) + share * np.asarray(rows[i][1])


def smooth(path, width=0.45):
    t = np.array([p[0] for p in path])
    xy = np.array([p[1:3] for p in path])
    weights = np.exp(-0.5 * ((t[:, None] - t[None]) / width) ** 2)
    return [(a, b) for a, b in zip(t, weights @ xy / weights.sum(1, keepdims=True))]


@lru_cache
def prepared():
    """Everything that does not change from picture to picture."""
    numbers = np.array(json.loads((HERE / "output" / "check.json").read_text())["numbers"])
    now, wrong = two_dots.cameras(numbers), two_dots.cameras(knocked(numbers))
    found = {s: find(HERE / CLIP[s], 5, START, END) for s in "ab"}
    seen = {}
    for s, camera in zip("ab", now):
        wanted = [follow.on_court(boxes, s, camera, LENS[s]) for _, boxes, *_ in found[s]]
        seen[s] = follow.spots(found[s], s, camera, LENS[s], looks(HERE / CLIP[s], found[s], wanted, 5, START, END))

    def tall_enough(rows):
        tall = [two_dots.heights(c, *(straighten(np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, y]], LENS[s]) for y in (3, 1)))
                for s, c in zip("ab", now) if rows[s] for b in [np.array([r[1] for r in rows[s]])]]
        return np.nanmedian(np.concatenate(tall)) > 1.45

    people = follow.whole_minute(follow.follow(seen["a"], seen["b"]), tall_enough)
    people = sorted(people, key=lambda p: p.first)
    for n, p in enumerate(people, 1):
        p.number, p.smooth = n, smooth(p.path)
        # where camera 2 would put them with its wrong position: the same direction, laid over the map wrongly
        c, s = np.cos(KNOCK["turn"]), np.sin(KNOCK["turn"])
        away = np.array([[c, -s], [s, c]])
        p.dots = {"a": [(s[0], s[2]) for s in p.boxes["a"]], "b": [(s[0], s[2]) for s in p.boxes["b"]]}
        p.wrong = [(t, wrong[1].centre[:2] + away @ (spot - now[1].centre[:2])) for t, spot in p.dots["b"]]
    map_ = FloorMap(numbers)
    return numbers, now, wrong, found, people, map_, floor_picture(map_, wrong), floor_picture(map_, now)


def apart(people, time):
    """Metres between the two dots of everyone both cameras see now: with the wrong position, and corrected."""
    rows = []
    for p in people:
        a, b, w = at(p.dots["a"], time, 0.45), at(p.dots["b"], time, 0.45), at(p.wrong, time, 0.45)
        if a is not None and b is not None:
            rows.append((np.linalg.norm(a - w), np.linalg.norm(a - b)))
    return np.array(rows).reshape(-1, 2)


class View:
    def __init__(self, side, found):
        self.side, self.video, self.next = side, cv2.VideoCapture(str(HERE / CLIP[side])), None
        self.found, self.times = found, np.array([f[0] for f in found])

    def draw(self, time, people):
        want = round(time * 30)
        if self.next is None or want < self.next or want > self.next + 60:
            self.video.set(cv2.CAP_PROP_POS_FRAMES, want)
            self.next = want
        while self.next < want:
            self.video.grab()
            self.next += 1
        frame = self.video.read()[1]
        self.next += 1
        for line in STANDS[self.side]:
            mask = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.array(line)], 255)
            soft = cv2.resize(cv2.GaussianBlur(cv2.resize(frame, None, fx=0.125, fy=0.125), (0, 0), 4), frame.shape[1::-1])
            frame[mask > 0] = soft[mask > 0]
        i = int(np.searchsorted(self.times, time))
        heads = [b for j in range(max(0, i - 2), min(len(self.found), i + 2)) for b in self.found[j][1]]
        heads += [b for p in people if (b := at(p.boxes_only[self.side], time, 3)) is not None]
        for box in heads:
            hide_head(frame, box)
        frame = cv2.resize(frame, (800, 450), interpolation=cv2.INTER_AREA)
        picture = Image.fromarray(frame[:, :, ::-1])
        pen = ImageDraw.Draw(picture, "RGBA")
        k = 800 / 1920
        here = [(p, b * k) for p in people if (b := at(p.boxes_only[self.side], time)) is not None]
        here.sort(key=lambda r: r[1][3])
        for p, (x1, y1, x2, y2) in here:
            colour = COLOURS[(p.number - 1) % len(COLOURS)]
            pen.rectangle((x1, y1, x2, y2), outline=(*colour, 255), width=2)
        for p, (x1, y1, x2, y2) in here:
            colour, text = COLOURS[(p.number - 1) % len(COLOURS)], str(p.number)
            w = pen.textlength(text, font=font(13, True)) + 8
            pen.rounded_rectangle((x1, y1 - 17, x1 + w, y1 - 1), 3, fill=(*colour, 255))
            pen.text((x1 + w / 2, y1 - 9), text, font=font(13, True), fill=PANEL, anchor="mm")
        title = f"Camera {'1' if self.side == 'a' else '2'}"
        colour = ONE if self.side == "a" else TWO
        pen.rounded_rectangle((12, 12, 40 + pen.textlength(title, font=font(17, True)), 42), 7, fill=(*PANEL, 225))
        pen.ellipse((20, 22, 30, 32), fill=colour)
        pen.text((36, 27), title, font=font(16, True), fill=INK, anchor="lm")
        return picture


def draw_map(background, map_, people, time, wrong):
    picture = background.copy()
    pen = ImageDraw.Draw(picture, "RGBA")
    for p in people:
        a, b = at(p.dots["a"], time, 0.45), at(p.wrong if wrong else p.dots["b"], time, 0.45)
        pa, pb = (None if v is None else map_.place(v)[0] for v in (a, b))
        if wrong:
            if pa is not None and pb is not None:
                pen.line((*pa, *pb), fill=(*BAD, 230), width=2)
            for spot, colour in ((pa, ONE), (pb, TWO)):
                if spot is not None:
                    pen.ellipse((spot[0] - 6, spot[1] - 6, spot[0] + 6, spot[1] + 6), fill=colour, outline=PANEL)
        else:
            spot = at(p.smooth, time)
            if spot is None:
                continue
            trail = [map_.place(s)[0] for t, s in p.smooth if time - 2.5 < t <= time]
            colour = COLOURS[(p.number - 1) % len(COLOURS)]
            if len(trail) > 1:
                pen.line([tuple(t) for t in trail], fill=(*colour, 150), width=2, joint="curve")
            x, y = map_.place(spot)[0]
            pen.ellipse((x - 10, y - 10, x + 10, y + 10), fill=(*colour, 255), outline=PANEL, width=1)
            pen.text((x, y), str(p.number), font=font(12, True), fill=PANEL, anchor="mm")
    return picture


def page(views, time):
    numbers, now, wrong, found, people, map_, before, after = prepared()
    picture = Image.new("RGB", (1600, 900), PANEL)
    alive = [p for p in people if p.first - 3 <= time <= p.last + 3]
    picture.paste(views[0].draw(time, alive), (0, 0))
    picture.paste(views[1].draw(time, alive), (800, 0))
    pen = ImageDraw.Draw(picture)
    for x, background, bad, title in ((20, before, True, "Before: camera 2's old position is wrong"), (580, after, False, "After: one dot per person")):
        pen.text((x, 463), title, font=font(18, True), fill=BAD if bad else GOOD)
        picture.paste(draw_map(background, map_, alive, time, bad), (x, 494))
    recent = np.concatenate([apart(alive, t) for t in np.arange(max(START, time - 2), time + 0.01, 0.2)])
    gap = np.median(recent, 0) if len(recent) else (np.nan, np.nan)
    x = 1146
    pen.text((x, 463), "Two dots, one person", font=font(24, True), fill=INK)
    pen.text((x, 506), "Metres between the two dots", font=font(16), fill=SOFT)
    for i, (value, colour, name) in enumerate(((gap[0], BAD, "before"), (gap[1], GOOD, "after"))):
        pen.text((x + i * 200, 526), "-" if np.isnan(value) else f"{value:.1f} m", font=font(54, True), fill=colour)
        pen.text((x + i * 200, 594), name, font=font(16), fill=SOFT)
    both = sum(at(p.boxes_only["a"], time) is not None or at(p.boxes_only["b"], time) is not None for p in alive)
    pen.text((x, 632), f"People on the floor now: {both}", font=font(18, True), fill=INK)
    text = ["The tool works out where camera 2 is by watching", "people walk. Nothing is measured in the hall.", "The same person gets the same number in both.", "",
            "The wrong \"before\" position was made up for this demo.", "Made after recording, not live. Heads are blurred.", "Footage: MEVA dataset, mevadata.org, CC BY 4.0,", "edited: boxes, maps and blur added."]
    y = 666
    for i, line in enumerate(text):
        pen.text((x, y), line, font=font(16 if i < 3 else 14), fill=INK if i < 3 else SOFT)
        y += 24 if i < 3 else (10 if not line else 21)
    pen.text((20, 874), "The floor picture is both cameras laid over each other: when the position is wrong, the lines show double.", font=font(14), fill=SOFT)
    return picture


def ready():
    people = prepared()[4]
    for p in people:
        p.boxes_only = {s: [(r[0], r[1]) for r in p.boxes[s]] for s in "ab"}
    return [View(s, prepared()[3][s]) for s in "ab"]


def render(job):
    first, last, output = job
    cv2.setNumThreads(1)
    views = ready()
    writer = imageio_ffmpeg.write_frames(output, (1600, 900), fps=FPS, codec="libx264", quality=None, macro_block_size=2,
                                         output_params=["-crf", "21", "-preset", "medium", "-threads", "2"])
    writer.send(None)
    for number in range(first, last):
        writer.send(np.asarray(page(views, START + number / FPS)).tobytes())
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--picture", type=float, nargs="*")
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.picture:
        views = ready()
        for t in args.picture:
            page(views, START + t).save(args.output.with_name(f"{args.output.stem}-{t:g}{args.output.suffix}") if len(args.picture) > 1 else args.output, quality=90)
        return
    edges = np.linspace(0, (END - START) * FPS, args.parts + 1).astype(int)
    names = [str(args.output.with_suffix(f".part{i}.mp4")) for i in range(args.parts)]
    with multiprocessing.Pool(args.parts) as pool:
        pool.map(render, [(int(a), int(b), n) for a, b, n in zip(edges, edges[1:], names)], chunksize=1)
    listing = args.output.with_suffix(".txt")
    listing.write_text("".join(f"file '{Path(n).name}'\n" for n in names))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-i", str(listing), "-c", "copy",
                    "-movflags", "+faststart", str(args.output)], check=True)
    for n in [*names, listing]:
        Path(n).unlink()
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
