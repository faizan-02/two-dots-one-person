# Two Dots, One Person

Two cameras see the same floor. One was moved, and now each person shows as two dots on the map. This tool watches both videos and works out where the second camera is.

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python two_dots.py --a a.avi --b b.avi --lens-a a.krtd --lens-b b.krtd --output answer.json

It prints the answer, or "I can't tell" and why. Finding people takes about 3 seconds per picture on a laptop without a graphics card, so 5 minutes of video takes about half an hour for both cameras. The people found are kept, so a second run takes under a minute.

## Run it on the footage we used

Video of the result: https://two-dots-one-person.vercel.app. The write-up is in [REPORT.md](REPORT.md).

![Floor map before and after](page/floor-map.png)

Three things are too big for this repo. Download them (the first is needed for any video):

1. The people finder, 251 MB, saved as `models/dfine_x.onnx`:
   https://huggingface.co/onnx-community/dfine_x_obj2coco-ONNX/resolve/main/onnx/model.onnx
2. The busy hall, saved as `footage/hall-03-12-G299.avi` and `footage/hall-03-12-G330.avi`:
   https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-12/10/2018-03-12.10-10-00.10-15-00.school.G299.r13.avi
   https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-12/10/2018-03-12.10-10-00.10-15-00.school.G330.r13.avi
3. The empty hall, saved as `footage/hall-03-05-G299.avi` and `footage/hall-03-05-G330.avi`:
   https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-05/10/2018-03-05.10-05-00.10-10-00.school.G299.r13.avi
   https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-05/10/2018-03-05.10-05-00.10-09-59.school.G330.r13.avi

The lens details are in `cameras`. Then:

    .venv\Scripts\python two_dots.py --a footage/hall-03-12-G299.avi --b footage/hall-03-12-G330.avi --lens-a cameras/2018-03-15.08-34-31.08-35-00.school.G299.krtd --lens-b cameras/2018-03-16.08-31-36.08-35-00.school.G330.krtd --output output/hall.json
    .venv\Scripts\python check.py
    .venv\Scripts\python video.py --output output/two-dots.mp4

The tests need no downloads: `.venv\Scripts\python -m pytest`. Everything was made and tested on Windows with Python 3.11.

## Files

| File | What it does |
|---|---|
| `two_dots.py` | the command |
| `people.py` | finds people |
| `geometry.py` | camera maths |
| `check.py` | compares the answer with the true positions |
| `honest.py` | how much video it needs, and when it refuses |
| `follow.py`, `looks.py`, `video.py` | one number per person in both cameras, and the demo video |
| `test_two_dots.py` | tests with made-up walkers |

`models/osnet_x1_0_msmt17.onnx` is used for the demo video only. The floor outline and the heads to blur are set for this hall.

Credits: footage from the MEVA dataset (mevadata.org, CC BY 4.0). People finder: D-FINE (Apache 2.0). Fingerprints: OSNet from Torchreid (MIT), trained on MSMT17, which is for research use.
