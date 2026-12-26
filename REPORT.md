# Two Dots, One Person

**Result.** From five minutes of ordinary video, the tool works out where the second camera is and which way it points. When both cameras see the same person, the two dots land 0.19 m apart (typical person). 9 out of 10 are within 0.45 m.

## The data, and why it is a fair test
MEVA (mevadata.org, CC BY 4.0): two cameras in a real sports hall, about 21 m apart and looking across each other at 89 degrees. People play, stand, sit and hide each other. Nobody was asked to walk for the cameras. The true positions are published, and only `check.py` reads them.

One problem with the published positions: they make the 12 foot (3.66 m) lane and centre circle on the court about 4.0 m wide. I took the court markings as right and scaled the published distances down by 9%.

## How it works
1. Find people in both videos (D-FINE-X), once per second.
2. People are about equally tall. That gives each camera its own height and tilt, and a floor map.
3. Try many ways of laying one map over the other. The right one makes people line up at every moment.
4. Match the same people and adjust both cameras together.
5. Solve again on two separate halves of the video. If they disagree, or a second position fits almost as well, say "I can't tell".

## How wrong it is
| | Tool | Truth |
|---|---|---|
| Two dots of one person | 0.19 m apart | 0.36 m with the true positions |
| Direction of camera 2 | 0.26 degrees off | |
| Distance between the cameras | 19.7 m | 21.3 m |
| Place of camera 2 | 1.6 m off | |

The dots beat the true positions because the tool fits them directly. The place of the camera is weaker: the map comes out 7% too small, because the only ruler is an assumed average height of 1.72 m. One measured distance in the hall would fix this.

## How much video it needs
| Length | Said "sure" | Camera 2 off by, when sure |
|---|---|---|
| 10 s | 1 of 5 | 1.7 m |
| 20 s | 3 of 5 | 1.9 to 2.3 m |
| 40 s | 4 of 5 | 1.3 to 2.4 m |
| 75 s | 4 of 4 | 1.1 to 2.0 m |
| 150 s | 2 of 2 | 1.8 to 1.9 m |

Use at least 75 seconds with about 15 people on the floor. Fewer people will need longer.

## When it says "I can't tell"
It refused the empty hall, and all 4 tests where the second video was shifted by 20 to 95 seconds, so the people did not match.

## Where it fails
- The size of the map depends on average height. A hall full of children would come out too large.
- "Sure" means the dots line up. It does not mean the camera's place is right to the centimetre.
- It needs a flat floor, videos in step, and known lens details.
- I improved the method while looking at the errors on this one recording. It has not been tested in a second hall.
