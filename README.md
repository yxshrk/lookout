# Lookout

**A search-and-rescue drone agent that finds missing people in aerial imagery.**

You tell it: *"Missing hiker, last seen near the trail. 10 minutes of battery."* It plans a search, scans from high up, drops lower to check anything suspicious, rejects the rocks and tarps, and reports confirmed locations with photo evidence.

> **Status: milestone 1 of 5.** The simulator, the baseline search and the scoring are done. The agent comes next. See [Roadmap](#roadmap).

![A sweep at 40 m over real drone imagery of a pine forest in the Negev desert: flight path, photo footprints, people found (green) and false alarms (magenta)](docs/real-sweep-40m.jpg)

<sub>A sweep at 40 m over real drone imagery of Mitzpe Ramon, Israel. People and decoys are painted onto the real ground so the answers are known. Imagery: "Mitzpe Ramon pines" by the Ecophysiology Group, via [OpenAerialMap](https://openaerialmap.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); resampled, with people, decoys and the mission overlay added.</sub>

## The problem

From a drone, a person is a handful of pixels. Fly low and you can see them, but one battery covers only part of the area. Fly high and you cover everything, but people shrink below what a detector can reliably pick out.

![The same person on real ground from 25, 40 and 70 m](docs/real-altitude.jpg)

A fixed sweep has to pick one altitude and live with the trade-off. The bet behind Lookout is that an agent can do better: survey high, spend battery only where something looks promising, and verify before it sends a ground team anywhere.

**[The theory behind Lookout](docs/theory.md)** explains the ideas: search theory, camera geometry, how the detector works, how it is measured, and why an agent should win.

## Baseline: a fixed back-and-forth sweep

All runs use 600 s of battery and 20 placements of people per setting.

**Real terrain**: the Mitzpe Ramon orthophoto (429 × 285 m), 45 people painted onto open ground.

| Sweep altitude | People found | False alarms / mission | Precision | Area covered | Battery used |
|---|---|---|---|---|---|
| 25 m | 28/45 (62%) | 2.75 | 0.34 | 49% | 567 s |
| 30 m | **30/45 (67%)** | 2.75 | 0.35 | 69% | 570 s |
| 40 m | 25/45 (56%) | 2.60 | 0.33 | 98% | 564 s |
| 50 m | 15/45 (33%) | 2.30 | 0.25 | 100% | 471 s |
| 70 m | 10/45 (22%) | 2.20 | 0.19 | 100% | 345 s |
| 90 m | 10/45 (22%) | 1.65 | 0.23 | 100% | 273 s |

**Synthetic terrain**: 20 generated 400 × 300 m areas with tree cover, 50 people, some partly under canopy.

| Sweep altitude | People found | False alarms / mission | Precision | Area covered | Battery used |
|---|---|---|---|---|---|
| 25 m | 14/50 (28%) | 2.85 | 0.20 | 53% | 570 s |
| 30 m | **22/50 (44%)** | 2.30 | 0.32 | 71% | 570 s |
| 40 m | 21/50 (42%) | 2.25 | 0.32 | 99% | 564 s |
| 50 m | 16/50 (32%) | 2.50 | 0.24 | 100% | 437 s |
| 70 m | 5/50 (10%) | 1.45 | 0.15 | 100% | 320 s |
| 90 m | 3/50 (6%) | 0.70 | 0.18 | 100% | 256 s |

Either way, the best sweep misses a third to over half of the people, and about two in three of its reports send a team to a rock, a tarp or nothing. Recall is higher on the real terrain only because nobody there is placed under trees. That is the bar the agent has to beat on the same battery.

**Read these numbers with care.** The detector here is a stand-in that reads the ground truth and misses small, occluded people at a set rate (see [`detect.py`](src/lookout/detect.py)). It measures how well a *search strategy* does given a detector like that. It says nothing about real detection accuracy, which comes with the trained detector in milestone 2.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/lookout demo --altitude 40 --seed 4   # one mission → runs/demo/map.png
.venv/bin/lookout bench --altitudes 25 30 40 50 70 90   # synthetic table → runs/bench/
.venv/bin/pytest
```

### Flying over real map imagery

Any drone orthomosaic works as the ground, for example an openly licensed image from [OpenAerialMap](https://openaerialmap.org). Pass the image and its metres per pixel, which OpenAerialMap lists for each image. To reproduce the real-terrain results (48 MB download):

```bash
mkdir -p data && curl -L -o data/mitzpe-ramon-pines.tif \
  https://oin-hotosm-temp.s3.amazonaws.com/5adc8cd791b5310010e0d58b/0/5adc8cd791b5310010e0d58c.tif
.venv/bin/lookout demo  --background data/mitzpe-ramon-pines.tif --background-gsd 0.01551 --altitude 40 --seed 1
.venv/bin/lookout bench --background data/mitzpe-ramon-pines.tif --background-gsd 0.01551 --altitudes 25 30 40 50 70 90
```

The imagery is real, but it has no labelled missing people. So Lookout paints people and decoys onto open ground, never on tree canopy or outside the mapped area, so the answers are still known. Real labelled people come from HERIDAL, for the detector in milestone 2. Keep the image's licence and credit its source when you publish results.

## Training the detector

The detector is RF-DETR Small, fine-tuned on [HERIDAL](https://doi.org/10.5281/zenodo.5662351) (CC BY 3.0): aerial photos of people in Mediterranean wilderness. Training is in progress, so there are no accuracy results yet.

```bash
.venv/bin/pip install -e ".[detector]"
# download heridal_keras_retinanet_voc.zip (8.3 GB) from the link above and unzip it into data/heridal/
.venv/bin/lookout crops    # leak-free split, then 512 px crops
.venv/bin/lookout train    # writes runs/detector/
.venv/bin/lookout eval runs/detector/checkpoint_best_total.pth    # validation photos; picks the score cut-off
.venv/bin/lookout eval runs/detector/checkpoint_best_total.pth --split test --threshold <from validation>
```

- **The published split leaks.** In this copy of HERIDAL, 75 of the 101 test photos are also in the training or validation lists, three of them labelled there as having nobody in them. Lookout keeps the test photos and drops all 150 look-alikes from the training side. Consecutive photos overlap too, so validation uses whole locations that are never trained on.
- **People are tiny.** A typical person is 72 pixels long in a 4000-pixel photo. Shrinking the photo to the model's input would leave 9, so training uses crops, cut at four scales to cover different flying heights.
- **Scoring uses whole photos**, so false alarms on empty ground count, and reports places the model never trained on separately.

## How the simulator works

- **Scenes.** Synthetic wilderness with trails, rocks, tree cover, person-sized decoys and people lying, sitting or standing in clothes from bright red to olive. Every scene is reproducible from its seed. A loader for real labelled aerial photos (Pascal VOC, the format HERIDAL uses) can tile several into one larger area.
- **Camera.** A fixed 640 × 480 sensor pointing straight down. Altitude sets how much ground each pixel covers. The lowest allowed altitude is where one camera pixel equals one source pixel, so the simulator never invents detail.
- **Battery.** Flying, climbing and taking photos all cost time. Safety limits are enforced in the simulator, not left to the pilot: stay inside the search area, and never spend the battery needed to fly home plus a reserve. Breaking one raises an error and changes nothing. The agent will get the same guarantees.
- **Scoring.** Reports are matched one-to-one to people within 5 m, the distance at which a ground team would see them. A second report of someone already found counts as a false alarm.

Simplifications: flat ground, no wind, no camera tilt, and take-off and landing cost only climb time.

## Roadmap

1. ~~Simulator, sweep baseline and scoring~~
2. **Detector:** fine-tune a small person detector on real aerial SAR imagery (HERIDAL), and replace the stand-in.
3. **Agent:** expose the drone as an MCP server (`fly_to`, `scan`, `inspect`, `battery_status`) and build planner, searcher and verifier agents in LangGraph, with human approval before any sighting is reported.
4. **Verification:** a local vision-language model looks at close-up photos before a sighting is reported. Compare sweep, sweep + verifier and the full agent on recall, false alarms and battery.
5. **Dashboard and demo:** live map, the agent's reasoning, and a 30-second demo.

## Layout

```
src/lookout/
  scene.py       synthetic scenes, real orthophotos, labelled-photo loader
  sim.py         drone, camera, battery and guardrails
  detect.py      detector interface and the stand-in detector
  heridal.py     leak-free HERIDAL split and training crops
  detector.py    training and running the real detector
  evaluate.py    tiling, merging and average precision
  strategies.py  sweep baseline and sighting merging
  scoring.py     matching reports to people
  mission.py     running missions and benchmarks
  render.py      drawing a mission on the map
  cli.py         lookout demo | bench | scene | crops | train | eval
tests/
```
