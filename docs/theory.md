# The theory behind Lookout

Lookout joins three fields: **search theory** (where to spend limited effort), **computer vision** (what is in this photo) and **decision-making under uncertainty** (is it worth a closer look, and when do we tell someone). This page explains the ideas, the formulas the code uses, and what each one can't tell you.

Parts marked **(planned)** are designs, not results.

**Contents:** [1. Search](#1-search-is-a-budget-problem) · [2. Camera](#2-what-the-camera-sees) · [3. Sweep](#3-the-sweep-and-its-limit) · [4. Detector](#4-how-the-detector-works) · [5. Tiny people](#5-why-tiny-people-are-hard) · [6. Measuring](#6-measuring-honestly) · [7. Agent](#7-why-an-agent-should-beat-a-sweep) · [8. Safety](#8-why-safety-is-not-the-agents-job) · [9. Limits](#9-what-this-does-not-show) · [10. Reading](#10-further-reading)

## 1. Search is a budget problem

Search and rescue splits the chance of finding someone into two parts:

```math
P(\text{success}) = \sum_i P(\text{person in area } i) \times P(\text{detected} \mid \text{in area } i,\ \text{effort spent there})
```

Rescue teams call these the *probability of area* and the *probability of detection*. The theory goes back to Bernard Koopman's work on finding submarines in the 1940s. Its central lesson is that effort has diminishing returns, so a fixed budget should go wherever the next minute adds the most chance of success.

For Lookout the budget is one battery: 600 s, of which 30 s is always held back.

- A **sweep** treats every area as equally likely and gives each the same effort.
- An **agent** can weight areas by a clue such as "last seen near the trail", then change its mind as photos come in.

## 2. What the camera sees

The camera points straight down. From altitude $h$ with a horizontal field of view $\theta$, a photo covers a strip of ground $W$ metres wide, and each pixel covers $g$ metres (the *ground sampling distance*):

```math
W = 2h\tan\frac{\theta}{2} \qquad\qquad g = \frac{W}{\text{pixels across}} \qquad\qquad \text{person in pixels} = \frac{\text{person in metres}}{g}
```

With Lookout's camera (70°, 640 × 480 pixels):

| Altitude | Ground in one photo | Ground per pixel | Someone lying down (1.7 m) | Someone standing (0.6 m from above) |
|---|---|---|---|---|
| 25 m | 35 × 26 m | 5.5 cm | 31 px | 11 px |
| 40 m | 56 × 42 m | 8.8 cm | 19 px | 7 px |
| 50 m | 70 × 53 m | 10.9 cm | 16 px | 5 px |
| 70 m | 98 × 74 m | 15.3 cm | 11 px | 4 px |
| 90 m | 126 × 95 m | 19.7 cm | 9 px | 3 px |

This is the tension in the whole project. Doubling the altitude covers **four times** the ground per photo, but leaves a person **half** as long and with **a quarter** of the pixels.

The same geometry runs backwards to place a sighting on the map. A detection at pixel $(p_x, p_y)$ in a photo centred on $(x_c, y_c)$ is at:

```math
x = x_c + \left(p_x - \tfrac{640}{2}\right) g \qquad\qquad y = y_c + \left(p_y - \tfrac{480}{2}\right) g
```

This is exact only for flat ground and a level camera. A real drone also needs its tilt, heading and a terrain model.

## 3. The sweep, and its limit

The baseline flies back and forth in rows, like mowing a lawn. Photos overlap by a fraction $o$ (20%) so nobody is lost in a gap. Covering a span $S$ with photos of size $F$ takes

```math
n = \left\lceil \frac{S - F}{F(1-o)} \right\rceil + 1
```

photos in each direction. For a 400 × 300 m area that is 49 photos from 50 m but 225 from 25 m. Battery goes on flying, climbing and hovering for each photo:

```math
\text{cost} = \frac{\text{distance}}{10\ \text{m/s}} + \frac{\text{climb}}{3\ \text{m/s}} + 2\ \text{s} \times \text{photos}
```

At 25 m the battery runs out about halfway. Measured over 20 synthetic areas:

| Sweep altitude | Area covered | People found |
|---|---|---|
| 25 m | 53% | 28% |
| 30 m | 71% | **44%** |
| 40 m | 99% | 42% |
| 50 m | 100% | 32% |
| 70 m | 100% | 10% |

As a rough rule, *found ≈ share covered × chance of detection*. Low flights lose on the first factor and high flights on the second, so the best sweep is a compromise in the middle. **No single altitude escapes this trade-off.** To do better, the altitude has to change during the mission, depending on what has been seen.

These numbers use a stand-in detector that knows the answers and misses small people at a set rate. The shape of the trade-off is the point. The exact percentages will change with the trained detector.

## 4. How the detector works

Lookout fine-tunes **RF-DETR Small**, a 32-million-parameter *detection transformer*. A 512 × 512 image goes through two stages:

1. **Backbone: pixels to features.** A vision transformer (DINOv2) splits the image into 16 × 16 pixel patches and turns each into a vector. Attention lets patches exchange information, so one that looks like "blue smudge" can become "blue smudge lying on a trail". DINOv2 learned general visual features from a very large set of unlabelled images.
2. **Decoder: features to answers.** A fixed set of 300 *queries* each look for one object. Each query attends to a few chosen points in the features, then outputs a box and a confidence score.

### Training by matching

There are 300 predictions but perhaps two people, so training must decide which prediction answers for which person. DETR models solve this as an assignment problem. They find the one-to-one pairing $\hat\sigma$ of predictions to people with the lowest total cost, then score the paired predictions with

```math
\mathcal{L} = \lambda_{cls}\,\mathcal{L}_{cls} + \lambda_{1}\,\lVert b - \hat b \rVert_1 + \lambda_{giou}\,\mathcal{L}_{GIoU}
```

- $\mathcal{L}_{cls}$ teaches confidence: high for matched queries, near zero for the rest.
- $\lVert b - \hat b \rVert_1$ is the raw error in the box's position and size.
- $\mathcal{L}_{GIoU}$ measures overlap. It still gives a useful signal when the boxes don't touch at all.

Because the pairing is one-to-one, a second box on the same person is penalised. The model learns not to repeat itself, so it needs no clean-up step within an image. Lookout still needs one *between* tiles (section 5).

### Why fine-tuning works on a laptop

The model has already been trained on COCO, a large set of everyday photos that includes many people. Fine-tuning keeps that knowledge and nudges the weights towards "tiny, seen from above, against rock and scrub". Three choices keep the nudging gentle:

- The **learning rate** warms up, then falls along a cosine curve: early steps explore, late steps settle.
- **Gradient accumulation** adds up eight batches of 2 crops before each update. That behaves like a batch of 16 in the memory of 2.
- A **moving average** of recent weights is kept alongside the latest ones, because it is usually steadier. Whichever scores better on the validation crops is saved.

## 5. Why tiny people are hard

A typical person in HERIDAL is 72 pixels long in a 4000-pixel-wide photo. Shrinking the photo to 512 pixels would leave 9 pixels, smaller than a single 16-pixel patch. The evidence is gone before the model starts.

**Tiling** avoids the shrinking. The photo is cut into 512-pixel tiles at full resolution, and the model runs on each. Tiles overlap by 128 pixels, so someone cut by one tile's edge is usually whole in the next.

Overlap creates duplicates, which are merged by *non-maximum suppression*: keep the best box, drop those that overlap it heavily, repeat. A plain version has a flaw here. Half a person at a tile edge can outscore the whole person next door, and win. Lookout therefore ranks boxes cut by a tile edge behind whole ones.

**Training at several scales.** A climbing drone makes people smaller, so one zoom level isn't enough. The training crops are cut from each photo at 1×, 2×, 4× and 8× reduction, where a typical person is 72, 36, 18 and 9 pixels long. That stands in for a range of altitudes, and shows how far detection holds up as people shrink.

## 6. Measuring honestly

**When is a detection correct?** Overlap is measured by *intersection over union*:

```math
\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}
```

A box counts as a hit if its IoU with a person nobody else has claimed is at least 0.5. Then:

```math
\text{recall} = \frac{\text{people found}}{\text{all people}} \qquad\qquad \text{precision} = \frac{\text{correct reports}}{\text{all reports}}
```

In a rescue the two errors are not equal. A miss may cost a life. A false alarm costs a team's time, and after enough of them, its trust.

**Average precision (AP50).** Lowering the score cut-off finds more people and raises more false alarms. AP50 is the area under the precision–recall curve across every cut-off, so it judges the detector without choosing one. Lookout also reports recall and false alarms per photo at one chosen cut-off, because that is how a detector is actually used.

**Missions are scored on the ground, not in pixels.** A report counts if it is within 5 m of a person, close enough for a team to see them. A second report of the same person counts as a false alarm.

**A reference point.** The paper that introduced HERIDAL reports finding 88.9% of people at 34.8% precision. It is useful context, but not a like-for-like target, because the method, the split and the matching rules may all differ from the ones here.

### Leakage

A test only means something if the model has never seen the answers. The published split of this HERIDAL copy breaks that: 75 of 101 test photos are also in the training or validation lists. A model could score well by remembering them. Lookout applies three rules:

1. Keep the test photos, and remove their 150 look-alikes from the training side.
2. Validate on whole locations that are never trained on, because consecutive photos show the same ground slightly shifted.
3. Choose the score cut-off on validation photos only. `lookout eval --split test` refuses to run without one.

Other photos from some test locations are still in the training set, so test results are also reported separately for new places. That is the fairer guide to how the detector would do somewhere it has never been.

## 7. Why an agent should beat a sweep

*(planned)*

**A closer look is cheap, if you choose where.** Dropping from 50 m to 25 m, taking one photo and climbing back costs about $2 \times 25/3 + 2 \approx 19$ s, plus the flight there. A 50 m sweep of a synthetic area uses 437 s, leaving about 130 s: enough for up to six or seven closer looks. Covering the *whole* area at 25 m would take about 1,100 s, nearly two batteries. So the plan is to survey high with a low cut-off that keeps weak leads, then spend what is left on the best ones.

**What a closer look is worth.** Bayes' rule says how far to trust a lead after checking it:

```math
\underbrace{\frac{P(\text{person} \mid \text{confirmed})}{P(\text{not} \mid \text{confirmed})}}_{\text{odds after}} = \underbrace{\frac{P(\text{person})}{P(\text{not})}}_{\text{odds before}} \times \underbrace{\frac{P(\text{confirmed} \mid \text{person})}{P(\text{confirmed} \mid \text{not})}}_{\text{strength of the evidence}}
```

As an example, about one in three of the sweep's reports is a real person, which is odds of roughly 0.47. Suppose a close-up check confirms 90% of real people and wrongly confirms 10% of rocks. Those two rates are assumptions, not measurements. The odds become $0.47 \times 9 \approx 4.2$, so about **four in five** confirmed reports would be real. The price is the 10% of real people the check rejects, which is why rejected leads should be shown as "unlikely" and not deleted.

The second look only helps if it brings **new** evidence. Running the same detector on the same photo would repeat the same mistake. A lower altitude and a different kind of model make the errors less alike.

**Three roles, and a person.**

| Role | Question it answers | Idea behind it |
|---|---|---|
| Planner | Where is the next minute best spent? | Probability of area (section 1) |
| Searcher | What is down there? | Detection (sections 4 and 5) |
| Verifier | Is this lead real? | New evidence, Bayes' rule |
| Human | Do we send a team? | Responsibility stays with a person |

A language model suits the planner because clues arrive as language: "she was heading for the lake", "he's wearing red". It is a poor fit for arithmetic and safety, so ordinary code handles those.

**The claim to test:** on the same battery, with the same detector, the agent finds more people with fewer false alarms than the *best* sweep, not an average one. Comparing the sweep, the sweep plus verifier, and the full agent will show which part earns its place. If the agent doesn't win, that is the result.

## 8. Why safety is not the agent's job

A language model can be wrong, or talked into things. So the limits live in the drone, below anything that gives it orders. Before every action the simulator checks:

```math
\text{battery after the action} \;\geq\; \underbrace{\frac{\text{distance home}}{10} + \frac{\text{altitude}}{3}}_{\text{getting back}} + \underbrace{30\ \text{s}}_{\text{reserve}}
```

It also enforces the altitude limits and the edge of the search area. An action that breaks a rule is refused and changes nothing. The planner can make a bad plan, but not one that strands the drone.

The agent will reach the drone only through a small set of tools on an MCP server *(planned)*, so there is no path around these checks.

## 9. What this does not show

- **The world is simplified.** Flat ground, no wind, a level camera, and people who stay still.
- **Painted people are not people.** Scenes over real maps use real ground but drawn figures. They test the search strategy, not the detector's eyesight.
- **The stand-in is not a detector.** Every sweep result so far measures strategy only.
- **HERIDAL is one region and has gaps.** Its photos come from Mediterranean terrain, and at least one appears to contain someone unlabelled, which would count a correct detection as a false alarm. Snow, night and dense forest are untested.
- **Shrinking a photo is not the same as climbing.** It copies the loss of pixels, but not haze, motion blur or a different angle.
- **This is a research project, not rescue equipment.**

## 10. Further reading

- B. O. Koopman, [*Search and Screening*](https://www.informs.org/Explore/History-of-O.R.-Excellence/Documents/Bernard-O.-Koopman-Search-and-Screening-1946) (1946). The origin of search theory.
- L. D. Stone, *Theory of Optimal Search* (1975). How to spend search effort well.
- N. Carion et al., *End-to-End Object Detection with Transformers* (2020). DETR and training by matching.
- X. Zhu et al., *Deformable DETR* (2020). Looking at a few chosen points, not everywhere.
- M. Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision* (2023). The backbone.
- [RF-DETR](https://github.com/roboflow/rf-detr), Roboflow. The detector Lookout fine-tunes.
- F. C. Akyon et al., [*Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*](https://arxiv.org/abs/2202.06934) (2022). Tiling for small objects.
- D. Božić-Štulić et al., [*Deep Learning Approach in Aerial Imagery for Supporting Land Search and Rescue Missions*](https://doi.org/10.1007/s11263-019-01177-1) (2019). The HERIDAL dataset.
