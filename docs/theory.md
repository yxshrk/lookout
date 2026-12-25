# The theory behind Lookout

Lookout joins three fields: **search theory** (where to spend limited effort), **computer vision** (what is in this photo) and **decision-making under uncertainty** (is it worth a closer look, and when do we tell someone). This page explains the ideas, the formulas the code uses, and what each one can't tell you.

Where something is designed but not yet measured, the text says so.

**Contents:** [1. Search](#1-search-is-a-budget-problem) · [2. Camera](#2-what-the-camera-sees) · [3. Sweep](#3-the-sweep-and-its-limit) · [4. Detector](#4-how-the-detector-works) · [5. Tiny people](#5-why-tiny-people-are-hard) · [6. Measuring](#6-measuring-honestly) · [7. Agent](#7-why-an-agent-should-beat-a-sweep) · [8. Safety](#8-why-safety-is-not-the-agents-job) · [9. Limits](#9-what-this-does-not-show) · [10. Reading](#10-further-reading)

## 1. Search is a budget problem

Search and rescue splits the chance of finding someone into two parts:

```math
P(\text{success}) = \sum_i P(\text{person in area } i) \times P(\text{detected} \mid \text{in area } i,\ \text{effort spent there})
```

Rescue teams call these the *probability of area* and the *probability of detection*. The theory goes back to Bernard Koopman's work on finding submarines in the 1940s. Its central lesson is that effort has diminishing returns, so a fixed budget should go wherever the next minute adds the most chance of success.

For Lookout the budget is one battery: 600 s, of which 30 s is always held back.

- A **sweep** treats every area as equally likely and gives each the same effort.
- An **agent** can weight areas by what reports say, such as "they are on their roof, north of the traffic island", then change its mind as news comes in.

Lookout keeps a map of how many missing people it expects in each part of the area. Reports move people between places on that map, and every photo uses up some of what is left there. To choose where to go, ordinary code scores each possible visit:

```math
\text{worth} = \frac{\sum_{\text{ground in the photos}} \text{people expected} \times (\text{chance of spotting one} - \text{chance already used up})}{\text{seconds to climb, fly there, descend and take the photos}}
```

The best visit is the one that finds the most people *per second*, not the likeliest place. A good chance far away can be worth less than a fair one next door.

### Bayesian search

Keeping such a map and changing it with every search is called **Bayesian search**. It has been used to look for lost submarines, ships and aircraft. In the search for Air France 447, Stone and his colleagues combined everything known about the crash, including the searches that had found nothing, into one map of chances. The wreck was found within about a week of searching by it.

Say a spot holds someone with chance $p$, and a photo would spot them with chance $q$ if they are there. When the photo shows nobody, Bayes' rule gives the new chance for that spot, and for any other spot that had chance $r$:

```math
p' = \frac{p\,(1 - q)}{1 - pq} \qquad\qquad r' = \frac{r}{1 - pq}
```

So the searched spot becomes less likely, and everywhere else a little more. For example, a report puts someone in a place with 70%, and one photo from 33 m shows all of it. The detector and the second look together spot 35% of people from there, so an empty photo brings the 70% down to 60%, and the other 30% up to 40%.

Lookout does this with a layer for each missing person or group. It differs from the textbook in five ways:

- **It leaves out the last step,** dividing by $1 - pq$. The map then says 46% for the searched place and 30% for the rest, which is the same proportion. For one person this never changes which visit is best. With several people, those who have been searched for come out too low: a quarter too low after one photo of their whole place, and a third after four.
- **A report's weight is set by hand:** 70% for "likely" and 40% for "possible". A full Bayesian search would work these out from how often such reports turn out to be right, and there is no data for that.
- **"Likely" is 70% only while reports name one place.** Two places that are both likely get 41% each, and 18% stays elsewhere.
- **A second photo of the same spot counts for less than an independent look would,** because whatever hid someone once will probably hide them again. Two photos count 1.25 times as much as one, where independent looks would give 1.65 times. This was measured (see below).
- **Every photo lowers its ground, even one that shows somebody.** The person seen comes off the map through the sighting instead.

### What one look is worth

That sum is only as good as the chance of spotting someone, and it has to be **measured for the detector that is flying**, on people like the ones it will meet. Lookout measured it on real people: 35 residents on the Canoas map, counted in 84 squares that were picked without looking at what the detector had found. One photo each:

| Height | Detector alone | With the second look | Computer-made people, detector alone |
|---|---|---|---|
| 33 m | 11 to **15%** | 30 to **35%** | 21% |
| 45 m | 4 to **9%** | 11 to **17%** | 18% |
| 60 m | 4 to **4%** | 13 to **15%** | 15% |

The lower number counts only what the answer key calls a person, and the higher one also counts "cannot tell". The drone plans with the bold numbers. The second look is Claude judging cut-outs of the spots the detector was half sure about.

Three things to know about this table:

- **The key was made by an AI**, Claude Fable 5.2, not by a person.
- **35 people is a small sample.** One person more or less moves a number by about three points.
- **The computer-made people are easier to spot than the real ones.** The missing people in the missions are computer-made, so mission results are kinder than reality. An earlier test with the figures as they were first drawn, beside real people in ordinary aerial photos, found the opposite. Which people, and which photos, matter a lot.

**A second photo from the same height adds little**, because some people are never spotted however often the drone looks. Of the computer-made people, 21% were spotted in one photo from 33 m, 27% in at least one of two photos from slightly different spots, and 32% in at least one of four. The search map gives repeat looks exactly that worth, so the drone soon moves on. It counts a repeat from another height in the same way, and that was never measured.

The scripts and records are in [`experiments/residents`](../experiments/residents) and [`experiments/drawn`](../experiments/drawn).

## 2. What the camera sees

The camera points straight down. From altitude $h$ with a horizontal field of view $\theta$, a photo covers a strip of ground $W$ metres wide, and each pixel covers $g$ metres (the *ground sampling distance*):

```math
W = 2h\tan\frac{\theta}{2} \qquad\qquad g = \frac{W}{\text{pixels across}} \qquad\qquad \text{person in pixels} = \frac{\text{person in metres}}{g}
```

With the simulator's standard camera (70°, 640 × 480 pixels; the Canoas missions use a sharper one, 1280 × 960):

| Altitude | Ground in one photo | Ground per pixel | Someone lying down (1.7 m) | Someone standing (0.6 m from above) |
|---|---|---|---|---|
| 25 m | 35 × 26 m | 5.5 cm | 31 px | 11 px |
| 40 m | 56 × 42 m | 8.8 cm | 19 px | 7 px |
| 50 m | 70 × 53 m | 10.9 cm | 16 px | 5 px |
| 70 m | 98 × 74 m | 15.3 cm | 11 px | 4 px |
| 90 m | 126 × 95 m | 19.7 cm | 9 px | 3 px |

![The same person on real ground from 25, 40 and 70 m](real-altitude.jpg)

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

At 25 m the battery runs out about halfway. Measured over 20 missions per altitude on each kind of ground:

| Sweep altitude | Generated ground: covered | People found | Real map: covered | People found | Reports that were real people |
|---|---|---|---|---|---|
| 25 m | 53% | 46% | 49% | 53% | 32% |
| 30 m | 71% | 52% | 69% | **76%** | 37% |
| 40 m | 99% | **76%** | 98% | 67% | 34% |
| 50 m | 100% | 50% | 100% | 62% | 42% |
| 70 m | 100% | 26% | 100% | 31% | 27% |
| 90 m | 100% | 10% | 100% | 7% | 10% |

The generated areas are 400 × 300 m with 50 people in total, some partly under trees. The real map is the Mitzpe Ramon one, 429 × 285 m, with 45 people on open ground. The last column is for the real map.

![A sweep at 40 m over real drone imagery: flight path, photo footprints, people found (green) and false alarms (magenta)](real-sweep-40m.jpg)

<sub>One such sweep. Imagery: "Mitzpe Ramon pines" by the Ecophysiology Group, via [OpenAerialMap](https://openaerialmap.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); resampled, with people, decoys and the mission overlay added.</sub>

To reproduce the table, with the map downloaded as the [README](../README.md#try-it) shows:

```bash
.venv/bin/lookout bench --altitudes 25 30 40 50 70 90
.venv/bin/lookout bench --altitudes 25 30 40 50 70 90 --background data/mitzpe-ramon/mitzpe-ramon-pines.tif --background-gsd 0.01551
```

As a rough rule, *found ≈ share covered × chance of detection*. Low flights lose on the first factor and high flights on the second, so the best sweep is a compromise in the middle. **No single altitude escapes this trade-off.** To do better, the altitude has to change during the mission, depending on what has been seen.

These numbers use a stand-in detector that knows the answers and misses small people at a set rate. The shape of the trade-off is the point. The exact percentages would differ with the trained detector.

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

**Missions are scored on the ground, not in pixels.** A report counts as a find if it is within 2 m of a missing person, so the drone's box was really on them. A second report of the same person counts as a false alarm.

**A reference point.** The paper that introduced HERIDAL reports finding 88.9% of people at 34.8% precision. It is useful context, but not a like-for-like target, because the method, the split and the matching rules may all differ from the ones here.

### Leakage

A test only means something if the model has never seen the answers. The published split of this HERIDAL copy breaks that: 75 of 101 test photos are also in the training or validation lists. A model could score well by remembering them. Lookout applies three rules:

1. Keep the test photos, and remove their 150 look-alikes from the training side.
2. Validate on whole locations that are never trained on, because consecutive photos show the same ground slightly shifted.
3. Choose the score cut-off on validation photos only. `lookout eval --split test` refuses to run without one.

**Those rules are not enough.** They remove copied photos, but a test photo can still show the same ground as another photo from a slightly different position. Matching image features between photos suggests that 49 of the 101 test photos share ground with a training photo, and 21 more with a validation photo ([script](../experiments/detector/shared_ground.py)).

| Test photos | People | Found |
|---|---|---|
| All 101 | 337 | 91% |
| **The 31 that share no ground with training or validation** | 169 | **86%** |

The 31 are the fairer guide to how the detector would do somewhere it has never been. `lookout eval` also prints a score for "new places", the 38 test photos from places it never trained on. That is still too kind, because 21 of them show ground that was used to pick the model and the cut-off.

## 7. Why an agent should beat a sweep

**A closer look is cheap, if you choose where.** Dropping from 50 m to 25 m, taking one photo and climbing back costs about $2 \times 25/3 + 2 \approx 19$ s, plus the flight there. A 50 m sweep of a generated area uses 437 s, leaving about 130 s: enough for up to six or seven closer looks. Covering the *whole* area at 25 m would take about 1,100 s, nearly two batteries. That was the plan of the first version: survey high with a low cut-off that keeps weak leads, then spend what is left on the best ones. Today's drone uses its photos from high up only to read the ground, and goes low where the search map promises most.

**What a closer look is worth.** Bayes' rule says how far to trust a lead after checking it:

```math
\underbrace{\frac{P(\text{person} \mid \text{confirmed})}{P(\text{not} \mid \text{confirmed})}}_{\text{odds after}} = \underbrace{\frac{P(\text{person})}{P(\text{not})}}_{\text{odds before}} \times \underbrace{\frac{P(\text{confirmed} \mid \text{person})}{P(\text{confirmed} \mid \text{not})}}_{\text{strength of the evidence}}
```

As an example, 34% of the 40 m sweep's reports over the real map are real people, which is odds of roughly 0.5. Suppose a close-up check confirms 90% of real people and wrongly confirms 10% of rocks. Those two rates are assumptions, not measurements. The odds become $0.5 \times 9 = 4.5$, so about **four in five** confirmed reports would be real. The price is the 10% of real people the check rejects, which is why rejected leads should be shown as "unlikely" and not deleted.

A check only helps if it brings **new** evidence. Running the same detector on the same photo would repeat the same mistake. A lower altitude or a different kind of model makes the errors less alike. Lookout uses both: it can go lower, and it sends cut-outs of half-sure spots to Claude, which has learned from very different pictures.

**How the second look does.** On the flood map, Claude called 80% of the cut-outs that show a real person a person, and about 7% of the cut-outs that show something else ([key](../experiments/judge/key.txt)). So "Claude says person" multiplies the odds by about $0.80 / 0.07 \approx 11$. That is strong evidence, but there are many more things than people. If one half-sure spot in ten is a person, the odds go from 1 to 9 up to 11 to 9, a little better than even.

**Who decides what.**

| Part | Question it answers | Idea behind it |
|---|---|---|
| Commander (the agent) | What does this report mean, and can I trust it? | Probability of area (section 1) |
| Search maths | Where is the next minute best spent? | Most finds per second (section 1) |
| High-altitude model | Could anyone be here at all? | Water, roofs, trees or dry ground |
| Low-altitude model | Is that a person? | Detection (sections 4 and 5) |
| Second look (Claude) | Is this half-sure spot a person? | New evidence, Bayes' rule |
| Rescue team | Who has been rescued? Do we send someone? | Responsibility stays with people |

A language model suits the first row because reports arrive as language: "they could see the big trees just south of them", "he wears an orange vest". It is a poor fit for arithmetic and safety, so ordinary code handles those.

The agent doesn't plan the flight at all. It works in a loop: wait for news, read it, bring the record of who is missing and where they might be up to date, and wait again. Code turns that record into the map of section 1. Meanwhile the drone keeps flying the best search it can work out by itself, so a slow or wrong answer costs some search time but never stops the mission.

**Does it hold?** The claim is that with the same battery and the same detector, reading the reports well gets the drone to more people. On fifty test missions it does. The drone got a low photo of 116 of the 172 people a report had placed with Claude Sonnet reading, and of 50 with keyword rules. On the first seven missions, a small language model got it to 5 of 19 and nobody reading to 2, against Claude's 15. Claude matched a script that knows what every report means (112 of 172), so better reading has next to nothing left to win. What is left to win is in the seeing: of the 118 missing people in a low photo, the drone found 58.

A plain sweep has not flown these missions. The full table, with ranges, is in [`experiments/benchmark`](../experiments/benchmark/score_fifty.txt).

## 8. Why safety is not the agent's job

A language model can be wrong, or talked into things. So the limits live in the drone, below anything the agent can reach. Before every action the simulator checks:

```math
\text{battery after the action} \;\geq\; \underbrace{\frac{\text{distance home}}{\text{speed}} + \frac{\text{altitude}}{\text{speed coming down}}}_{\text{getting back}} + \underbrace{30\ \text{s}}_{\text{reserve}}
```

On the Canoas map the two speeds are 15 and 6 m/s. It also enforces the altitude limits and the edge of the search area. An action that breaks a rule is refused and changes nothing. The planner can make a bad plan, but not one that strands the drone.

The agent reaches the drone only through a small set of tools on an MCP server, so there is no path around these checks. None of those tools flies the drone: the agent names people and places, and the drone works out where to go and the route, around no-fly zones where there are any. It also cannot rule a place out on its own say-so: that needs a report as its source. And it cannot call a missing person safe unless the rescue team's own records show that person as rescued in the report it cites. How this is built is in [architecture.md](architecture.md).

## 9. What this does not show

- **The world is simplified.** Flat ground, no wind, a level camera, and people who stay still.
- **Painted people are not people.** Scenes over real maps use real ground but computer-made figures. They are lit to match the map, and the detector spots them more often than real people there (section 1). Shown side by side, another AI model picked out the drawn person 70% of the time, mostly by the shadow.
- **The stand-in is not a detector.** The sweep results in section 3 measure strategy only. The mission results use the trained detector.
- **HERIDAL is one region and has gaps.** Its photos come from Mediterranean terrain, and at least one appears to contain someone unlabelled, which would count a correct detection as a false alarm. Snow, night and dense forest are untested.
- **Shrinking a photo is not the same as climbing.** It copies the loss of pixels, but not haze, motion blur or a different angle.
- **This is a research project, not rescue equipment.**

## 10. Further reading

**What the design builds on**

- **Bayesian search.** Start from a map of chances, search where it pays best, and lower the chance wherever a search finds nothing. [Stone et al.](https://arxiv.org/abs/1405.4720) describe how it found the wreck of Air France 447.
- **Search theory.** The chance of success is the chance someone is there times the chance of spotting them. This goes back to [Koopman's wartime work](https://www.informs.org/Explore/History-of-O.R.-Excellence/Documents/Bernard-O.-Koopman-Search-and-Screening-1946), and rescue teams still plan with it.
- **Fly high, then go low where unsure.** [van Essen et al.](https://arxiv.org/abs/2504.02473) do this to find objects in farm fields, and [Meera et al.](https://arxiv.org/abs/1902.10182) trade coverage against sensor quality under a time limit.
- **Reports that may be wrong.** [Wakayama and Ahmed](https://arxiv.org/abs/2110.09621) argue that people can't be treated as oracles when a robot uses what they say.
- **Language models as readers, not planners.** [Kambhampati et al.](https://arxiv.org/abs/2402.01817) argue that they can't plan alone but help inside a framework that checks them. [LMPath](https://arxiv.org/abs/2605.13782) uses them to say where a target is likely, and leaves the path to a planner.
- **Limits the model can't cross.** [Cleland-Huang et al.](https://arxiv.org/abs/2505.23576) put guardrails around language models on rescue drones.

**Sources for this page**

- B. O. Koopman, [*Search and Screening*](https://www.informs.org/Explore/History-of-O.R.-Excellence/Documents/Bernard-O.-Koopman-Search-and-Screening-1946) (1946). The origin of search theory.
- L. D. Stone, *Theory of Optimal Search* (1975). How to spend search effort well.
- L. D. Stone et al., [*Search for the Wreckage of Air France Flight AF 447*](https://arxiv.org/abs/1405.4720) (2014). Bayesian search in a real case.
- [Bayesian search theory](https://en.wikipedia.org/wiki/Bayesian_search_theory), Wikipedia. The formulas, and other searches that used it.
- N. Carion et al., *End-to-End Object Detection with Transformers* (2020). DETR and training by matching.
- X. Zhu et al., *Deformable DETR* (2020). Looking at a few chosen points, not everywhere.
- M. Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision* (2023). The backbone.
- [RF-DETR](https://github.com/roboflow/rf-detr), Roboflow. The detector Lookout fine-tunes.
- F. C. Akyon et al., [*Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*](https://arxiv.org/abs/2202.06934) (2022). Tiling for small objects.
- D. Božić-Štulić et al., [*Deep Learning Approach in Aerial Imagery for Supporting Land Search and Rescue Missions*](https://doi.org/10.1007/s11263-019-01177-1) (2019). The HERIDAL dataset.
