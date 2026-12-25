# How Lookout was built

Lookout was built between 18 and 25 December 2026, in six stages. This page says what each stage was for, what it
showed, and what changed because of it. The [README](../README.md) has the results, [architecture.md](architecture.md)
the system as it is now, and the [design log](design-log.md) every test in full.

**The short version**

- **Reading the reports decides where the drone looks. The detector decides who is found.** The agent's reading was as
  good as the test missions could show. Of their 26 missing people, 11 were found, 5 were photographed and missed, and
  10 never got into a low photo, 6 of them because no report said where they were.
- **The biggest faults were between the parts, not inside them.** Two trained models and a language model were working,
  and the drone still searched badly, because of what they told each other.
- **Several numbers fell when they were checked properly.** The detector's 91% became 86%. The share of people one low
  photo shows went from an assumed 98% to a measured 15%.

| Stage | Question | What came out |
|---|---|---|
| 1. Simulator | How well does a plain back-and-forth search do? | No single height works: low runs out of battery, high misses people |
| 2. Data and fine-tuning | Can a small model spot people from a drone? | 70% to 86% in countryside photos, 28% to 43% in cities |
| 3. First agent | Does a language model help? | Not until the flow around it was redesigned |
| 4. Second look | Can the detector's half-sure spots be used? | Yes: from 33 m, two to three times as many real people in one photo |
| 5. Test people | Do the computer-made people stand for real ones? | Not quite, so the search is planned with rates from real people |
| 6. Benchmark | Which commander gets the drone to more people? | Claude, level with a script that knows the answers |

A dagger (†) marks numbers from working files that are not in this repository. The others can be checked in
[`experiments/`](../experiments/README.md) or run from the code.

## 1. A simulator and a baseline

The first version was a drone with 600 seconds of battery, a camera, and a fixed back-and-forth search over a small
area. Its detector was a stand-in that knew where the people were and missed small ones at a set rate.

On a real map, the search found 76% of people from 30 m, and fewer from the other five heights tried
([table](theory.md#3-the-sweep-and-its-limit)). Lower down the battery ran out halfway. Higher up, people became too
small to see.

**What it changed:** the height had to vary during a flight, and something had to decide where going low was worth it.
The map then grew to a whole flooded neighbourhood in Canoas, where a drone can photograph about 3% of the ground from
low down. At that size, where to look matters more than how to fly.

## 2. Data and fine-tuning

### The data

| Set | What it has | Training crops | People marked in them |
|---|---|---|---|
| HERIDAL | People in open countryside, from the air | 9,403 | 12,504 |
| HERIDAL and VisDrone together | The same, plus people in cities | 19,012 | 53,280 |

- **The published split leaks.** In this copy of HERIDAL, 75 of the 101 test photos are also in the training or
  validation lists. The test photos were kept and their 150 look-alikes were removed from training.
- **People are tiny.** A typical person is 72 pixels long in a 4000-pixel photo. Shrinking the photo to the model's
  input would leave 9. So the photos were cut into 512-pixel crops at four scales, which also stand in for different
  heights. One person can be in several crops.
- **Empty ground is in there on purpose.** Nearly half of the crops show nobody, because most of what a drone sees is
  empty.

### The training

The model is RF-DETR Small, with 32 million parameters, starting from weights trained on everyday photos. It was trained
on a MacBook in two rounds: 12 epochs on the countryside crops (about 9 hours), then 5 on the mix (about 8 hours). The
best version and the score cut-off were picked on validation photos, never on test photos.

The second round made the biggest difference to false alarms. Over three flights across the city, the countryside model
raised 240 of them: chairs, water tanks and debris taken for people. After training on city photos it raised 19 (both†).

| Test photos | Before | After | Gain, 95% range |
|---|---|---|---|
| Countryside, 31 photos | 70% | **86%** | 10 to 24 points |
| City, 517 photos | 28% | **43%** | 9 to 18 points |
| Real people on the flood map, from 33 m | 5 of 35 | 4 to 6 of 35 | None shown |

Each row sets both models to raise the same number of false alarms, or of boxes on the flood map. The last row has a
range because some boxes were too unclear to call ([record](../experiments/detector/compare.txt), [flood
map](../experiments/residents/detectors.txt)).

- **The 86% used to be 91%.** Removing copied photos was not enough. Matching the photos' content showed that 49 of the
  101 test photos show the same ground as a training photo, and 21 more the same as a validation photo. Only 31 are
  clean, and the detector finds 86% on those.
- **No gain has been shown on the flood itself.** None of the training photos come from a disaster, and 35 people are
  too few to show a small difference.

### Two trained models that were not used

**One learned the drawing, not people.** After two epochs on crops with computer-made people, a test version spotted 95%
of the drawn people from 33 m, up from 42%†. It would have made the missions look superb. But it also took 73% of
scrambled heaps of body parts for people, up from 26%†, and found fewer real people in countryside photos at quarter
size: 59%, down from 75%†.

**One missed a mark set beforehand.** An overnight run used all 19,012 real crops and 1,500 with drawn people, with
heaps left in as "not a person". Its pass marks were written down before training. It fixed the heaps (4%) and did well
on drawn people, but found 7.6 points fewer real people in one of the three validation sets, where the limit was 3†. On
the real people in the flood it was no better, so the older model still flies.

### Train the detector yourself

```bash
.venv/bin/pip install -e ".[detector]" -c constraints.txt
# unzip HERIDAL (8.3 GB) into data/heridal/ and VisDrone-DET train (1.6 GB) into data/visdrone/
.venv/bin/lookout crops    # split without copied photos, then 512 px crops
.venv/bin/lookout train    # countryside, writes runs/detector/
.venv/bin/lookout mix      # adds city crops
.venv/bin/lookout train --crops data/mixed --start runs/detector/checkpoint_best_total.pth --epochs 5 --out runs/detector-mixed
.venv/bin/lookout eval runs/detector-mixed/checkpoint_best_total.pth --on visdrone
```

### The model that looks from high up

A second model says what covers the ground: water, buildings, trees or dry ground. It starts from the person
detector's image backbone, with a small new part on top. Both were trained on FloodNet, photos of one flood in Texas.

On the satellite picture it lost clearly to simple colour rules. On test spots in Canoas, labelled by an AI model, it was
right on 42% of 120, against 78%†. So the rules read the satellite picture and the model reads only the drone's wide photos.
There a first check had the two level, 51 of 67 against 54†. A larger one on 25 December had the model a little ahead, 70%
of 153 spots against 59%† ([design log, section 28](design-log.md#28-does-the-ground-model-beat-colour-rules)).

## 3. The agent, and why it was rebuilt

**The first agent gave the drone orders.** It read the reports, named places and could send the drone somewhere at once.
The first flights with the trained detector were poor: Qwen3.5 4B, a small model on the laptop, found 2 of 24 people
over six flights†, no better than fixed rules.

Tracing 11 of Qwen's flights showed why. Their records were not kept, so these counts can't be checked again:

| Fault | What it did |
|---|---|
| Anybody the drone saw counted as one of the missing | Of 63 people it "confirmed", 2 were missing, 35 were residents and 26 were nobody. In 6 of the 11 flights the agent was told everyone had been found |
| The high-altitude model read a photo only on arrival | It never helped to choose where to go |
| The agent both added clues and gave flight orders | Its orders overrode the search maths in 95 of 156 decisions, and 24 of those named the place it had just sent the drone to |

None of these is a fault in a model, so a better model would not have fixed them.

**The redesign was written down and attacked before any code.** Each part got rules and pass marks first, and a separate
AI model looked for holes in it. Three of the later sections came back "no, not as written" the first time. What came
out:

- **The agent keeps a case file, and code does the rest.** It writes down who is missing and where each report puts them.
  It has no tool that flies the drone.
- **A sighting is evidence, not a find.** Code works out how likely it is to be somebody missing.
- **Every line names its report**, so it can be undone when that report turns out to be wrong.

**Then the value of reading was measured on its own**, with the same detector and 24 flights for each reader†:

| Who reads the reports | People in a low photo, of 12 | Found, of 12 |
|---|---|---|
| Nobody | 1.0 | 0.1 |
| Keyword rules | 4.0 | 0.6 |
| A script that reads perfectly | 9.1 | 2.8 |

Reading takes the drone to nine times as many people, and then the detector misses most of them. So the next step was
the detector's misses, not a cleverer agent.

## 4. A second look at half-sure spots

The detector scores everything it sees, and only scores of 0.62 or more count as a person. Many real people score lower.
Lowering the cut-off finds more of them, but also raises many more false alarms.

So the spots between 0.20 and 0.62 are cut out, 4 × 4 m each, and a second model says whether they are people. **This
reversed an early rule** that no picture leaves the drone. It was accepted because only small cut-outs are sent, never a
whole photo.

- **A small local model could not do it.** Shown 19 things that were not people, Qwen3.5 4B called 9 to 17 of them a
  person, depending on how it was asked†.
- **Claude Sonnet could.** It kept 80% of the cut-outs of real people, and passed about 7% of the rest
  ([record](../experiments/judge/key.txt)).
- **On real people in the flood**, one photo from 33 m went from showing 11 to 15% of them to 30 to 35%
  ([record](../experiments/residents/second_look.txt)). The ranges are there because some cut-outs were too unclear to
  call.

## 5. Are the test people like real ones?

The missing people are 3D figures drawn into real photos, so the answers are known and nobody real is placed in a
disaster. That is only useful if they are about as hard to spot as real people.

**They still don't look real.** Their light, shadows and clothes were matched to the map. After that, a model shown a
real and a drawn person side by side still picked out the drawn one 70% of the time, against 75% before, which is too
small a change to count ([record](../experiments/drawn/pairs.txt)). The mark set beforehand was 60%, and guessing gives
50%, so this failed.

**So the detector was measured on real residents instead.** Claude Fable 5.2 counted 35 people in 84 squares picked at
random (the drier ones twice as often, which the shares allow for), without seeing what the detector had said. That replaced a number the whole search rests on: how many of the
people in front of it one photo from 33 m shows.

| The search planned with | Where it came from |
|---|---|
| 98% | The stand-in detector's own figure |
| 36%† | Measured on 312 drawn people, as they were first drawn. As drawn now it is 21% ([check](../experiments/drawn/measure.txt)) |
| **15%** | Measured on the 35 real residents |
| **35%** | The same residents, with the second look |

The lower the number, the longer the drone looks before it gives up on a place. These rates come from an AI model's
count of only 35 people, so they are rough.

## 6. The benchmark

**The first plan was dropped.** It used the six missions written by hand, three of which had shaped the design. A second
AI session, asked to review the project like a hiring team, went through the flight records and found two faults that
mattered:

- **The agent had once closed a case wrongly.** A report said that some *other* children were safe, the agent marked the
  missing brothers as safe, and code accepted it.
- **The flight clock ran slow while a model was thinking**, by 7 to 17%†, which gave slow models free time.

Both were fixed before the real benchmark. Only the rescue team's own records can now close a case.

**The second plan was written before any flight:** 50 generated missions that nobody read, an answer key for each, five
commanders on the same missions, what would be counted, and what we expected to see. A "perfect reader" that uses the
key shows how much better reading could still get.

The run was stopped after 7 of the 50 missions, because it needed the laptop for hours. This is what those seven showed.

| Expected | What happened |
|---|---|
| The perfect reader beats Claude | They were level on every mission, with 15 of 19 |
| Claude beats the small model | Yes, 15 against 5 |
| The small model beats the keyword rules | Not shown: 5 against 9 for the rules |

These count the people a report had placed who got into a low photo ([record](../experiments/benchmark/score.txt)).

**The other 43 missions were flown on 26 December,** with Claude, the answer key and the keyword rules, and with the rules of the
test set again beforehand. Over all 50, Claude got the drone to 116 of 172 people, the key to 112 and the keyword rules to 50
([record](../experiments/benchmark/score_fifty.txt)). So the pilot had it right: Claude is level with perfect reading, and well
ahead of the rules.

**What the flights led to**

- **The rules now take over when a model stops answering**, until it answers again. The small model went silent on one
  mission, and that drone flew with nobody reading.
- **One idea was tested on the records and dropped.** The agent could have looked at doubtful sightings again. But of
  the 14 times in all 36 flights that somebody was in a low photo and not found, the detector had given them next to no score in 11, the second
  look had already said no in 1, and 2 were counted together with the person beside them. It would have found nobody
  ([record](../experiments/benchmark/lost.txt)).

## What was left out

| Idea | Why not |
|---|---|
| Let the agent choose each flight leg | With perfect reading, 9.1 of 12 people already got into a low photo†, and only 10 were in any report. There was too little left to win |
| Train on the drawn people to score better | The model learns the drawing |
| Drawn people standing in water | No model could say reliably enough where the water's edge is: 27 of 50 spots right, where 40 were needed† |

One thing was built that has hardly paid off: the agent can name part of a place, such as "the west end". When it has the
right place, the part is right 85% of the time, but it only named one for 38% of the test calls
([record](../experiments/reading/check.txt)). It is worth a lot when it is used: with the part known, 28 of 31 people in big
places got into a photo instead of 9 ([record](../experiments/intel/score.txt)). So the agent should ask for it.

## What would come first next time

1. **Measure on real people on day one.** It took until day five to learn that one photo shows 15% of them and not 36%†.
   Everything before that was planned with the wrong number.
2. **Make the test missions before the agent.** Three hand-written missions shaped the design and could not rank
   anybody.
3. **Keep every measuring script in the repository from the start.** They sat in an untracked folder until the last day.
4. **Commit the rules of a test before running it.** They were written down first, but they went into the repository together
   with the results, so nobody else can see that from the history.

**Two things limit it now.** The detector misses about half of the drawn people it photographs, and most real people in
flood photos. That is [the first thing to improve](../README.md#spotting-the-people-in-the-photos), and it needs more
training data from real floods. And people no report mentions are almost never reached: 2 of 48 over the 50 test missions.
