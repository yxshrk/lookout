# Lookout

**A search drone for floods that needs no pilot. An agent reads the intel as it comes in and works out who might be where. The drone flies itself there, looks for people with two vision models, and reports everyone it sees to the rescue team.**

![The live page: the drone's path over flooded streets, its camera, and the mission log](docs/live-page.jpg)

<sub>One of the recorded test flights over Mathias Velho in Canoas, Brazil, with the agent running on Claude Sonnet 5.5. A family sent word that they were in the park with the football pitches. The agent made the park their target, and 80 seconds later the drone found all three on a roof there. The imagery is real, from the May 2024 flood. The missing people are computer-made. Drone photos: São Paulo fire service (CBPMESP) via [OpenAerialMap](https://openaerialmap.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Satellite picture: Maxar Open Data Program, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Both cropped, with the mission drawn on top.</sub>

It makes a best effort on one ten-minute battery and doesn't find everybody. How well it does depends mostly on the intel, so that is what was tested most, all in simulation. Two things are counted: whether the drone took a low photo with the person in it, and whether it then found them.

- **With the right place for everyone, one flight got 70% of the missing people into a photo and found 34%,** on average over 16 missions. With the part of the place as well, it was 96% and 50%. With wrong intel, or none, it found nobody.
- **The agent reads intel as well as a script that already knows the answers.** In seven test missions, both got the drone to 15 of the 19 people a report had placed. Keyword rules got it to 9.
- **Fine-tuning made the person detector better.** It finds 86% of people in countryside photos instead of 70%, and 43% in city photos instead of 28%, with no more false alarms.

**On this page:** [Why](#why-build-this) · [How it works](#how-it-works) · [The parts, and why](#the-parts-and-why-each-is-there) · [Training](#how-the-vision-models-were-trained) · [Tests](#how-it-was-tested) · [In a real rescue](#what-it-could-mean-in-a-real-rescue) · [Limits](#limits) · [What's next](#whats-next) · [Setup](#setup) · [Try it](#try-it) · [The code](#the-code)

## Why build this

The floods in southern Brazil in 2024 killed at least 183 people, and in August, three months later, [27 were still missing](https://www.scielo.br/j/rbrh/a/pZSKfKmv5dmyBWZRhpLv5zF/).

In the first hours of a flood, people wait on roofs while the calls about them pile up. Some calls are vague, some are late and some are wrong. A drone could look from above straight away, but normally somebody has to fly it, somebody has to watch its pictures, and somebody has to turn the calls into a place to go. A rescue team has better things for those people to do.

**Lookout does those three jobs itself.** The team launches it and passes on the reports. It decides where to look, flies there, tells the team who it sees, and comes home before the battery runs out.

**The hard part is choosing where to look.** The test area is 2.6 km² of flooded city, and one battery is enough to photograph only 2 to 4% of it from low enough to make out a person. The best clue to which few percent should come first is usually somewhere in the calls.

So the project asks two questions. Can software turn messy intel into a good search with nobody in the loop? And how much does the result depend on how good the intel is?

The map is a real drone survey of Canoas, Brazil, taken during the May 2024 flood. The drone, the reports and the missing people are simulated. The residents who were outside when the survey was flown are real, and the drone sees them too.

## How it works

```mermaid
flowchart TB
    T["<b>Rescue team</b><br/>passes on the intel, knows who has been rescued"]
    A["<b>The agent</b> (the commander, a LangGraph loop)<br/>who is missing, and where<br/>does each report put them?"]
    S["<b>MCP server</b> (code)<br/>three tools, the only link<br/>between the agent and the drone"]
    J["<b>Second look</b> (Claude)<br/>is this a person?"]
    P["<b>Satellite picture</b><br/>read once, before take-off"]
    subgraph drone ["The flyer, on the drone"]
        C["<b>Case file, search map, planner and autopilot</b> (code)<br/>checks every line of the answer<br/>where is a find most likely per second?<br/>always keeps enough battery to get home"]
        H["<b>High-altitude model</b><br/>water, buildings, trees or dry ground?"]
        L["<b>Low-altitude model</b><br/>where are the people?"]
    end
    T -- "reports" --> S
    T -- "who has been rescued" --> C
    S -- "news" --> A
    A -- "one form: people and places" --> S
    S -- "the form" --> C
    P -- "roofs, dry ground and water" --> C
    C -- "what was searched, seen or refused" --> S
    C -- "wide photos" --> H
    H -- "what covers the ground" --> C
    C -- "low photos" --> L
    L -- "clear sightings" --> C
    L -- "cut-outs of doubtful spots" --> J
    J -- "yes, no or can't tell" --> C
    C -- "every sighting" --> T
```

There are two sides, and they work at the same time. **The agent** (called the commander in the code) thinks about the intel. **The flyer** is everything on the drone: a planner that picks the next place, an autopilot, and two vision models. They meet only at the MCP server.

1. **Intel arrives**, some before take-off and some during the flight.
2. **The agent reads it** and says who is missing and where each report puts them.
3. **Code checks every line** of that answer, and refuses the ones that break a rule.
4. **The planner turns it into a map of chances.** It starts from a satellite picture that shows where there are roofs, dry ground and water, and flies wherever it expects the most finds for each second of battery.
5. **The vision models look.** One wide photo from high up shows what covers the ground, and low photos show people.
6. **Sightings go to the rescue team**, each with a position. The agent hears what was found and what was not, and may change its mind.

**Before take-off the drone waits up to a minute for the agent's plan. In the air it never waits.** If the agent is slow, the drone keeps searching with what it has. If the agent goes silent, simple keyword rules read the reports until it is back.

## The parts, and why each is there

### The agent reads the intel

**What it does.** It keeps a case file: who is missing, what they wear, where each report puts them, and which places are ruled out. Every line names the report it rests on. In one test mission, a resident is certain that two missing boys are at a certain building, and a minute and a half later the rescue base says those were other children. The agent has to undo the resident's report and go back to an earlier tip from the boys' teacher, without marking the boys as safe.

**Why an agent.** Intel is language, and it contradicts itself. Keyword rules can only pick out a place that is named word for word. They can't tell who a report is about, or when one report takes another back.

**Why it only reads.** In the first version the agent, then a small model on the laptop, also gave the flight orders. More than half of its decisions overrode the search maths, and some only sent the drone back to where it had just been sent†. So the agent now has one job, the one that needs language.

The agent is a [LangGraph](https://github.com/langchain-ai/langgraph) loop around Claude Sonnet 5.5. It never sees a photo. It reads what the vision models found, in words.

### The MCP server connects the agent to the drone

**What it does.** It is the agent's only way to the search, through [MCP](https://modelcontextprotocol.io), a standard way to give a model tools. There are three:

| Tool | What it does |
|---|---|
| `wait_for_news` | Lets the drone fly on until there is something to think about, and returns it as text |
| `update_search` | Takes the agent's answer as a form, applies the lines that pass the checks, and returns the refused ones with the reason |
| `search_notes` | Looks something up in the team's guidance, such as how lost children behave. Before take-off only |

**Why it is there.**

- **The agent can't fly the drone,** because there is no tool for it. A bad answer can waste battery, but it can't lose the drone.
- **Every answer goes through the same checks.** A place that isn't on the map is refused. So is "safe" for somebody the rescue team has no record of rescuing, since that would end the search for them.
- **The agent can be replaced** without touching the drone. Claude, a small model on a laptop and plain keyword rules all flew through the same three tools.

It is one more layer, and Lookout's own loop could do without it. For now the server runs inside the same program as the flight, so an agent from outside would first need a way to connect.

### The planner decides where to fly

**What it does.** It is ordinary code, and it uses a simple form of **Bayesian search**, the method behind the search that [found the wreck of Air France 447](https://arxiv.org/abs/1405.4720):

1. **Start with a map of chances.** Each missing person is spread over a grid of 5 × 5 m cells. A report the agent calls "likely" moves 70% of that person into the place it names. The rest stays spread out, mostly over roofs and dry ground.
2. **Go where a visit pays best.** The planner scores about 2,200 possible visits: some 720 areas, each from 33, 45 or 60 m up.

   ```
   worth of a visit  =  people expected in its photos  ×  chance of spotting them
                        ─────────────────────────────────────────────────────────
                        seconds to climb, fly there, come down and take the photos
   ```

3. **Learn from finding nothing.** Photos with nobody in them lower the chance for that ground, by as much as the vision models would have been likely to spot someone. Then it chooses again.

So a fair chance next door can beat a good one far away. At one point in a test flight, the apartment blocks promised 0.21 finds but would have taken 99 seconds. The side of a nearby building promised 0.12 finds in 8 seconds, seven times as many a second, so the drone went there first†.

**Why code and not the agent.** This is arithmetic, and it has to be right every few seconds. Code gives the same answer every time, and drops any visit that would leave too little battery to get home. It does look only one visit ahead, so it can miss a better order. [Every rule](docs/architecture.md#7-the-arithmetic-done-by-code) and [the formulas](docs/theory.md#bayesian-search) are in the docs.

### Two vision models look from two heights

| | High-altitude model | Low-altitude model |
|---|---|---|
| **Question** | What covers the ground: water, buildings, trees or dry ground? | Where are the people? |
| **Looks from** | 120 m, on arrival at a new place | 33 to 60 m |
| **A person in its photo is** | 13 pixels long, too small to find | 47 pixels long from 33 m |
| **One photo shows** | 168 × 126 m | 46 × 35 m from 33 m |
| **What it changes** | The map of chances, so that nobody looks in open water for someone on a roof | What gets reported, and what counts as searched |

**Why two.** No single height does both jobs. From high up you can see roofs and water but not people, and from low down you see people but hardly any ground.

**Doubtful spots get a second look.** The person detector is strict, to keep false alarms down, and so it is only half sure about many real people. Those spots are cut out, 4 × 4 m each, and Claude says whether they are people. In one photo from 33 m, that raised the share of real people spotted from 11–15% to 30–35%. Only these cut-outs leave the drone, never a whole photo.

### The rescue team has the last word

The drone reports everyone the detector is sure of, and every doubtful spot that Claude says is a person, marked as unsure. Each comes with a position. Spots Claude can't decide on are dropped. If the detector is only fairly sure from higher up, the drone goes lower for a closer look first. Few of these reports are about a missing person. The rest are residents, or things that only look like people, so code also works out how likely each one is to be somebody missing. **A sighting never closes a case.** Only a rescue in the team's own records does.

## How the vision models were trained

**The person detector** is RF-DETR Small, a vision model with 32 million parameters that had learned from everyday photos. From above, people look nothing like that. It was trained further on a MacBook, in two rounds:

| Round | Photos | Why | Crops | Length |
|---|---|---|---|---|
| 1. Countryside | [HERIDAL](https://doi.org/10.5281/zenodo.5662351), made for search and rescue | To learn what people look like from the air | 9,403 | 12 epochs, about 9 hours |
| 2. Countryside and city | HERIDAL and [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) | To learn what isn't a person, such as chairs and water tanks. False alarms in three flights over the city fell from 240 to 19† | 19,012 | 5 epochs, about 8 hours |

- **It learns from crops, not whole photos**, because a person is only about 72 pixels long in a 4000-pixel photo. Nearly half the crops show nobody, like most of what a drone sees.
- **Test photos had leaked into the published training set**, 75 of HERIDAL's 101†. The copies were taken out of training, and only the 31 test photos of ground the model had never seen count here. With all 101 the score would be 91% instead of 86%.
- **Computer-made people were tried and dropped.** The model learned the drawing: it spotted 95% of drawn people instead of 42%, but only 59% of the real ones in shrunk photos instead of 75%†.

[How Lookout was built](docs/development.md) tells the whole story of the training.

**The ground model** starts from the person detector's image backbone and adds a small network. Both were then trained on [FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0), photos of one flood in Texas. On the drone's own wide photos it is a little better than simple colour rules, right on 70% of spots against 59%†. On the blurrier satellite picture the rules are much better, so they read that one.

<details>
<summary><b>Train the detector yourself</b></summary>

```bash
.venv/bin/pip install -e ".[detector]" -c constraints.txt
# unzip HERIDAL (8.3 GB) into data/heridal/ and VisDrone-DET train (1.6 GB) into data/visdrone/
.venv/bin/lookout crops    # split without copied photos, then 512 px crops
.venv/bin/lookout train    # countryside, writes runs/detector/
.venv/bin/lookout mix      # adds city crops
.venv/bin/lookout train --crops data/mixed --start runs/detector/checkpoint_best_total.pth --epochs 5 --out runs/detector-mixed
.venv/bin/lookout eval runs/detector-mixed/checkpoint_best_total.pth --on visdrone
```

</details>

## How it was tested

The intel, the agent and the vision models were tested separately, so that a bad result shows which of them is to blame. What the flights would count was written down before the first one.

### 1. How good does the intel have to be?

The same 16 missions were flown five times, with the same people in the same spots. Only the intel changed, and all of it was given before take-off. A script passes it on exactly as it is, so no result is a reading mistake.

| The drone is told | Missing people in a low photo | Missing people found | First one in a photo after |
|---|---|---|---|
| Nothing | 0 of 74 | 0 of 74 | |
| A wrong place for everyone, never corrected | 0 of 74 | 0 of 74 | |
| The right place for half the groups | 43% | 24% | 146 s |
| The right place for everyone | 70% | 34% | 128 s |
| **The right place, and which part of it** | **96%** | **50%** | **86 s** |

"In a low photo" shows whether the drone went to the right spot. "Found" means it also reported a position within 2 m, which depends on the vision models. The times are medians of the flights that got anybody into a photo, 15 or 16 of the 16.

- **The finds come from the intel.** With the right place for half the groups, the drone got nobody from the other half into a photo.
- **"Which end or corner of the park?" is worth asking.** Knowing the part of the place got 26 points more of the people into a photo (90% range 13 to 40).
- **The zeros mean "very low", not "never".** Without intel the drone photographs about 4% of the ground, and nearly the same 4% every time.

### 2. Can the agent read the intel?

Seven other missions, each flown once by five different commanders. Reports come in during the flight, and some are vague, late or wrong at first.

| Who reads the reports | People a report placed, in a low photo | Missing people found |
|---|---|---|
| **The agent, on Claude Sonnet 5.5** | **15 of 19** | **11 of 26** |
| A script that already knows what every report means | 15 of 19 | 11 of 26 |
| Keyword rules, no language model | 9 of 19 | 8 of 26 |
| The agent, on Qwen3.5 4B, a small model on a laptop | 5 of 19 | 4 of 26 |
| Nobody: the drone searches on its own | 2 of 19 | 2 of 26 |

- **The agent did as well as the script on every mission.** Averaged over the missions, it led the keyword rules by 39 points (90% range 14 to 68).
- **It recovers from wrong intel, if somebody corrects it.** Three people were first reported in the wrong place and put right a minute or more later. The agent got the drone to all three, and the keyword rules to one.
- **Code catches dangerous mistakes.** The small model once tried to mark a family of three as safe with no rescue behind it. That would have ended the search for them, and it was refused.
- **Real callers will be harder to read.** These reports come from phrase lists. When another model wrote calls in its own words, the agent named the right place for 67% of them.

### 3. Can the drone see people?

| Test photos | People | Before training | After training |
|---|---|---|---|
| Countryside, 31 photos | 169 | 70% | **86%** |
| City, 517 photos | 10,256 | 28% | **43%** |

Both models are set to raise the same number of false alarms, about 0.6 a photo.

**On real people in the flood it is much harder.** Of 35 residents on the Canoas map, the detector spots 11 to 15% in one photo from 33 m, and 30 to 35% with the second look. The training hasn't been shown to help there: none of its photos come from a disaster. Once the intel is good, this is what limits Lookout most. In the intel test, about half the people in a low photo were found, and those were drawn people, who are easier to spot.

[All ten experiments and the trade-offs](docs/decisions.md) are on their own page, with what failed and what each choice cost.

† From working files that are not in this repository. The other test results are printed by scripts in [`experiments/`](experiments/README.md). Training lengths and crop counts are from the training runs.

## What it could mean in a real rescue

- **The search starts at once.** When the intel was right, the first missing person was typically in a photo about two minutes after take-off, with nobody flying and nobody watching a screen.
- **It saves flights for the people somebody has reported.** One flight with good intel got most of them into a photo. A plain back-and-forth search of the whole area needs 22 flights from the lowest height, or 12 from the highest, where people are harder to spot. For people nobody has reported, there is still no way round that full search.
- **People still have to sort the reports.** Even with exact intel, only 3 in 10 were a missing person. About half matched nobody on record, and the rest were residents.

**The flights use realistic speeds.** A mission lasts nine and a half minutes and covers about 5 km, at 15 m/s in level flight. A professional drone, [DJI's Matrice 30](https://enterprise.dji.com/matrice-30/specs), is rated for up to 23 m/s and 41 minutes, so a real one could search for longer. In one way the simulation is generous: its drone comes down at 6 m/s, and the Matrice 30 at 5. Wind, rain and moving people would also work against a real drone, and none of those are simulated.

## Limits

- **It has only flown in simulation.** The map is real, but the ground is flat, there is no wind, the camera always points straight down, and nobody moves. It isn't ready for a real rescue.
- **About half of its reports match nobody on record,** three to six a flight. A few look like real residents who are missing from the list†. Many are things the detector was sure of, such as litter and street lamps†, and those get no second look.
- **The agent and the second look need a connection.** Without one the drone flies on with keyword rules and its own detector.
- **The tests are small.** The agent test has seven missions and the intel test 16, so the leads are clear but their exact size isn't. The code has also been [corrected since the agent test](docs/design-log.md#21-corrections-after-a-code-review-23-december), so a new run would give other numbers.
- **The real people were counted by an AI model**, Claude Fable 5.2, without seeing what the detector had said. No person has checked most of that count.
- **Nobody is missing in the water.** The ground model can't yet tell where the water's edge is, so nobody could be placed there realistically.

## What's next

1. **Fly all day, not once.** Today a mission is one battery. In a real search the drone would land, swap batteries and go again, with everything that has come in since. People who have just been rescued know who else was with them, so every find can lead to the next. The question would then be the fewest flights and minutes until nearly everyone is found, and how much sooner that is than with a plain sweep.
2. **Let the agent ask back.** It could radio "which end of the park?" when a report names a big place.
3. **Train the detector on flood photos**, including the litter, street lamps and dead trees it takes for people.
4. **Give every sighting a second look**, including the ones the detector is sure of.
5. **Fly all 50 test missions**, and have a person check the count of real people.

A bigger camera was [tested on paper](docs/design-log.md#23-photographing-more-ground-set-25-december-before-running-result-at-the-end) and isn't enough by itself: it should bring about 50 more false alarms for every extra person it finds.

## Setup

Everything except Claude ran on one laptop, a MacBook Air with an M5 chip and 16 GB of memory: the training, the test flights and the small language model.

<details>
<summary><b>Models, settings, drone and camera</b></summary>

These are the settings behind the [test results](#how-it-was-tested).

| Part | What was used |
|---|---|
| **Commander** | Claude Sonnet 5.5 through Anthropic's API, at low effort. It was compared with Qwen3.5 4B, run on the laptop with Ollama (4-bit, 16,384 tokens of context) |
| **Second look** | Claude Sonnet 5.5, also at low effort |
| **Person detector** | RF-DETR Small, fine-tuned with PyTorch on the laptop's GPU: 512 × 512 pixel crops, two at a time, with an update every 16. It reports a person from a score of 0.62 |
| **Ground model** | The detector's image backbone with a small network on top, both trained on FloodNet. Colour rules read the satellite picture |
| **Agent loop** | Python, with LangGraph for the loop and MCP for the tools |
| **Simulated drone** | 600 seconds of battery, 30 of them never planned into. 15 m/s in level flight, 6 m/s up and down, and a stop of 2 seconds for each photo |
| **Simulated camera** | 1280 × 960 pixels, 70° wide, pointing straight down. A photo from 33 m shows 46 × 35 m of ground |
| **Search area** | 2.0 × 1.3 km of Canoas at 3.6 cm per pixel, with 16 named places and one no-fly zone |
| **Test missions** | 3 to 6 missing people in each, with field reports that arrive during the flight |

</details>

## Try it

You need Python 3.11 or newer. Run everything from the project folder.

```bash
git clone https://github.com/yxshrk/lookout && cd lookout
python3 -m venv .venv && .venv/bin/pip install -e ".[agent]" -c constraints.txt
```

Download the maps for the three Canoas missions (391 MB and 70 MB):

```bash
mkdir -p data/canoas
curl -L -o data/canoas/drone-2024-05-26.tif \
  https://oin-hotosm-temp.s3.us-east-1.amazonaws.com/6653dbc349dd860001fae221/0/6653dbc349dd860001fae222.tif
curl -L -o data/canoas/satellite-flood-2024-05-07.tif \
  https://maxar-opendata.s3.amazonaws.com/events/Brazil-Flooding-May24/ard/22/213131131302/2024-05-07/10300100FACC3E00-visual.tif
```

Or start with the smaller map (48 MB), which has three missions of its own: "Flash flood in the gully", "Missing child at the picnic stop" and "The confident witness is wrong".

```bash
mkdir -p data/mitzpe-ramon
curl -L -o data/mitzpe-ramon/mitzpe-ramon-pines.tif \
  https://oin-hotosm-temp.s3.amazonaws.com/5adc8cd791b5310010e0d58b/0/5adc8cd791b5310010e0d58c.tif
```

Sign in to Claude with the [`ant` command line tool](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart), or set `ANTHROPIC_API_KEY`. Use is billed to your Claude Console account, at about $0.22 a mission.

```bash
ant auth login
```

Then open the live page at http://127.0.0.1:8765, pick a mission and launch. You can send your own reports during the flight, mark one as a rescue, and see what the agent makes of them.

```bash
.venv/bin/lookout watch
```

**Without a Claude account**, the page starts with the keyword rules and no second look, which is free. An open model works too, through a local server such as [Ollama](https://ollama.com), with the model named in `models.toml`.

**The trained weights are not in this repository.** Without them, the page uses a stand-in detector that knows where the people are and misses small ones at a set rate, and hand-written colour rules for the ground. [The training section](#how-the-vision-models-were-trained) shows how to train the detector.

To run the tests: `.venv/bin/pip install -e ".[agent,dev]" -c constraints.txt && .venv/bin/pytest`. GitHub runs them on every pull request, with `ruff`. Tests that need a map you haven't downloaded are skipped.

## The code

Every folder in [`src/lookout`](src/lookout) is one part of the diagram above, or what is needed to train and test it.

| Folder | What is in it |
|---|---|
| [`agent/`](src/lookout/agent) | The agent's loop, what it reads in one step, the models that can command, and the MCP server |
| [`search/`](src/lookout/search) | What the search knows: who is missing, where they might be, and what has been looked at |
| [`drone/`](src/lookout/drone) | What the drone does by itself: choose the next visit, fly there, look closer |
| [`vision/`](src/lookout/vision) | The high-altitude and low-altitude models, and the second look |
| [`simulator/`](src/lookout/simulator) | The ground, the drawn people and the simulated drone |
| [`missions/`](src/lookout/missions) | The missions, how the 50 test missions are made, and the scoring |
| [`training/`](src/lookout/training) | Training data for the vision models, and how the detector is scored |
| [`web/`](src/lookout/web) | The live page, and recorded flights to replay |

**The parts import in one direction only.** From the top: web page, flight, missions, simulator, agent, drone, search, vision. Each may use the ones after it and never the ones before, and [a test](tests/test_structure.py) checks it. So nothing in `agent/`, `drone/`, `search/` or `vision/` knows that the drone is simulated. [`aircraft.py`](src/lookout/aircraft.py) says what a drone has to be able to do; a real one would need a class with those methods.

**To follow one flight through the code, read these in order:**

1. [`flight.py`](src/lookout/flight.py): puts the parts of one flight together.
2. [`agent/loop.py`](src/lookout/agent/loop.py): wait for news, think, update the search.
3. [`agent/step.py`](src/lookout/agent/step.py): the instructions, and the message the agent reads.
4. [`search/answer.py`](src/lookout/search/answer.py) and [`search/casefile.py`](src/lookout/search/casefile.py): the form it answers with, and the checks on every line.
5. [`agent/drone_server.py`](src/lookout/agent/drone_server.py): the MCP server, the agent's only way to the search.
6. [`drone/onboard.py`](src/lookout/drone/onboard.py): the flight itself. The search map is in [`search/belief.py`](src/lookout/search/belief.py), and the choice of the next visit in [`drone/choose.py`](src/lookout/drone/choose.py).
7. [`vision/judge.py`](src/lookout/vision/judge.py): the second look at doubtful spots.

[The words used in the code](docs/architecture.md#the-words-used-here-and-in-the-code) are explained in one table.

<details>
<summary><b>What is in each file</b></summary>

```
models.toml           which model commands, which ones look, and which one takes the second look
missions/             maps, missions, field reports and guidance notes; heldout/ has the 50 test missions
src/lookout/
  cli.py              the command line
  flight.py           one complete flight: puts the parts together and records what happens
  models.py           puts the models named in models.toml into their places
  aircraft.py         what a drone is to the rest of the code: camera, limits, photos, and what it can be asked
  claude.py           the one place that calls Claude
  events.py           everything that can happen in a flight, one class for each kind of event
  pictures.py         photos and maps as picture files for the page
  geometry.py         points and rectangles on the ground
  paths.py            where the project's files are
  agent/
    loop.py           the LangGraph loop
    step.py           what the commander reads in one step
    commanders.py     the models that can command: Claude, open models or keyword rules
    mission_control.py  one flight as the agent meets it
    drone_server.py   the MCP server: wait for news, update the search, search the notes
    inbox.py          what the agent has not dealt with yet
    clock.py          how fast a flight runs
    intel.py          field reports and keyword search
    situations.py     the commander's own test set, without a flight
  search/
    search.py         keeps the case file, the places and the map in step
    answer.py         the form the agent answers with: people, targets, ruled-out places, each with its source
    casefile.py       checks each line of an answer, and holds what the agent has said
    roster.py         who is missing, and how many of them are still out there
    sources.py        what an answer can rest on: reports, sightings and visits
    places.py         the named places, and what ground a name stands for
    belief.py         the search map: where people are expected, and what has been looked at
  drone/
    onboard.py        everything the drone does by itself
    choose.py         which visit finds the most people per second
    pilot.py          flying to a stop or home, and what it costs
    leads.py          everything that may be a person, until it is settled
    second_look.py    doubtful spots, sent out while the drone flies on
    news.py           what the drone tells the agent and the rescue team
    rules.py          the limits people set before take-off
  vision/
    scout.py          high-altitude model: colour rules
    ground.py         high-altitude model: the trained one
    detect.py         low-altitude model: what every detector gives back, and clothing colours
    trained_detector.py  low-altitude model: the trained one
    tiles.py          cuts a photo into tiles for a detector, and puts the boxes back together
    sight.py          how well a detector spots people from each height
    judge.py          the second look: cut-outs of doubtful spots, judged by Claude
  simulator/
    drone.py          the simulated drone, its camera and its battery
    detector.py       stand-ins for the trained detector
    scene.py          the ground it flies over, and where the people are
    people.py         puts people into a picture of the ground
    figures.py        drawn people: light, colour and shadow
    body.py           drawn people: the shape of a person in each pose
    country.py        painted country, for tests without a map
    bigmap.py         maps too large for memory, and satellite pictures
  missions/
    scenarios.py      missions read from files
    heldout.py        how the 50 test missions are made
    scoring.py        what counts as found
    sweeps.py         plain back-and-forth sweeps, to compare with
    render.py         a plain sweep drawn on the map
  training/
    detector.py       fine-tuning of the person detector
    ground.py         training of the high-altitude model
    heridal.py        people in open country
    visdrone.py       people in cities
    floodnet.py       what covers the ground in a flood
    evaluate.py       scores a detector on labelled photos
  web/
    live.py           the live page's server
    replay.py         recorded flights as a page of plain files
    page/             the page itself
evals/                37 written situations with fixed answers, for testing a commander
experiments/          the scripts and records behind the results above
docs/                 how it works inside, the theory, how it was built, and the design log
tests/
```

</details>

## More to read

- **[How it works inside](docs/architecture.md)**: the map, the messages, the arithmetic and the rules.
- **[Experiments and trade-offs](docs/decisions.md)**: what each experiment decided, and what each choice cost.
- **[The theory behind it](docs/theory.md)**: search theory, camera geometry, the detector and measuring.
- **[How it was built](docs/development.md)**: the story in six stages, from the first simulator to the benchmark.
- **[The design log](docs/design-log.md)**: the full record of what was tried, the pass marks set beforehand, and what failed.

<details>
<summary><b>Research it builds on</b></summary>

- **Bayesian search.** Start from a map of chances, search where it pays best, and lower the chance wherever a search finds nothing. [Stone et al.](https://arxiv.org/abs/1405.4720) describe how it found the wreck of Air France 447.
- **Search theory.** The chance of success is the chance someone is there times the chance of spotting them. This goes back to [Koopman's wartime work](https://www.informs.org/Explore/History-of-O.R.-Excellence/Documents/Bernard-O.-Koopman-Search-and-Screening-1946), and rescue teams still plan with it.
- **Fly high, then go low where unsure.** [van Essen et al.](https://arxiv.org/abs/2504.02473) do this to find objects in farm fields, and [Meera et al.](https://arxiv.org/abs/1902.10182) trade coverage against sensor quality under a time limit.
- **Reports that may be wrong.** [Wakayama and Ahmed](https://arxiv.org/abs/2110.09621) argue that people can't be treated as oracles when a robot uses what they say.
- **Language models as readers, not planners.** [Kambhampati et al.](https://arxiv.org/abs/2402.01817) argue that they can't plan alone but help inside a framework that checks them. [LMPath](https://arxiv.org/abs/2605.13782) uses them to say where a target is likely, and leaves the path to a planner.
- **Limits the model can't cross.** [Cleland-Huang et al.](https://arxiv.org/abs/2505.23576) put guardrails around language models on rescue drones.

</details>

## Credits

| What | Source | Licence |
|---|---|---|
| Canoas drone map | São Paulo fire service (CBPMESP) via OpenAerialMap | CC BY 4.0 |
| Canoas satellite picture | Maxar Open Data Program | CC BY-NC 4.0, so not for commercial use |
| Mitzpe Ramon drone map | Ecophysiology Group via OpenAerialMap | CC BY 4.0 |
| HERIDAL photos | Božić-Štulić et al. | CC BY 3.0 |
| FloodNet photos | Rahnemoonfar et al. | CDLA-Permissive 1.0 |
| VisDrone photos | AISKYEYE team, Tianjin University | None stated, so this repository includes no VisDrone photos |
