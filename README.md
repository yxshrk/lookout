# Lookout

**A simulated search drone for floods. An agent reads the field reports and says who might be where. Code flies the drone, and a trained vision model on board finds the people.**

![The live page: the drone's path over flooded streets, its camera, and the mission log](docs/live-page.jpg)

<sub>One of the recorded test flights over Mathias Velho in Canoas, Brazil, with the agent running on Claude Sonnet 5.5. A family sent word that they were in the park with the football pitches. The agent made the park their target, and 80 seconds later the drone found all three on a roof there. The imagery is real, from the May 2024 flood. The missing people are computer-made. Drone photos: São Paulo fire service (CBPMESP) via [OpenAerialMap](https://openaerialmap.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Satellite picture: Maxar Open Data Program, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Both cropped, with the mission drawn on top.</sub>

- **The agent reads the reports well.** In seven test missions, running on Claude Sonnet 5.5, it got the drone to 15 of the 19 people a report had placed, level with a script that already knew the answers. Keyword rules got it to 9.
- **Fine-tuning made the detector better.** It finds 86% of people in countryside photos instead of 70%, and 43% in city photos instead of 28%, with no more false alarms.
- **Finding people is still hard.** With the agent in command, the drone found 11 of the 26 missing people. Of the other 15, 10 never got into a low photo, and 5 did but were not found.

**On this page:** [The project](#the-project) · [Architecture](#architecture) · [Setup](#setup) · [Fine-tuning](#fine-tuning) · [Experiments](#experiments) · [Trade-offs](#trade-offs) · [Final results](#final-results) · [Limits](#limits) · [Try it](#try-it) · [The code](#the-code)

## The project

A neighbourhood is flooded and several people are missing. There is one drone with ten minutes of battery, enough to photograph about 3% of the ground from low down. Reports keep arriving, and some are vague, late or wrong.

**Which 3%?**

A fixed back-and-forth sweep ignores the reports. A person could read them, but not while also flying, watching the camera and counting the battery. Lookout splits the work: an agent does the reading, and code does everything that has to be fast or exact.

In the mission "Canoas: conflicting reports", for example, a resident is certain that two missing boys are at one building. A minute and a half later, the rescue base says those were other children. The agent has to undo the resident's report and go back to an earlier tip from the boys' teacher, without marking the boys as safe.

The map is a real drone survey of Canoas, Brazil, taken during the May 2024 flood. The drone, the reports and the missing people are simulated.

## Architecture

```mermaid
flowchart TB
    T["<b>Rescue team</b><br/>sends reports, knows who has been rescued"]
    A["<b>Commander</b> (the agent, a LangGraph loop)<br/>who is missing, and where<br/>does each report put them?"]
    S["<b>MCP server</b> (code)<br/>hands over the news as text,<br/>checks every line of the answer"]
    J["<b>Second look</b> (Claude)<br/>is this a person?"]
    subgraph drone ["On the drone"]
        C["<b>Search map, planner and autopilot</b> (code)<br/>where is a find most likely per second?<br/>always keeps enough battery to get home"]
        H["<b>High-altitude model</b><br/>water, buildings, trees or dry ground?"]
        L["<b>Low-altitude model</b><br/>where are the people?"]
    end
    T -- "reports" --> S
    S -- "news" --> A
    A -- "one form: people and places" --> S
    S -- "accepted changes" --> C
    C -- "what was searched and seen, in words" --> S
    C -- "wide photos" --> H
    H -- "what covers the ground" --> C
    C -- "low photos" --> L
    L -- "clear sightings" --> C
    L -- "cut-outs of doubtful spots" --> J
    J -- "yes or no" --> C
    C -- "every sighting" --> T
```

1. **The agent reads each report and updates a case file**: who is missing, what they wear, where each report puts them, and which places are ruled out. Every line names the report it rests on, so it can be undone if that report turns out to be wrong.
2. **Code checks every line and refuses the ones that break a rule**, such as a place that doesn't exist, or "safe" for someone the rescue team has no record of.
3. **Code turns the case file into a search map.** It scores every place by how many people it expects to find there per second of battery, so a fair chance next door can beat a good one far away.
4. **The drone looks from two heights.** One wide photo from 120 m shows what covers the ground, so it doesn't search open water for someone on a roof. Low photos, from 33 to 60 m, show people.
5. **Doubtful spots get a second look.** Clear sightings count at once. Spots the detector is half sure about are cut out, 4 × 4 m each, and Claude says whether they are people.
6. **A sighting is evidence, not a find.** Most people the drone sees are residents. Code works out how likely each one is to be somebody missing, and every sighting goes to the rescue team. Only a rescue in the team's own records closes a case.

**There is one agent, the commander.** Its [LangGraph](https://github.com/langchain-ai/langgraph) loop reaches the search through an [MCP](https://modelcontextprotocol.io) server with three tools: `wait_for_news`, `update_search` and `search_notes` (the team's guidance, before take-off only). The loop calls the tools. The model behind it, Claude Sonnet 5.5 by default, is asked once per step and answers with a form.

**In the air, the drone never waits for the agent.** If an answer is slow, wrong or missing, the drone carries on with the best search it can work out by itself, and it always comes home.

### How the drone decides where to fly

The planner is ordinary code, not a model. It uses a simple form of **Bayesian search**, the method behind the search that [found the wreck of Air France 447](https://arxiv.org/abs/1405.4720). It works in three steps:

- **Start with a map of chances:** how likely each missing person is to be in each spot, from the reports and the kind of ground.
- **Search where it pays best,** not simply where the chance is highest.
- **Learn from finding nothing.** A photo with nobody in it lowers the chance for that spot, by as much as the detector would have been likely to spot them. Then choose again.

"Pays best" means the most people expected for each second of battery:

```
worth of a visit  =  people expected in its photos  ×  chance of spotting them
                     ─────────────────────────────────────────────────────────
                     seconds to climb, fly there, come down and take the photos
```

1. **Keep a map of where people might be.** The area is a grid of 5 × 5 m cells, with a layer for each missing person or group. A report the agent calls "likely" moves 70% of that person into the place it names, and "possible" moves 40%. If reports name several places, they share. The rest stays spread over the whole area, mostly on roofs and dry ground.
2. **List every visit the drone could make.** On the Canoas map that is about 740: the 16 named places, the parts of the large ones, and blocks that cover all the ground in between. Each is considered from 33, 45 and 60 m.
3. **Score them all.** Lower photos spot more of the people in them, and higher ones cover more ground. The chances were [measured on real people](docs/theory.md#what-one-look-is-worth). Ground that was photographed without finding anyone counts for less. If one photo from 33 m shows all of a place that held 70% of a person, an empty photo brings that down to 46%, so the drone soon moves on. [The theory page](docs/theory.md#bayesian-search) has the formula.
4. **Drop any visit that would leave too little battery to get home**, or cut it short.
5. **Fly the best one**, in back-and-forth rows over the place. There is one exception: if a much bigger visit is about to go out of reach, the drone goes there first.
6. **Choose again** after every visit, after every wide photo, and as soon as the agent changes the map. A choice takes a few milliseconds.

For example, 268 seconds into one test flight, the apartment blocks promised the most finds, 0.21, but would have taken 99 seconds. The east side of the U-shaped building promised 0.12 finds in 8 seconds, so the drone went there first.

**This is a greedy algorithm.** Apart from that exception it looks only one visit ahead, so it can miss a better order of visits. The code is in [`choose.py`](src/lookout/drone/choose.py) and [`belief.py`](src/lookout/search/belief.py).

[How it works inside](docs/architecture.md) has the map, the messages, the arithmetic and the rules.

## Setup

Everything except Claude ran on one laptop. These are the settings behind the [final results](#final-results).

| Part | What was used |
|---|---|
| **Computer** | MacBook Air with an Apple M5 chip and 16 GB of memory, for training, the test flights and the small language model |
| **Commander** | Claude Sonnet 5.5 through Anthropic's API, at low effort. It was compared with Qwen3.5 4B, run on the laptop with Ollama (4-bit, 16,384 tokens of context) |
| **Second look** | Claude Sonnet 5.5, also at low effort |
| **Person detector** | RF-DETR Small, fine-tuned with PyTorch on the laptop's GPU: 512 × 512 pixel crops, two at a time, with an update every 16. It reports a person from a score of 0.62 |
| **Ground model** | A small network on top of the detector's image backbone. Colour rules read the satellite picture |
| **Agent loop** | Python, with LangGraph for the loop and MCP for the tools |
| **Simulated drone** | 600 seconds of battery, 30 of them never planned into. 15 m/s in level flight, 6 m/s up and down, and a stop of 2 seconds for each photo |
| **Simulated camera** | 1280 × 960 pixels, 70° wide, pointing straight down. A photo from 33 m shows 46 × 35 m of ground |
| **Search area** | 2.0 × 1.3 km of Canoas at 3.6 cm per pixel, with 16 named places and one no-fly zone |
| **Test missions** | 3 to 6 missing people in each, with field reports that arrive during the flight |

## Fine-tuning

The person detector is RF-DETR Small, a vision model with 32 million parameters that was first trained on everyday photos. From above, people look nothing like that, so it was trained further in two rounds on a MacBook:

| Round | Photos | Crops | Length |
|---|---|---|---|
| 1. Countryside | [HERIDAL](https://doi.org/10.5281/zenodo.5662351), people in open country | 9,403 | 12 epochs, about 9 hours |
| 2. Countryside and city | HERIDAL and [VisDrone](https://github.com/VisDrone/VisDrone-Dataset), people in cities | 19,012 | 5 epochs, about 8 hours |

- **People are tiny.** A typical person is 72 pixels long in a 4000-pixel photo. Shrinking the photo to the model's input would leave 9, so it trains on 512-pixel crops at four scales, which also stand in for different heights.
- **Nearly half the crops show nobody**, because most of what a drone sees is empty ground.
- **The published HERIDAL split leaks.** In this copy, 75 of the 101 test photos are also in the training or validation lists. Lookout keeps the test photos and drops all 150 look-alikes from the training side.

Both models below looked at the same whole photos, with the cut-off set so that both raise the same number of false alarms:

| Test photos | People | False alarms per photo | Found before | Found after | AP50 |
|---|---|---|---|---|---|
| Countryside, 31 photos | 169 | 0.65 | 70% | **86%** | 0.79 to 0.88 |
| City, 517 photos | 10,256 | 0.62 | 28% | **43%** | 0.59 to 0.71 |

- **The 31 countryside photos are the fair ones.** The other 70 test photos seem to show ground that is also in a training or validation photo. On all 101 the detector finds 91%, which is too kind.
- **The gains are clear, their size less so.** Drawing whole places again puts them at 10 to 24 points in the countryside and 9 to 18 in the city (95% ranges).
- **On real people in the flood, no gain has been shown.** With the same number of boxes on the map, the published model and today's spot about as many of the 35 real people. None of the training photos come from a disaster.

**A second model reads the ground from high up**: water, buildings, trees or dry ground. It uses the detector's image backbone with a small new part on top, trained on [FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0), photos of one flood in Texas. It hasn't been shown to beat simple colour rules ([experiment 7](#experiments)).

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

## Experiments

Each one answered a question that decided how the next part was built. For the later ones, what would be counted was written down before the test was run, usually with a pass mark. Some failed theirs.

| | Question | What came out | What it changed |
|---|---|---|---|
| 1 | Is one fixed height enough? | No. With a stand-in detector on a small real map, a plain sweep found 76% of people from 30 m. From 25 m the battery ran out halfway (53%), and from 70 m people were too small (31%) | The drone changes height as it searches |
| 2 | Should the language model give flight orders? | No. In 11 flights its orders overrode the search maths in 95 of 156 decisions, 24 times to send the drone back to the place it had just been sent† | Rebuilt: the agent reads, code flies |
| 3 | How much is reading worth? | A lot. The drone photographed 1.0 of 12 people with nobody reading, 4.0 with keyword rules and 9.1 with perfect reading† | The agent has one job, reading |
| 4 | Can a model check doubtful spots? | Claude can: it kept 80% of the real people and passed about 7% of everything else. A small local model called 9 to 17 of 19 other things a person† | Claude takes the second look |
| 5 | Does the second look help on real people? | Yes. In one photo from 33 m, the share of real residents spotted rose from 11–15% to 30–35% | It is switched on, and the search is planned with these rates |
| 6 | Would training on computer-made people help? | No. The detector learned the drawing: it spotted 95% of drawn people, up from 42%, but fewer real ones in shrunk photos, 59% instead of 75%† | Dropped, though it would have made the missions look better |
| 7 | Does a trained model read the ground better than colour rules? | No. It was right on 51 of 67 spots in drone photos against 54, and on 23 of 52 in the satellite picture against 46† | Rules read the satellite picture, the model only the drone's photos |
| 8 | Do the computer-made people pass for real? | No. A model shown one of each picked out the drawn one 70% of the time. The mark was 60%, and guessing gives 50% | Real residents set the search's numbers |
| 9 | Which commander gets the drone to more people? | Claude, level with perfect reading | [Final results](#final-results) |

† From working files that are not in this repository. The [design log](docs/design-log.md) and [the story of how it was built](docs/development.md) have the details. Every other result on this page is printed by a script in [`experiments/`](experiments/README.md), except the first, which a command in [the theory page](docs/theory.md#3-the-sweep-and-its-limit) prints.

## Trade-offs

Every choice below had an alternative. Where both were tried, the numbers are given. The others were decided on paper.

### Architecture

| We chose | Instead of | Because | What it costs |
|---|---|---|---|
| **The agent reads, code flies** | The agent giving flight orders, as in the first version | Its orders overrode the search maths in 95 of 156 decisions, 24 times to send the drone back to where it had just been sent† | It can't point at a spot that is far from any named place |
| **One job for the agent** | Letting it also choose each stop of the flight | A small model that also gave orders read 3 of 16 reports correctly, instead of 12†. And with perfect reading, code alone already got 9.1 of 12 people into a photo† | The search maths looks only one stop ahead, and the agent can't correct that |
| **The drone never waits for the agent** | Hovering until the answer comes | Hovering uses up the same ten minutes of battery | An answer can be out of date by the time it arrives |
| **A case file in which every line names its report** | Letting the model keep notes in its own words | One wrong report can be undone without touching the rest, and code can check every line | The agent can only say what the form has room for |
| **Only the rescue team can close a case** | Believing the agent when it says "safe" | It once marked two missing brothers as safe because a report said other children were† | A real rescue counts only once it is in the team's records |
| **No approval step in flight** | A person confirming each change | Waiting for a person uses up the battery. People can still send reports or call the drone back at any time | A wrong reading costs search time |
| **An MCP server between the agent and the search** | Calling the Python functions directly | Every check sits in one place, and any MCP client could take command | One more layer, which Lookout's own loop could do without |
| **Keyword search in the team's notes** | Embeddings and a vector database | The notes are three short files | A question can miss a note that uses other words |

### Models

| We chose | Instead of | Because | What it costs |
|---|---|---|---|
| **Claude Sonnet 5.5 as the commander** | Qwen3.5 4B, a small model on the laptop | The drone reached 15 of 19 reported people instead of 5, and a decision took 3.5 seconds instead of 24.5 | About $0.22 a mission, and it needs a connection |
| **A strict detector and a second look** | A loose cut-off, which misses fewer people | A looser detector, trained on countryside photos alone, spotted 39–48% of real people in one photo, but also put 52 boxes on other things in an area smaller than five football pitches. The strict one with the second look spots 30–35%, and made no such mistake there | $0.05 to $0.10 a flight. Small cut-outs leave the drone. People the detector gives next to no score are still missed |
| **Two heights, with a model for each** | One fixed height | From 120 m, water and roofs are clear but a person is 13 pixels long. From 33 m a person is 47 pixels long, but a photo covers only 46 × 35 m | Climbing and descending use battery |
| **Colour rules for the satellite picture** | The trained ground model | The rules were right on 46 of 52 spots, the model on 23† | They were written by hand, so another city may need new ones |
| **Training on real photos only** | Adding computer-made people | With them, the detector spotted 95% of drawn people instead of 42%, but only 59% of real ones in shrunk photos instead of 75%† | A lower score on these missions than it could have had |

### Experiments

| We chose | Instead of | Because | What it costs |
|---|---|---|---|
| **Computer-made missing people** | Photos of real victims | The answers are known, and nobody real is placed in a disaster | They are easier to spot than real people: 21% in one photo from 33 m, against 11–15% |
| **Generated missions that nobody had read** | The six written by hand | Three of those had shaped the design, so testing on them would flatter it | The reports come from phrase lists. When calls were written in free words, the agent named the right place for 67% |
| **Stopping after seven missions** | All 50, as planned | All 50 would have needed the laptop for about 12 hours. Every commander flew the same seven, so the comparison is still fair | Wide ranges: Claude's lead over the rules is somewhere between 14 and 68 points |
| **31 clean test photos** | All 101 | The other 70 seem to show ground from the training or validation photos. With them the score is 91%, not 86% | With so few photos, the gain is only known to be 10 to 24 points |
| **An AI model counting the real people** | A person counting them | It could count 84 squares, picked at random, without seeing the detector's answers | 35 people is a small sample, and no person has checked most of it |

All the models are set in one file, [`models.toml`](models.toml), so any of them can be swapped and compared on the same missions.

## Final results

Seven test missions on the Canoas map, each flown once by five different commanders. Everything else was the same: the map, the battery, the vision models and the second look. The missions were generated and fixed before any of these flights.

| Who reads the reports | People a report placed, reached with a low photo | Missing people found |
|---|---|---|
| **Claude Sonnet 5.5** | **15 of 19** | **11 of 26** |
| A script that already knows what every report means | 15 of 19 | 11 of 26 |
| Keyword rules, no language model | 9 of 19 | 8 of 26 |
| Qwen3.5 4B, a small model on a laptop | 5 of 19 | 4 of 26 |
| Nobody: the drone searches on its own | 2 of 19 | 2 of 26 |

The first column is what the commander controls: whether the drone went to the right place. "Found" means the drone reported a position within 2 m of the person, so it also depends on the detector.

**What works**

- **Claude did exactly as well as the script that knows the answers, on every mission.** Its lead over the keyword rules is 39 points (90% range 14 to 68), and over the small model 44 points (20 to 69).
- **Code catches dangerous mistakes.** The worst one is to call off the search for someone who is still missing. Claude closed four cases, all correctly. The small model twice tried to close a case on a report that wasn't about a rescue, and code refused both.
- **Code can't catch everything.** The small model called a place empty 10 times, not counting repeats, and 8 of those times no report had said so. Claude did that 6 times, all correctly.

**What doesn't work yet**

- **A photo is not a find.** Over all the flights, 14 times somebody was in a low photo and still not found. In 11 of them the detector gave them next to no score, so there was no spot for the second look to check.
- **People nobody reports are almost never found.** Claude got one of those seven people into a photo, and found none. The drone photographs only about 3% of the area from low down, so without a report it needs luck.
- **There are about five false alarms a flight.** About half are things the detector was sure of, such as litter and street lamps, and those get no second look†. A few look like real people who are missing from the list of residents.
- **Real callers will be harder to read.** The test reports come from phrase lists. When another model wrote calls in its own words from pictures of the map, the agent named the right place for 67% of them.

**How far to trust this**

- **Seven missions is a pilot.** Fifty are ready. Claude's lead over the rules, the small model and nobody is large enough to show with seven, but its exact size is not known.
- **The small model lost one mission to time-outs.** It stopped answering before take-off, so that drone flew with nobody reading. (Since then, the keyword rules take over when a model stops answering.) Without that mission, Claude still leads it by 35 points (14 to 58) in reaching people, but its lead in people found is too small to be sure of.
- **The code has changed since these flights.** A [code review](docs/design-log.md#21-corrections-after-a-code-review-23-december) corrected how the drone handles people side by side and spots it had ruled out. A new run would give other numbers.

## Limits

- **The flights are simulated.** The map is real, but the ground is flat, there is no wind, the camera always points straight down, and nobody moves.
- **Nobody is missing in the water.** The ground model can't yet tell where the water's edge is, so nobody could be placed there realistically.
- **The simulated camera is small.** It takes photos of 1.2 megapixels. The countryside photos the detector learned from have 12, so a real drone could see far more ground in one photo.
- **The count of real people was made by an AI model.** Claude Fable 5.2 counted 35 residents on the map and judged which of the detector's boxes were people. It worked blind, without knowing which model had made a box or what Claude Sonnet had said. But no person has checked most of its work.
- **It has never flown on a real drone.** This is a research project and isn't ready for a real rescue.

**What's next**

1. **Give every sighting a second look**, including the ones the detector is sure of.
2. **Cover more ground.** People nobody has reported can only be found on ground that gets photographed, and one flight covers about 3% of the map. A bigger camera isn't enough. In [flights without the detector](docs/design-log.md#23-photographing-more-ground-set-25-december-before-running-result-at-the-end), 12 megapixels should spot one more person every four or five flights, nearly all of them people a report already mentions, with about three times the false alarms. A second battery or drone has not been tried.
3. **Train the detector on flood photos**, including the litter, street lamps and dead trees it takes for people.
4. **Fly all 50 test missions**, with and without the second look.
5. **Have a person mark the real residents**, to replace the AI model's count.
6. **Help the agent match a caller's words to a place on the map**, which is where reading fails today.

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

**The trained weights are not in this repository.** Without them, the page uses a stand-in detector that knows where the people are and misses small ones at a set rate, and hand-written colour rules for the ground. [Fine-tuning](#fine-tuning) shows how to train the detector.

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
