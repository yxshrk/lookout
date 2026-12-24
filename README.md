# Lookout

**A simulated search drone for floods. An agent reads the field reports and says who might be where. Code flies the drone, and a trained vision model on board finds the people.**

![The live page: the drone's path over flooded streets, its camera, and the mission log](docs/live-page.jpg)

<sub>One of the recorded test flights over Mathias Velho in Canoas, Brazil, with the agent running on Claude Sonnet 5.5. A family sent word that they were in the park with the football pitches. The agent made the park their target, and 80 seconds later the drone found all three on a roof there. The imagery is real, from the May 2024 flood. The missing people are computer-made. Drone photos: São Paulo fire service (CBPMESP) via [OpenAerialMap](https://openaerialmap.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Satellite picture: Maxar Open Data Program, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Both cropped, with the mission drawn on top.</sub>

- **The agent reads the reports well.** In seven test missions, running on Claude Sonnet 5.5, it got the drone to 15 of the 19 people a report had placed, level with a script that already knew the answers. Keyword rules got it to 9.
- **Fine-tuning made the detector better.** It finds 86% of people in countryside photos instead of 70%, and 43% in city photos instead of 28%, with no more false alarms.
- **Finding people is still hard.** With the agent in command, the drone found 11 of the 26 missing people. Of the other 15, 10 never got into a low photo, and 5 did but were not found.

**On this page:** [The project](#the-project) · [Architecture](#architecture) · [Fine-tuning](#fine-tuning) · [Experiments](#experiments) · [Trade-offs](#trade-offs) · [Final results](#final-results) · [Limits](#limits) · [Try it](#try-it) · [The code](#the-code)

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

[How it works inside](docs/architecture.md) has the map, the messages, the arithmetic and the rules.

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
.venv/bin/pip install -e ".[detector]"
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

| Choice | What it buys | What it costs |
|---|---|---|
| **The agent names people and places, code does the sums and the flying** | Language models read well and calculate badly. The agent has no tool that flies the drone, so a wrong answer can waste battery but can't lose the drone | It can't point at a spot that is far from any named place |
| **Claude, not a small model on the laptop** | 15 of 19 people reached instead of 5, at 3.5 seconds a decision instead of 24.5 | About $0.22 a mission, and it needs a connection |
| **A strict detector** | No false boxes on the squares of the flood map that were checked | It spots only 11–15% of real people in one photo from 33 m. The version trained on countryside photos alone, with a loose cut-off, spotted 39–48%, but also put 52 boxes on things that aren't people, in an area smaller than five football pitches |
| **A second look at small cut-outs** | Wins back many of the people a strict detector drops, without sending whole photos over a weak link | $0.05 to $0.10 a flight, and it can't help with people the detector gave next to no score |
| **Two heights, two models** | From high up a flooded street is obvious but a person is a few pixels. Low down it is the other way round | Climbing and descending use battery |
| **Only the rescue team can close a case** | Marking the wrong person as safe would end the search for them | A real rescue counts only once it is in the team's records |
| **No approval step in flight** | Waiting for a person would use up the battery. People can still send reports or call the drone back at any time | A wrong reading costs search time |
| **Computer-made missing people** | The answers are known, and nobody real is placed in a disaster | They are easier to spot than real people: 21% in one photo from 33 m, against 11–15% |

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
- **People nobody reports are almost never found.** Claude got one of those seven people into a photo, and found none.
- **There are about five false alarms a flight.** Some of these may be residents nobody has marked on the map yet.
- **Real callers will be harder to read.** The test reports come from phrase lists. When another model wrote calls in its own words from pictures of the map, the agent named the right place for 67% of them.

**How far to trust this**

- **Seven missions is a pilot.** Fifty are ready. Claude's lead over the rules, the small model and nobody is large enough to show with seven, but its exact size is not known.
- **The small model lost one mission to time-outs.** It stopped answering before take-off, so that drone flew with nobody reading. (Since then, the keyword rules take over when a model stops answering.) Without that mission, Claude still leads it by 35 points (14 to 58) in reaching people, but its lead in people found is too small to be sure of.
- **The code has changed since these flights.** A [code review](docs/design-log.md#21-corrections-after-a-code-review-23-december) corrected how the drone handles people side by side and spots it had ruled out. A new run would give other numbers.

## Limits

- **It is a simulation.** Flat ground, no wind, a level camera, and people who stay still. None of the missing are in the water, because the ground model isn't reliable enough at the water's edge to place them there.
- **AI made the answer keys for real people.** Claude Fable 5.2 counted the 35 residents and judged the detector's boxes, without seeing what the detector or Claude Sonnet had said. No person has checked most of them.
- **This is a research project, not rescue equipment.**

**What's next**

1. Fly all 50 test missions, and the same ones without the second look.
2. Have a person mark the real residents, to replace the AI-made answer key.
3. Help the agent match a caller's words to a place on the map, which is where reading fails today.

## Try it

You need Python 3.11 or newer. Run everything from the project folder.

```bash
git clone https://github.com/yxshrk/lookout && cd lookout
python3 -m venv .venv && .venv/bin/pip install -e ".[agent]"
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

To run the tests: `.venv/bin/pip install -e ".[agent,dev]" && .venv/bin/pytest`. Tests that need a map you haven't downloaded are skipped.

## The code

Every folder in [`src/lookout`](src/lookout) is one part of the diagram above, or what is needed to train and test it.

| Folder | What is in it |
|---|---|
| [`agent/`](src/lookout/agent) | The loop, what it reads, the case file it writes, the models that can run it, and the MCP server |
| [`drone/`](src/lookout/drone) | The search map, the planner, and what the drone does by itself |
| [`vision/`](src/lookout/vision) | The high-altitude and low-altitude models, and the second look |
| [`training/`](src/lookout/training) | Training data for the vision models, and how the detector is scored |
| [`simulator/`](src/lookout/simulator) | The drone, its battery and camera, the maps, the drawn people, the missions and the scoring |
| [`web/`](src/lookout/web) | The live page, and recorded flights to replay |

**To follow one flight through the code, read these in order:**

1. [`agent/loop.py`](src/lookout/agent/loop.py): wait for news, think, update the search.
2. [`agent/step.py`](src/lookout/agent/step.py): the instructions, and the message the agent reads.
3. [`agent/casefile.py`](src/lookout/agent/casefile.py): the form it answers with, and the checks on every line.
4. [`agent/drone_server.py`](src/lookout/agent/drone_server.py): the MCP server, the agent's only way to the search.
5. [`drone/onboard.py`](src/lookout/drone/onboard.py): the flight itself, with the search map in [`belief.py`](src/lookout/drone/belief.py) and the choice of the next visit in [`choose.py`](src/lookout/drone/choose.py).
6. [`vision/judge.py`](src/lookout/vision/judge.py): the second look at doubtful spots.

<details>
<summary><b>What is in each file</b></summary>

```
models.toml           which model commands, which ones look, and which one takes the second look
missions/             maps, missions, field reports and guidance notes; heldout/ has the 50 test missions
src/lookout/
  cli.py              the command line
  models.py           puts the models named in models.toml into their places
  agent/
    loop.py           the LangGraph loop
    step.py           what the commander reads in one step
    casefile.py       what it answers: people, targets, ruled-out places, each with its source
    planners.py       the models that can command: Claude, open models or keyword rules
    drone_server.py   the MCP server: wait for news, update the search, search the notes
    intel.py          field reports and keyword search
    situations.py     the commander's own test set, without a flight
  drone/
    onboard.py        everything the drone does by itself
    choose.py         which visit finds the most people per second
    belief.py         where people are expected
    strategies.py     the plain back-and-forth sweep
  vision/
    scout.py          high-altitude model: colour rules
    ground.py         high-altitude model: the trained one
    detect.py         low-altitude model: the stand-in
    detector.py       low-altitude model: the trained one
    judge.py          the second look: cut-outs of doubtful spots, judged by Claude
  training/
    heridal.py        people in open country
    visdrone.py       people in cities
    floodnet.py       what covers the ground in a flood
    evaluate.py       scores a detector on labelled photos
  simulator/
    sim.py            the drone, its camera and its battery
    scene.py          the ground it flies over, and where the people are
    bigmap.py         maps too large for memory, and satellite pictures
    figures.py        drawn people
    scenarios.py      missions read from files
    heldout.py        how the 50 test missions are made
    scoring.py        what counts as found
    mission.py        plain sweeps over many scenes
    render.py         a plain sweep drawn on the map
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
