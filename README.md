# Lookout

**A simulated search drone for floods. Claude reads the field reports and says who might be where. Code flies the drone, and a trained vision model on board finds the people.**

![The live page: the drone's path over flooded streets, its camera, and the mission log](docs/live-page.jpg)

<sub>One of the recorded test flights over Mathias Velho in Canoas, Brazil, with Claude Sonnet 5.5 in command. A family sent word that they were in the park with the football pitches. Claude made the park their target, and 80 seconds later the drone found all three on a roof there. The imagery is real, from the May 2024 flood. The missing people are computer-made. Drone photos: São Paulo fire service (CBPMESP) via [OpenAerialMap](https://openaerialmap.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Satellite picture: Maxar Open Data Program, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Both cropped, with the mission drawn on top.</sub>

## The problem

A neighbourhood is flooded and several people are missing. There is one drone with ten minutes of battery, enough to photograph about 3% of the ground from low down. Reports keep arriving, and some are vague, late or wrong.

**Which 3%?**

A fixed back-and-forth sweep ignores the reports. A person could read them, but not while also flying, watching the camera and counting the battery. Lookout splits the work: Claude does the reading, and code does everything that has to be fast or exact.

## Results

Seven test missions on the Canoas map, each flown once by five different commanders. Everything else was the same: the map, the battery, the vision models and the second look described below. The missions were generated and fixed before any of these flights.

| Who reads the reports | People a report placed, reached with a low photo | Missing people found |
|---|---|---|
| **Claude Sonnet 5.5** | **15 of 19** | **11 of 26** |
| A script that already knows what every report means | 15 of 19 | 11 of 26 |
| Keyword rules, no language model | 9 of 19 | 8 of 26 |
| Qwen3.5 4B, a small model on a laptop | 5 of 19 | 4 of 26 |
| Nobody: the drone searches on its own | 2 of 19 | 2 of 26 |

The first column is what the commander controls: whether the drone went to the right place. "Found" means the drone reported a position within 2 m of the person, so it also depends on the detector.

**What works**

- **Claude's reading was as good as it could be here.** On every mission it did exactly as well as the script that knows the answers. Its lead over the keyword rules is 39 points (90% range 14 to 68), and over the small model 44 points (20 to 69).
- **Code catches dangerous mistakes.** The worst one is to call off the search for someone who is still missing. Claude closed four cases, all correctly. The small model twice tried to close a case on a report that wasn't about a rescue, and code refused both. Code can't catch everything: the small model called a place empty 10 times, not counting repeats, and 8 of those times no report had said so. Claude did that 6 times, all correctly.
- **It is cheap and quick.** Claude took 3.5 seconds a decision and cost about $0.22 a mission, second look included. The small model took 24.5 seconds.
- **Fine-tuning improved the detector.** With the same number of false alarms, it finds 86% of people in countryside photos instead of 70%, and 43% in city photos instead of 28% ([details](#the-person-detector)).

**What doesn't work yet**

- **People nobody reports are almost never found.** Claude got one of those seven people into a photo, and found none.
- **A photo is not a find.** Over all the flights, 14 times somebody was in a low photo and still not found. In 11 of them the detector saw nothing at all, so there was no spot for the second look to check.
- **Real people in the flood are still hard to spot.** In one photo from 33 m, the detector spots 11 to 15% of them. The second look raises that to 30 to 35%. This comes from 35 real people on the map, counted by an AI model, not by a person.
- **The missing people are easier than real ones.** The detector spots 21% of the computer-made people in one photo from 33 m, against 11 to 15% of the real ones. When another AI model saw a real and a drawn person side by side, it picked out the drawn one 70% of the time.
- **Real callers will be harder to read.** The test reports come from phrase lists. When another model wrote calls in its own words from pictures of the map, Claude named the right place for 67% of them.
- **There are about five false alarms a flight.** Some of these may be residents nobody has marked on the map yet.
- **The small model lost one mission to time-outs.** It stopped answering before take-off, so that drone flew with nobody reading. (Since then, the keyword rules take over when a model stops answering.) Without that mission, Claude still leads it by 35 points (14 to 58) in reaching people, but its lead in people found is too small to be sure of.
- **Seven missions is a pilot.** Fifty are ready. The gaps between commanders above are large enough to show with seven, but their exact size is not known. A [code review](docs/design-log.md) after these flights also changed how the drone handles two people side by side and spots it had ruled out, so a new run would give other numbers.

The script and the printed result behind each of these numbers are in [`experiments/`](experiments/README.md), with the records they come from. Only the detector's boxes on the two photo datasets are left out.

## How it works

```mermaid
flowchart TB
    T["<b>Rescue team</b><br/>sends reports, knows who has been rescued"]
    A["<b>Claude, the commander</b><br/>keeps the case file: who is missing,<br/>and where each report puts them"]
    J["<b>Claude, the second look</b><br/>is this a person?"]
    subgraph drone ["On the drone"]
        C["<b>Search planner and autopilot</b> (code)<br/>where is a find most likely per second?<br/>always keeps enough battery to get home"]
        H["<b>High-altitude model</b><br/>water, buildings, trees or dry ground?"]
        L["<b>Low-altitude model</b><br/>where are the people?"]
    end
    T -- "reports" --> A
    A -- "people and places" --> C
    C -- "what was searched and seen, in words" --> A
    H --> C
    C -- "takes the photos" --> H
    C -- "takes the photos" --> L
    L -- "clear sightings" --> C
    L -- "cut-outs of doubtful spots" --> J
    J -- "yes or no" --> C
    C -- "every sighting" --> T
```

1. **Claude reads each report and updates a case file**: who is missing, what they wear, where each report puts them, and which places are ruled out. Every line names the report it rests on, so it can be undone if that report turns out to be wrong. Code checks every line and refuses the ones that break a rule.
2. **Code turns the case file into a search map** and scores every place by how many people it expects to find there per second of battery. A fair chance next door can beat a good one far away.
3. **The drone looks from two heights.** One wide photo from 120 m shows what covers the ground, so it doesn't search open water for someone on a roof. Low photos, from 33 to 60 m, show people.
4. **Doubtful spots get a second look.** The detector scores everything it sees. Clear sightings count at once. Spots it is half sure about are cut out, 4 × 4 m each, and Claude says whether they are people.
5. **A sighting is evidence, not a find.** Most people the drone sees are residents. Code works out how likely each one is to be somebody missing, and every sighting goes to the rescue team. Only a rescue in the team's own records closes a case.
6. **Claude hears what came of it.** When a visit ends or someone likely is seen, it gets another turn to think.

**In the air, the drone never waits for Claude.** If an answer is slow, wrong or missing, the drone carries on with the best search it can work out by itself, and it always comes home.

In the mission "Canoas: conflicting reports", for example, a resident is certain that two missing boys are at one building. A minute and a half later, the rescue base says those were other children. Claude has to undo the resident's report and go back to an earlier tip from the boys' teacher, without marking the boys as safe.

## Design choices

| Choice | Why | What it costs |
|---|---|---|
| **Claude names people and places, code does the sums and the flying** | Language models read well and calculate badly. Claude has no tool that flies the drone, so a wrong answer can waste battery but can't lose the drone. | It can't point at a spot that is far from any named place. |
| **Only small cut-outs leave the drone** | Finding people has to keep up with the flight and work over a weak link. A cut-out is a few thousand pixels, and Claude can tell most of the doubtful ones apart. | It misses people the detector gave no score at all. |
| **Only the rescue team can close a case** | Marking the wrong person as safe ends the search for them. | A real rescue counts only once it is in the team's records. |
| **Two heights, two models** | High up, a person is a few pixels but a flooded street is obvious. Low down it is the other way round. | Climbing and descending use battery. |
| **No approval step in flight** | Waiting for a person would use up the battery. People can still send reports or call the drone back at any time. | A wrong reading costs search time. |
| **Models set in one file** | [`models.toml`](models.toml) swaps the commander, the second look and both vision models without touching code, so they can be compared on the same missions. | Each model needs its own testing. |

The commander is one agent: a [LangGraph](https://github.com/langchain-ai/langgraph) loop that reaches the search through an [MCP](https://modelcontextprotocol.io) server with three tools. It can wait for news, update the search, and look up the team's guidance notes before take-off. Each step is one call to the model, and the answer is a form.

- **[How it works inside](docs/architecture.md)** has the map, the messages, the arithmetic and the rules.
- **[The theory behind it](docs/theory.md)** covers search theory, camera geometry, the detector and measuring.
- **[How it was built](docs/development.md)** tells the story in six stages, from the first simulator to the benchmark.
- **[The design log](docs/design-log.md)** is the full record: what was tried, the pass marks set beforehand, and what failed.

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

Then open the live page at http://127.0.0.1:8765, pick a mission and launch. You can send your own reports during the flight, mark one as a rescue, and see what Claude makes of them.

```bash
.venv/bin/lookout watch
```

**Without a Claude account**, the page starts with the keyword rules and no second look, which is free. An open model works too, through a local server such as [Ollama](https://ollama.com), with the model named in `models.toml`.

**The trained weights are not in this repository.** Without them, the page uses a stand-in detector that knows where the people are and misses small ones at a set rate, and hand-written colour rules for the ground. The next section shows how to train the detector.

To run the tests: `.venv/bin/pip install -e ".[agent,dev]" && .venv/bin/pytest`. Tests that need a map you haven't downloaded are skipped.

## The person detector

The detector is RF-DETR Small, fine-tuned in two steps: first on [HERIDAL](https://doi.org/10.5281/zenodo.5662351) (people in open countryside), then on a mix of HERIDAL and [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) (people in cities). Training took about 17 hours on a MacBook.

"Before" is RF-DETR Small as published, trained on everyday photos. Both looked at the same photos, with the cut-off set so that both raise the same number of false alarms:

| Test photos | People | False alarms per photo | Found before | Found after | AP50 |
|---|---|---|---|---|---|
| Countryside, 31 photos | 169 | 0.65 | 70% | **86%** | 0.79 to 0.88 |
| City, 517 photos | 10,256 | 0.62 | 28% | **43%** | 0.59 to 0.71 |

- **The 31 countryside photos are the fair ones.** HERIDAL has 101 test photos, but the other 70 seem to show ground that is also in a training or validation photo. On all 101 the detector finds 91%, which is too kind.
- **The gains are clear, their size less so.** Drawing whole places again puts them at 10 to 24 points in the countryside and 9 to 18 in the city (95% ranges).
- **On real people in the flood, no gain has been shown.** With the same number of boxes on the map, the published model and today's spot about as many of the 35 real people. None of the training photos come from a disaster.
- **The cut-off is strict.** Missing people are rare, and most of the ground is a chance for a false alarm. Trained on countryside photos alone and with a loose cut-off, the detector spots 39% of the real people from 33 m, but also puts 52 boxes on things that aren't people in an area smaller than five football pitches. Today's detector puts none there. The second look recovers part of the difference.

```bash
.venv/bin/pip install -e ".[detector]"
# unzip HERIDAL (8.3 GB) into data/heridal/ and VisDrone-DET train (1.6 GB) into data/visdrone/
.venv/bin/lookout crops    # split without copied photos, then 512 px crops
.venv/bin/lookout train    # countryside, writes runs/detector/
.venv/bin/lookout mix      # adds city crops
.venv/bin/lookout train --crops data/mixed --start runs/detector/checkpoint_best_total.pth --epochs 5 --out runs/detector-mixed
.venv/bin/lookout eval runs/detector-mixed/checkpoint_best_total.pth --on visdrone
```

- **The published HERIDAL split leaks.** In this copy, 75 of the 101 test photos are also in the training or validation lists. Lookout keeps the test photos and drops all 150 look-alikes from the training side. That removes the copies but not the neighbours, which is why only 31 photos count above.
- **People are tiny.** A typical person is 72 pixels long in a 4000-pixel photo. Shrinking the photo to the model's input would leave 9, so training uses crops at several scales.
- **Scoring uses whole photos**, so false alarms on empty ground count.

## What this does not show

- **It is a simulation.** Flat ground, no wind, a level camera, and people who stay still.
- **The missing people are not real.** They are 3D figures lit to match the map, so the answers are known and nobody real is placed in a disaster. None of them are in the water, because the ground model isn't reliable enough at the water's edge to place them there.
- **AI made the answer keys for real people.** Claude Fable 5.2 counted the residents and judged the detector's boxes without seeing what the detector or Claude Sonnet had said. No person has checked most of them.
- **The high-altitude model hasn't been shown to beat simple rules.** It was trained on [FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0), flood photos from one storm in Texas. It reads the drone's wide photos. Hand-written colour rules read the satellite picture, where the model did worse.
- **This is a research project, not rescue equipment.**

## What's next

1. Fly all 50 test missions, and the same ones without the second look.
2. Have a person mark the real residents, to replace the AI-made answer key.
3. Help Claude match a caller's words to a place on the map, which is where reading fails today.

## Built on

- **Search theory.** The chance of success is the chance someone is there times the chance of spotting them. This goes back to [Koopman's wartime work](https://www.informs.org/Explore/History-of-O.R.-Excellence/Documents/Bernard-O.-Koopman-Search-and-Screening-1946), and rescue teams still plan with it.
- **Fly high, then go low where unsure.** [van Essen et al.](https://arxiv.org/abs/2504.02473) do this to find objects in farm fields, and [Meera et al.](https://arxiv.org/abs/1902.10182) trade coverage against sensor quality under a time limit.
- **Reports that may be wrong.** [Wakayama and Ahmed](https://arxiv.org/abs/2110.09621) argue that people can't be treated as oracles when a robot uses what they say.
- **Language models as readers, not planners.** [Kambhampati et al.](https://arxiv.org/abs/2402.01817) argue that they can't plan alone but help inside a framework that checks them. [LMPath](https://arxiv.org/abs/2605.13782) uses them to say where a target is likely, and leaves the path to a planner.
- **Limits the model can't cross.** [Cleland-Huang et al.](https://arxiv.org/abs/2505.23576) put guardrails around language models on rescue drones.

## Credits

| What | Source | Licence |
|---|---|---|
| Canoas drone map | São Paulo fire service (CBPMESP) via OpenAerialMap | CC BY 4.0 |
| Canoas satellite picture | Maxar Open Data Program | CC BY-NC 4.0, so not for commercial use |
| Mitzpe Ramon drone map | Ecophysiology Group via OpenAerialMap | CC BY 4.0 |
| HERIDAL photos | Božić-Štulić et al. | CC BY 3.0 |
| FloodNet photos | Rahnemoonfar et al. | CDLA-Permissive 1.0 |
| VisDrone photos | AISKYEYE team, Tianjin University | None stated, so this repository includes no VisDrone photos |

## Layout

```
models.toml        which model commands, which ones look, and which one takes the second look
missions/          maps, missions, field reports and guidance notes; heldout/ has the 50 test missions
src/lookout/
  agent.py         the LangGraph loop
  step.py          what the commander reads in one step
  casefile.py      what it answers: people, targets, ruled-out places, each with its source
  planners.py      the models that can command: Claude, open models or keyword rules
  drone_server.py  the MCP server: wait for news, update the search, search the notes
  intel.py         field reports and keyword search
  onboard.py       everything the drone does by itself
  choose.py        which visit finds the most people per second
  belief.py        where people are expected
  scout.py, ground.py    high-altitude model: colour rules and the trained one
  detect.py, detector.py low-altitude model: the stand-in and the trained one
  judge.py         the second look: cut-outs of doubtful spots, judged by Claude
  heridal.py, visdrone.py, floodnet.py, evaluate.py    training data and scoring
  sim.py, scene.py, bigmap.py, figures.py    drone, battery, maps and drawn people
  replay.py        recorded flights as a page of plain files
  scenarios.py, heldout.py, scoring.py       missions, how the test ones are made, what counts as found
  situations.py    the commander's own test set, without a flight
  live.py, web/    the live page
evals/             37 written situations with fixed answers, for testing a commander
experiments/       the script and the record behind every number above
docs/              how it works inside, the theory, how it was built, and the design log
tests/
```
