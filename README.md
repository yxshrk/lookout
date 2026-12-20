# Lookout

**An autonomous search drone. It spots people on board in real time, while an AI agent turns incoming field reports into where to look next.**

![The live page: the drone's path over flooded streets, its camera, and the mission log](docs/live-page.jpg)

<sub>A simulated mission over Mathias Velho in Canoas, Brazil, during the May 2024 flood, flown here by the fixed rules. The drone has just found a man in blue that a caller reported on "a big rusty metal roof". The imagery is real and the missing people are computer-made. Drone photos: São Paulo fire service (CBPMESP) via [OpenAerialMap](https://openaerialmap.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Satellite picture: Maxar Open Data Program, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Both cropped, with the mission drawn on top.</sub>

## The problem

A neighbourhood is flooded and several people are missing. There is one drone with ten minutes of battery, and more ground than it can cover. Reports keep arriving, and some are vague, outdated or wrong.

**Where should the drone look next?**

A fixed back-and-forth sweep ignores the reports. A person could read them, but not while also flying, watching the camera and counting the battery. Lookout splits that work: fast, exact jobs run on the drone, and an agent does the reading.

## How it works

```mermaid
flowchart TB
    R["Field reports and guidance"] --> A
    A["<b>Agent on the ground</b><br/>reads the news, decides, gives orders, waits"]
    A <-- "MCP: places, scores and numbers, never photos" --> C
    subgraph drone [" "]
        C["<b>On the drone</b><br/>search maths, autopilot and safety rules"]
        C <--> H["<b>High-altitude model</b><br/>water, buildings, trees, dry ground"]
        C <--> L["<b>Low-altitude model</b><br/>finds people"]
    end
```

1. **Look from high up.** The drone flies long hops at 120 m. One wide photo there shows what covers the ground, so it doesn't search open water for someone on a roof.
2. **Go down where it pays.** Code scores every place by how many people it expects to find per second of battery, then picks the best. A fair chance next door can beat a good one far away.
3. **Check anything doubtful.** A clear detection is reported, a weak one is ignored, and the drone goes lower for anything in between.
4. **Change course when news arrives.** The agent reads each report, decides which places it makes more or less likely and how far to trust it, and drops reports that turn out wrong. It can also send the drone somewhere at once.
5. **Always come home.** The drone keeps enough battery to get back, whatever the agent says.

**Once in the air, the drone never waits for the agent.** If the agent is slow, wrong or cut off, the drone carries on with the best search it can work out by itself.

In "Canoas: conflicting reports", for example, a resident is certain that two missing boys are at one building. A minute and a half later, the rescue base says those were other children. The agent has to undo the resident's report and go back to an earlier tip from the boys' teacher.

## Design choices

| Choice | Why | What it costs |
|---|---|---|
| **The agent names places, code does the sums** | Language models read well and calculate badly. The agent can't make up coordinates. It picks a named place, or the ground right beside one. | It can't send the drone to a spot that is far from any named place. |
| **Photos stay on the drone** | Spotting people has to keep up with the flight and work over a weak link. Text is small enough to send. | The agent can't check a sighting with its own eyes. |
| **Two heights, two models** | High up, a person is a few pixels but a flooded street is obvious. Low down it is the other way round. | Climbing and descending use battery, so each high look has to earn its place. |
| **No approval step in flight** | Waiting for a person would use up the battery. People can still send reports or call the drone back at any time. | A bad order costs search time. The safety rules make sure it can't cost the drone. |
| **Keyword search over the notes** | There are a few dozen short texts, and a report typed in mid-flight is searchable at once. No embedding server is needed. | It misses synonyms. |
| **Models set in one file** | [`models.toml`](models.toml) swaps the commander and both vision models without touching code, so they can be compared on the same missions. | Each model needs its own testing. |

The agent is a [LangGraph](https://github.com/langchain-ai/langgraph) loop that reaches the world only through two [MCP](https://modelcontextprotocol.io) servers: one for the drone, one for reports and guidance. The commander can be Claude, an open model on your own machine or a GPU server, or a set of fixed rules with no language model. The fixed rules are the bar the others have to beat.

**[The theory behind Lookout](docs/theory.md)** covers the search maths, camera geometry, detector and measuring in more depth.

## Results so far

**These are early flights, not a benchmark.** Each cell is one or two flights with the same map and battery.

With a **simulated** detector, which shows how well each commander chooses where to look:

| Canoas mission | Drone alone | Fixed rules | Qwen3.5 4B on a laptop |
|---|---|---|---|
| People on the roofs | 0 of 3 | 1 of 3 | **2 of 3** |
| Conflicting reports | 0 of 5 | 0 of 5 | **1 of 5** |
| Hardly any clues | 1 of 4 | 1 of 4 | **2 of 4** |
| False alarms per flight | 0 to 1 | 0 to 1 | 0 to 2 |

With the **trained** detector in its place:

| Canoas mission | Drone alone | Fixed rules | Qwen3.5 4B, two flights |
|---|---|---|---|
| People on the roofs | 0 of 3 | 1 of 3 | 0 and 0 of 3 |
| Conflicting reports | 0 of 5 | 0 of 5 | 0 and 0 of 5 |
| Hardly any clues | 0 of 4 | 0 of 4 | 0 and 0 of 4 |
| False alarms per flight | 7 | 0 to 7 | 0 to 5 |

What they suggest so far:

- **Reading the reports seems to help**, even with a small model, when the detector is the simulated one. With the trained detector that advantage is gone so far: the small model found nobody in these six flights, and 2 of 24 in six earlier ones. It needs many more flights to prove either way.
- **The small model is slow and misreads things.** Some decisions hit the 60-second limit, and the drone carried on alone. Told that two children seen at one building belonged to another family, it once concluded that the *missing* boys were safe.
- **Looking from high up doesn't pay off yet.** In the first two columns of the first table, the drone found 3 of 24 people with the high-altitude step and 7 of 24 without it.
- **Training on city photos cut false alarms from 240 to 19** over three flights with fixed rules, before the change below. The countryside-only detector mistook chairs, water tanks and debris for people.
- **Planning with the detector's real success rate helps.** The search maths used to assume a photo from 45 m shows 89% of the people in it. Measured on 312 computer-made people, the trained detector spots 27%. Over 183 random missions with mostly correct reports, planning with the measured rates found 181 of 915 people instead of 158. With misplaced reports or none it made no difference ([how that was tested](docs/theory.md#what-one-look-is-worth)), and it found nobody new in the three missions above.
- **The detector and the battery are the real limits.** Even with correct reports, the drone gets low over about half of the missing people, and the detector spots about two in five of those.
- **Claude can take command but hasn't flown a mission yet.**

The plain back-and-forth sweep has been measured over 240 missions on smaller areas. Those numbers are in [the theory page](docs/theory.md#3-the-sweep-and-its-limit).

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

Then open the live page at http://127.0.0.1:8765, pick a mission and launch:

```bash
.venv/bin/lookout watch
```

You can send your own reports during the flight and see what the agent makes of them. The commander menu shows what is ready to use:

- **Fixed rules** work straight away.
- **An open model** needs a local server such as [Ollama](https://ollama.com) with the model named in `models.toml`.
- **Claude** needs `ant auth login` or an `ANTHROPIC_API_KEY`, and is billed per use.

To run the tests: `.venv/bin/pip install -e ".[agent,dev]" && .venv/bin/pytest`. Tests that need a map you haven't downloaded are skipped.

## The person detector

The detector is RF-DETR Small, fine-tuned in two steps: first on [HERIDAL](https://doi.org/10.5281/zenodo.5662351) (people in open countryside), then on a mix of HERIDAL and [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) (people in cities). Training took about 17 hours on a MacBook.

**On test photos it had never seen**, with one score cut-off chosen beforehand on validation photos:

| Test photos | People found | Reports that were right | False alarms per photo | AP50 |
|---|---|---|---|---|
| Countryside, all 101 | 91% of 337 | 86% | 0.50 | 0.90 |
| Countryside, only the 38 from new places | 89% of 124 | 83% | 0.58 | 0.87 |
| City, 517 | 43% of 10,256 | 93% | 0.62 | 0.71 |

The cut-off is strict because missing people are rare, so most of the ground is a chance for a false alarm. City photos are crowded and their people smaller, and at this cut-off it misses many of them.

**On the real Canoas map**, a place and a flood it never trained on, seen from 45 m with no computer-made people nearby:

| Detector | Things flagged | What they were |
|---|---|---|
| Countryside photos only | 1,791 | in a random sample of what only it flagged, 4 of 199 were clearly people |
| Countryside and city photos | 168 | 86 clearly people, 45 unclear, 37 clearly not |

Those labels come from two independent readings by an AI model that saw neither the scores nor which detector made each detection. "Clearly" means both agreed. No person has checked them yet.

The trained weights are not in this repository. Without them, missions use a simulated detector that knows the answers and misses small people at a set rate.

```bash
.venv/bin/pip install -e ".[detector]"
# unzip HERIDAL (8.3 GB) into data/heridal/ and VisDrone-DET train (1.6 GB) into data/visdrone/
.venv/bin/lookout crops    # leak-free split, then 512 px crops
.venv/bin/lookout train    # countryside, writes runs/detector/
.venv/bin/lookout mix      # adds city crops
.venv/bin/lookout train --crops data/mixed --start runs/detector/checkpoint_best_total.pth --epochs 5 --out runs/detector-mixed
.venv/bin/lookout eval runs/detector-mixed/checkpoint_best_total.pth --on visdrone
```

- **The published HERIDAL split leaks.** In this copy, 75 of the 101 test photos are also in the training or validation lists. Lookout keeps the test photos and drops all 150 look-alikes from the training side. Both datasets hold out whole places, because neighbouring photos show the same ground.
- **People are tiny.** A typical person is 72 pixels long in a 4000-pixel photo. Shrinking the photo to the model's input would leave 9, so training uses crops at several scales.
- **Scoring uses whole photos**, so false alarms on empty ground count.

## What this does not show

- **It is a simulation.** Flat ground, no wind, a level camera, and people who stay still.
- **The missing people are not real.** They are 3D figures lit to match the map, so the answers are known and nobody real is placed in a disaster. The trained detector misses many of them: one photo from 45 m shows it 27% of 312.
- **Real residents are on the map too.** 151 of them are marked so far, and spotting one counts neither for nor against the drone. Any who are still unmarked count as false alarms.
- **The high-altitude model is a stand-in.** It uses hand-written colour rules and hasn't been trained yet.
- **This is a research project, not rescue equipment.**

## What's next

1. Compare sweep, fixed rules, open models and Claude over many missions on the same battery.
2. Train the high-altitude model on labelled flood photos.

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
| VisDrone photos | AISKYEYE team, Tianjin University | None stated, so this repository includes no VisDrone photos |

## Layout

```
models.toml        which model commands, and which ones look
missions/          maps, missions, field reports and guidance notes
src/lookout/
  agent.py         the LangGraph loop
  planners.py      the agent's judgement: Claude, open models or fixed rules
  drone_server.py  the two MCP servers
  intel.py         field reports and keyword search
  onboard.py       everything the drone does by itself
  choose.py        which visit finds the most people per second
  belief.py        where people are expected
  scout.py         high-altitude model
  detect.py        low-altitude model: interface and simulated detector
  detector.py      low-altitude model: the trained one
  heridal.py, visdrone.py, evaluate.py    training data and scoring
  sim.py, scene.py, bigmap.py, figures.py drone, battery, maps and people
  live.py, web/    the live page
tests/
```
