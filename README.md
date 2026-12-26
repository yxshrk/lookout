# Lookout

**An autonomous search drone for floods, built and tested in simulation. An AI agent reads the calls for help as they come in and works out who might be where. The drone plans its own search, flies it, spots people with two vision models, and sends their positions to the rescue team. Nobody flies it, and nobody has to watch a screen.**

**The main result: 50 test missions over a real map of a flooded city, with one ten-minute battery each.** Reports about the missing people come in during the flight, and some are vague, late or wrong at first. The missing people are computer-drawn.

| Who reads the reports | Reached, of the 172 people a report gave a place for | Found, of all 220 missing |
|---|---|---|
| **Lookout's AI agent**<br>Claude Sonnet 5.5 reads each report and works out who is where | **116 (67%)** | **58 (26%)** |
| **Perfect reading, for comparison**<br>A script is given the correct meaning of every report, so it never misreads one | 112 (65%) | 62 (28%) |
| **Reading without AI, for comparison**<br>A simple program searches the text for place names, and can't tell who a report is about | 50 (29%) | 25 (11%) |

**What this shows:** with the AI agent, the drone does as well as if every report were understood perfectly. (The small difference between the two could be chance.) Without AI to read them, it reaches and finds fewer than half as many people.

"Reached" means that the drone photographed the person from low down, and "found" that it also reported their position to within 2 m. [More on this test](#2-can-the-agent-read-the-intel).

![The live page during a flight. On the left, a map of the flooded city with the areas the agent chose, the ground scanned from high up, the ground photographed up close, the drone's path and the people seen, above a table of the four areas. On the right, the latest photo of each vision model, above a trace: the agent makes the park with football pitches an area to search, the planner sends the drone, the high-altitude model scans the ground, and the low-altitude model sees three people.](docs/live-page.jpg)

<sub>**One test flight, 6 minutes and 52 seconds in,** with the agent running on Claude Sonnet 5.5. On the left is the search so far: the ground each vision model has covered, and how far every area has got. On the right is what the drone is doing now, step by step. A volunteer passed on a message that a family is in the park with the football pitches, so the agent made the park an area to search, and the planner sent the drone there. The high-altitude model scanned the park from 120 m. Then the low-altitude model spotted all three of them on a roof, 75 seconds after the agent's decision. By then the drone had also raised two false alarms. The pictures of the ground are real, from the May 2024 flood in Canoas, Brazil. The drone, the reports and the missing people are not. Drone photos: São Paulo fire service (CBPMESP) via [OpenAerialMap](https://openaerialmap.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Satellite picture: Maxar Open Data Program, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Both cropped, with the mission drawn on top.</sub>

**What else the tests showed:**

- **With good intel, it gets most of the missing people in front of its camera, in one flight.** Given the right place for everyone, it photographs 70% of them from low down and finds 34%. Told which part of the place as well, it photographs 96% and finds 50%. The gap between photographed and found is in spotting people, and [closing it](#spotting-the-people-in-the-photos) would help most. Sweeping the whole area back and forth would take 12 to 22 flights, depending on the height.
- **It is quick, and it gets home.** With good intel, the first missing person is typically in a photo about two minutes after take-off. In all 244 flights behind these results, the drone landed with its 30-second battery reserve untouched†.
- **Its agent recovers from wrong reports, once somebody corrects them.** In the 50 missions, 20 people were first reported in the wrong place. The agent still got the drone to 18 of them, and the simple program to 8. (These reports were made from set phrases. [Free-worded calls are harder](#2-can-the-agent-read-the-intel).)
- **Its agent can't crash the drone, or simply declare somebody safe.** It has three tools, none of which flies. Code checks every line it hands in, and a "safe" has to be backed by the rescue team's own records. When a small model tried to mark a family of three as safe though nobody had rescued them, it was refused.
- **Its person detector was trained on a MacBook.** It now finds 86% of people in countryside photos instead of 70%, and 43% in city photos instead of 28%, with no more false alarms. The 86% would read 91%, but most of the public test photos turned out to share pictures or ground with the training set, so only the 31 clean ones count.

The shares in the first point and the two minutes are from 16 missions of one flight each, where a script passed on the intel, so that they measure the drone and not the reader.

**Under the hood:** a LangGraph agent on Claude, an MCP server, a Bayesian search planner, two vision models, and a flight simulator over a real map of the flooded city at 3.6 cm per pixel. Behind it are [13 experiments](docs/decisions.md) and more than 500 automated tests.

**On this page:** [Why](#why-build-this) · [How it works](#how-it-works) · [The parts, and why](#the-parts-and-why-each-is-there) · [Training](#how-the-vision-models-were-trained) · [Tests](#how-it-was-tested) · [In a real rescue](#what-it-could-mean-in-a-real-rescue) · [Limits](#limits) · [What's next](#whats-next) · [Try it](#try-it) · [The code](#the-code)

## Why build this

The floods in southern Brazil in 2024 killed at least 183 people, and in August, three months later, [27 were still missing](https://www.scielo.br/j/rbrh/a/pZSKfKmv5dmyBWZRhpLv5zF/).

In the first hours of a flood, people wait on roofs while the calls about them pile up. Some calls are vague, some are late and some are wrong. A drone could look from above straight away, but normally somebody has to fly it, somebody has to watch its pictures, and somebody has to turn the calls into a place to go. A rescue team has better things for those people to do.

**Lookout does those three jobs itself.** The team launches it and passes on the reports. It decides where to look, flies there, tells the team who it sees, and comes home before the battery runs out.

**The hard part is choosing where to look.** The test area is 2.6 km² of flooded city, and one battery is enough to photograph only 2 to 4% of it from low enough to make out a person. The best clue to which few percent should come first is usually somewhere in the calls.

So the project asks two questions. Can software turn messy intel into a good search with nobody in the loop? And how much does the result depend on how good the intel is?

## How it works

![How it works, from the top. The agent (Claude) reads the reports through the MCP server and sends back places to search. The search map puts those places together with what the colour rules say about the ground. The planner flies, the two vision models look at the photos, Claude gives doubtful spots a second look, and the rescue team gets everyone seen.](docs/how-it-works.svg)

**Two things tell the drone where to look.** The agent reads the reports and says *which place* each person is probably in. The colour rules read a satellite picture and say *which ground* there a person could be on. The search map multiplies the two. So "they are in the fan streets" becomes "check the roofs and dry ground of the fan streets first", and open water comes last. The agent can also overrule the colour rules: if a report puts somebody at the water's edge or under trees, it can have the whole place searched alike.

The numbers are the ones in the drawing:

1. **Intel arrives**, some before take-off and some during the flight. **The agent reads it** and says who is missing and where each report puts them.
2. **Code checks every line** of that answer, refuses the ones that break a rule, and puts the rest on the search map, on top of what the colour rules say about the ground.
3. **The planner flies** wherever it expects the most finds for each second of battery.
4. **The vision models look.** One wide photo from high up shows what covers the ground now, and low photos show people.
5. **The rescue team gets every sighting,** with a position. The agent hears what was found and what wasn't, and can change its mind.

Before take-off the drone waits up to a minute for the agent's plan. In the air it never waits. If the agent is slow, the drone keeps searching with what it has, and if it goes silent, a simple program that spots place names reads the reports until it is back.

## The parts, and why each is there

### The agent reads the intel

**What it does.** It runs in a loop, built with LangGraph: wait for news, read it, answer, and wait again. Its answers keep a case file up to date: who is missing, what they wear, where each report puts them, and which places are ruled out. Every line names the report it rests on. In one test mission, a resident is certain that two missing boys are at a certain building, and a minute and a half later the rescue base says those were other children. The agent has to undo the resident's report and go back to an earlier tip from the boys' teacher, without marking the boys as safe.

**Why an agent.** Intel is language, and it contradicts itself. A simple program (called "keyword rules" here) can only spot a place that is named word for word. It can't tell who a report is about, or when one report takes another back.

**Why it only reads.** In the first version the agent, then a small model on the laptop, also gave the flight orders. More than half of its decisions overrode the search maths, and some only sent the drone back to where it had just been†. So now it has one job, the one that needs language. It never sees a photo, only what the vision models found, in words.

### The MCP server connects the agent to the drone

**What it does.** [MCP](https://modelcontextprotocol.io) is a standard way to give a model tools. The agent has three, and no other way to the search: `wait_for_news` lets the drone fly on until there is something to think about, `update_search` hands in its answer as a form, and `search_notes` looks things up in the team's guidance before take-off.

**Why it is there.**

- **The agent can't fly the drone,** because there is no tool for it. A bad answer can waste battery, but it can't lose the drone.
- **Every answer goes through the same checks.** A place that isn't on the map is refused. So is "safe" for somebody the rescue team has no record of rescuing, since that would end the search for them.
- **The agent can be replaced** without touching the drone. Claude, a small model on a laptop and plain keyword rules all flew through the same three tools.

For now the server runs inside the same program as the flight, so an agent from outside would first need a way to connect.

### Colour rules say which ground is worth searching

**Why we have them.** Before take-off the drone has no photos of its own, only a blurry satellite picture of the whole area, taken on 7 May 2024, after the flood hit. It still has to decide where to fly first. A report helps, but it only names a place, and a place can be big and partly under water: the fan streets are 420 m wide, and about two fifths of them read as water. So something has to say which ground inside a place is worth searching.

**What they are.** A few lines of code that tell water, buildings, trees and dry ground apart by colour and texture. Flood water is smooth and dull, plants are green, bare soil is brown. A trained model was tried for this too. On the blurry satellite picture it named 42% of spots correctly, and the colour rules 78%†.

**How each kind of ground is weighted.** The weights carry one assumption: *people waiting for rescue get out of the water, onto roofs and dry ground.*

| Ground | Weight | Why |
|---|---|---|
| Roofs and dry ground | 1 | Where people can wait, in plain view |
| Trees | 0.4 | Somebody may be there, but is hard to see from above |
| Open water | 0.15 | Few can wait there for long. Never zero, because the reading can be wrong |

In a place that is half roofs and half water, this puts 87% of the chance on the roofs. Water is searched last, not never.

**What happens when the high-altitude model comes in.** On arrival at a new place the drone takes a wide photo, and the trained model reads it. On these sharp photos the model is the better reader, right on 70% of spots against 59%†, so inside that photo its reading replaces the colour rules. The weights stay the same: only the answer to "what is this ground?" gets better.

- **The rules get the drone to the right area.** The model reads two or three wide photos a flight, about 2% of the map†. Reading all of it that way would take more than 120. Everywhere else the colour rules still decide.
- **The model guides the search once it is there.** When the reports gave the right place, about 3 in 4 low photos were taken on ground the model had already read†.

**What changes during a flight.** The weights don't, but the map does. Each photo that shows nobody lowers the chance there, so ground that hasn't been searched moves up, water included. The agent can also switch the weights off for a place, if a report puts somebody at the water's edge or under trees.

**Would other weights find more people?** Probably not many more. Tuning them well would be hard: where somebody ends up in a flood depends on where they were, what hour it was, how fast the water rose and whether it carried them away, and no fixed set of weights captures that. So the simplest choice was tested instead, all ground counted alike. In 384 simulated flights, with reports that named the right place, it made no clear difference:

| Share of people in a low photo† | These weights | Equal weights | Difference (90% range) |
|---|---|---|---|
| Everybody out of the water | 84% | 87% | +3 points (−1 to +6) |
| Everybody in the water | 86% | 86% | 0 points (−4 to +4) |

The reason is the size of a photo. Inside the named places, 96% of the water is within one low photo of a roof or dry ground†, so a drone that photographs the roofs gets the water between them too. Knowing the right place matters far more than the weights: [naming the exact part of it](#1-how-good-does-the-intel-have-to-be) took the share from 70% to 96%.

**What isn't known.** How many people really are in the water. The 35 real residents counted on the map don't settle it. They were rarely under trees, but for its size the water had about as many of them as the roofs and streets, mostly wading or in boats†. That was by day, about three weeks after the flood hit, when people were getting around rather than waiting for rescue. The test above also leaves two things open. It used a stand-in detector, and a real one may find somebody in the water harder to spot. And with no place reported and the whole map to search, the weights may matter more.

### The planner decides where to fly

**What it does.** It is ordinary code, and it uses a simple form of **Bayesian search**, the method behind the search that [found the wreck of Air France 447](https://arxiv.org/abs/1405.4720):

1. **Start with a map of chances.** Each missing person is spread over a grid of 5 × 5 m cells. A report the agent calls "likely" moves 70% of that person into the place it names. The rest stays spread over the whole area. In both, most of it lies on roofs and dry ground.
2. **Go where a visit pays best.** The planner scores about 2,200 possible visits: some 720 areas, each from 33, 45 or 60 m up.

   ```
   worth of a visit  =  people expected in its photos  ×  chance of spotting them
                        ─────────────────────────────────────────────────────────
                        seconds to climb, fly there, come down and take the photos
   ```

3. **Learn from finding nothing.** Photos with nobody in them lower the chance for that ground, by as much as the vision models would have been likely to spot someone. Then it chooses again.

**Why code and not the agent.** This is arithmetic, and it has to be right every few seconds. Code gives the same answer every time, and drops any visit that would leave too little battery to get home. It does look only one visit ahead, so it can miss a better order. [Every rule](docs/architecture.md#7-the-arithmetic-done-by-code) and [the formulas](docs/theory.md#bayesian-search) are in the docs.

### Two vision models look from two heights

| | High-altitude model | Low-altitude model |
|---|---|---|
| **Question** | What covers the ground: water, buildings, trees or dry ground? | Where are the people? |
| **Looks from** | 120 m, on arrival at a new place | 33 to 60 m |
| **A person in its photo is** | 13 pixels long, too small to find | 47 pixels long from 33 m |
| **One photo shows** | 168 × 126 m | 46 × 35 m from 33 m |

**Why two.** No single height does both jobs. From high up you can see roofs and water but not people, and from low down you see people but hardly any ground. The high one updates the map of chances, so that nobody looks in open water for someone on a roof.

**Doubtful spots get a second look.** The person detector is strict, to keep false alarms down, and so it is only half sure about many real people. Those spots are cut out, 4 × 4 m each, and Claude says whether they are people. In one photo from 33 m, that raised the share of real people spotted from 11–15% to 30–35%. Only these cut-outs leave the drone, never a whole photo.

### The rescue team gets the sightings

This is what the whole system is for. While it flies, the drone sends the team everyone it finds, each with a position. Anyone it couldn't settle is marked as unsure, and code works out how likely each one is to be one of the missing people.

## How the vision models were trained

**The person detector** is RF-DETR Small, a vision model with 32 million parameters that had learned from everyday photos. From above, people look nothing like that. It was trained further on a MacBook, in two rounds:

| Round | Photos | Why | Crops | Length |
|---|---|---|---|---|
| 1. Countryside | [HERIDAL](https://doi.org/10.5281/zenodo.5662351), made for search and rescue | To learn what people look like from the air | 9,403 | 12 epochs, about 9 hours |
| 2. Countryside and city | HERIDAL and [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) | To learn what isn't a person, such as chairs and water tanks. False alarms in three flights over the city fell from 240 to 19† | 19,012 | 5 epochs, about 8 hours |

- **It learns from crops, not whole photos**, because a person is only about 72 pixels long in a 4000-pixel photo. Nearly half the crops show nobody, like most of what a drone sees.
- **The test photos had to be cleaned.** In this copy of HERIDAL, 75 of the 101 test photos were also in the training or validation lists†, so their copies were taken out of training. Then 70 of the 101 still seemed to show ground from the other photos, and only the remaining 31 count here. With all 101 the score would be 91% instead of 86%.
- **Computer-made people were tried and dropped.** The model learned the drawing: it spotted 95% of drawn people instead of 42%, but only 59% of the real ones in shrunk photos instead of 75%†.
- **Real flood pictures were tried too, but that version wasn't kept.** An extra round of training used 45 real people from another day's map of Canoas. In a blind test on the main map, the new version found 9% more real people at the same number of false alarms (90% range 2 to 17%). The target, set before training, was 25%. It spotted no more of the 35 known residents, 4 with either version, and did slightly worse on the countryside and city photos, by 1.8 and 0.4 points. An AI model both labelled the 45 people and judged the blind test†. In 48 test flights the new version then found 100 computer-drawn missing people instead of 80, out of 222 (74 people, each at three levels of intel). But it raised 214 false alarms instead of 169, and the limit, set before the first flight, was 186†. So Lookout still uses the detector from the two rounds above. [The full results](docs/design-log.md#30-training-on-real-flood-pictures-25-december-the-detector-stayed-as-it-was) are in the design log.

**The ground model** starts from the person detector's image backbone and adds a small network. Both were then trained on [FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0), photos of one flood in Texas. On the drone's own wide photos it is a little better than the colour rules, right on 70% of spots against 59%†.

[How Lookout was built](docs/development.md) tells the whole story, with the commands to train the detector yourself.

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

"In a low photo" shows whether the drone went to the right spot. "Found" means it also reported a position within 2 m, which depends on the vision models. The drawn people are easier to spot than real ones, 21% against 11 to 15% in one photo from 33 m, so expect fewer finds in real life. The times are medians of the flights that got anybody into a photo, 15 or 16 of the 16.

- **Which part of a place matters only when the place is big.** In the seven places with people in them that are up to 165 m long, the name alone got all 43 into a photo. In the five of 420 m or longer it got 9 of 31, and knowing the part got 28. So "which corner of the fan streets?" is worth asking, and "which end of the park?" isn't. This split was made after the flights.
- **The 96% is a ceiling, not what the agent reaches today.** The script passes on every part. From calls in free words, the agent named a part in only 38% of its answers.
- **One battery isn't enough to recover from a wrong place that nobody corrects.** The drone spent the whole flight there: 804 of its 821 low photos were of the wrong places†, counted after the flights. Those were at least 150 m from everybody, so finding nobody is partly built into the test. [Finding people even when the reports are wrong](#finding-people-even-when-the-reports-are-wrong) is the plan for this.
- **The zeros mean "very low", not "never".** Without intel the drone photographs about 4% of the ground, and nearly the same 4% every time.

### 2. Can the agent read the intel?

Fifty missions, all flown with the same three readers. Reports come in during the flight, and some are vague, late or wrong at first. (The 16 missions above have the same people in the same spots as 16 of these, but other intel.)

| Who reads the reports | Reached, of the 172 people a report gave a place for | Found, of all 220 missing |
|---|---|---|
| **The agent, on Claude Sonnet 5.5** | **116 (67%)** | **58 (26%)** |
| Perfect reading: an "answer key" that is given the correct meaning of every report | 112 (65%) | 62 (28%) |
| Reading without AI: "keyword rules", a simple program that searches the text for place names | 50 (29%) | 25 (11%) |

"Reached" means that the drone took a low photo with the person in it. Two more readers flew only the first seven missions, where reports gave a place for 19 people. With Qwen3.5 4B, a small model on a laptop, the agent got the drone to 5 of them. With nobody reading, the drone got to 2, by luck. Claude got it to 15 there, and the keyword rules to 9.

- **The agent did as well as the answer key.** They reached the same number of people in 36 of the 50 missions. The agent reached more in 8, and the key in 6. The key was made to answer 20 seconds late, because a model needs time to think too. Claude needed only 3.1 seconds on average, so that delay favoured the agent a little.
- **Reading pays off.** Averaged over the missions, the agent led the keyword rules by 34.5 points (90% range 25 to 44). Without the first seven missions, whose results were known when the last 43 were planned, it is 33.7. The rules did better in only one mission of the 50.
- **It recovers from wrong intel, if somebody corrects it.** Twenty people were first reported in the wrong place and put right a minute or more later. The agent got the drone to 18 of them, and the keyword rules to 8.
- **Code catches dangerous mistakes.** The small model once tried to mark a family of three as safe with no rescue behind it. That would have ended the search for them, and it was refused. The check is strict, though. Claude recognised all 16 real rescues, and the check turned down three of them. The agent wrote "night guard" where the rescue team's record said "guard", for example, so the drone kept looking for somebody who was already safe.
- **Some mistakes still get through.** When a report says nobody is left at a place, the agent can mark that place as empty. Code checks that the report exists, but not that the agent understood it. The small model marked 10 places as empty and was wrong about 8. Claude marked 50, and none of them wrongly: once it marked only part of the place the report meant. It also took back 14 reports, one of them wrongly. In case of a mistake, no place is ever ruled out completely: a place marked as empty keeps a tenth of its chance, so the drone can still go back.
- **Real calls will be harder to understand.** The reports in these missions were built from set phrases, and real callers put things in their own way. To test that, another AI model wrote 30 calls in its own words. The agent picked the right place 67% of the time.

### 3. Can the drone see people?

| Test photos | People | Before training | After training |
|---|---|---|---|
| Countryside, 31 photos | 169 | 70% | **86%** |
| City, 517 photos | 10,256 | 28% | **43%** |

Both models are set to raise the same number of false alarms, about 0.6 a photo.

**On real people in the flood it is much harder.** Of 35 residents on the Canoas map, the detector spots 11 to 15% in one photo from 33 m, and 30 to 35% with the second look. The training hasn't been shown to help there. In one photo from 33 m, the model spotted 5 of them before training and 4 to 6 after, depending on how doubtful boxes are counted. None of the photos this detector was trained on come from a disaster. Once the intel is good, this is [what limits Lookout most](#spotting-the-people-in-the-photos).

[All the experiments and the trade-offs](docs/decisions.md) are on their own page, with what failed and what each choice cost.

† From working files that are not in this repository. The other test results are printed by scripts in [`experiments/`](experiments/README.md). Training lengths and crop counts are from the training runs.

## What it could mean in a real rescue

- **The search starts at once.** When the intel was right, the first missing person was typically in a photo about two minutes after take-off, with nobody flying and nobody watching a screen.
- **It saves flights for the people somebody has reported.** One flight with good intel got most of them into a photo. A plain back-and-forth search of the whole area would need 22 from 33 m up, or 12 from 60 m, where people are harder to spot. For people nobody has reported, there is still no way round that full search.
- **It shows which question to ask a caller.** If the place is big, ask which part. That took the share found from 34% to 50%, with the same drone and the same ten minutes.

**The flights use realistic speeds.** A mission lasts nine and a half minutes and covers about 5 km, at 15 m/s in level flight. A professional drone, [DJI's Matrice 30](https://enterprise.dji.com/matrice-30/specs), is rated for up to 23 m/s and 41 minutes, so a real one could search for longer.

## Limits

- **It misses about half of the people it photographs.** This costs it more finds than anything else once the intel is good, and it is [the first thing to improve](#spotting-the-people-in-the-photos).
- **It has only flown in simulation.** The map is real, but the ground is flat, there is no wind, the camera always points straight down, and nobody moves. The drone also comes down a little faster than a Matrice 30, at 6 m/s instead of 5. It isn't ready for a real rescue.
- **It flies home low.** Long hops are flown at 120 m, clear of buildings, but the way home is flown at the height of the last photo, mostly 33 m†. A flat map hides that. A real drone would have to climb first.
- **Every missing person is in a place with a name,** one of 14 between 80 × 55 m and 420 × 475 m. Nobody is in the water, because the ground model can't yet tell where its edge is.
- **Most sightings aren't a missing person.** Even with exact intel only 3 in 10 were. About half matched nobody on record, and the rest were residents who were really outside when the map was photographed. Some of the sightings that matched nobody are probably real people too, missing from the list of residents: at 58 of the 312 false alarms in the 80 intel flights, an AI model that knew nothing about the flights had also seen a person†. Things the detector was sure of, such as litter and street lamps†, get no second look.
- **The agent and the second look need a connection.** Without one the drone flies on with keyword rules and its own detector.
- **The tests are limited in size.** They are 50 missions and 16, all over one city. The code was [corrected in small ways after the 16 were flown](docs/design-log.md#29-corrections-after-the-last-review-25-december). Flown again on the corrected code†, the 70% stayed at 70%, and the 96% came out at 93%. The small model's seven missions are older still. It was flown again in only two of them, where it got the drone to 4 people of 5 instead of 2, so its result may be too low.
- **The real people were counted by an AI model**, Claude Fable 5.2, without seeing what the detector had said. No person has checked most of that count.

## What's next

### Spotting the people in the photos

**This would move the numbers most.** Getting the drone to people already works: with exact intel, 71 of the 74 missing people ended up in a low photo. But only 37 of those 71 were found.

- **Better intel helps.** Telling the drone which part of a place to search took the share found from 34% to 50%.
- **A longer battery may help too.** The drone could cover more of a big place and go back for another look. That hasn't been properly tested yet.
- **Neither helps if the detector doesn't recognise the person.** Of the 34 who were photographed and missed, 27 were never marked as even a doubtful spot in any photo, so the second look never got to see them†.

**What it needs is more training data.** None of the photos this detector learned from show a disaster, and the [first try with flood pictures](#how-the-vision-models-were-trained) had only 45 people in it. A team that flies real drones should have far more to work with: photos from its own camera, over the ground it really searches, and rescuers who can say which sightings were real. It also needs more pictures of what the detector mistakes for people, such as litter, street lamps and dead trees.

**The rest of the system can stay as it is.** The detector is one entry in [`models.toml`](models.toml), and a better one goes in there. How often it spots people then has to be measured again, with and without the second look, because the planner plans with those rates. The code of the agent, the MCP server and the search doesn't change.

### Finding people even when the reports are wrong

This is the next step for the search itself. Today the drone trusts its reports, so if one is wrong and nobody corrects it, the drone can spend its whole battery in the wrong place. The plan is that it notices, and then works out for itself where people are likely to be:

1. **Stop believing the report.** The more of a place the drone has photographed without seeing anyone, the less that report should count. At some point, the drone should leave.
2. **Work out where people were when the water came.** A heat map of phones or traffic shows where people usually are at that hour. A satellite picture from before the flood shows the homes, schools and roads. At night they point to homes, and by day to schools, shops and busy streets.
3. **Keep only the spots where somebody could still be.** The colour rules already mark the roofs, dry ground and water on the picture from after the flood. Laid over step 2, they leave the roofs and dry ground close to where people were.
4. **Search those spots, the likeliest first.** The planner already flies this way. It would only get a better map to start from.
5. **Listen for phones on the way.** A sensor on the drone could pick up the phones of people nobody has reported.

**What first trials show.** The guess in step 2 has to be sharp. [Home addresses alone](docs/design-log.md#24-likely-places-for-people-nobody-reports-design-25-december-failed-its-first-gate-not-built) hardly helped, because homes are everywhere in this area, and no free hourly traffic data was found for Canoas. [Hearing phones](docs/design-log.md#25-hearing-phones-first-trial-25-december-nothing-built) looks better: on paper it raised the chance of spotting somebody from 0.7% to 8%, if every phone is on and the sensor is as good as assumed.

**How it would be tested.** The missions for it exist: [16 of them](#1-how-good-does-the-intel-have-to-be) give a wrong place for everyone, so whoever the drone finds there, it has found without the reports.

### Other steps

1. **Fly all day, not once.** Today a mission is one battery. In a real search the drone would land, swap batteries and go again, with everything that has come in since. People who have just been rescued know who else was with them, so every find can lead to the next. The question would then be the fewest flights and minutes until nearly everyone is found, and how much sooner that is than with a plain sweep.
2. **Let the agent ask back.** It could radio "which corner of the fan streets?" when a report names a big place.
3. **Give every sighting a second look**, including the ones the detector is sure of.
4. **Have a person check the count of real people,** which an AI model made.

## Setup

Everything except Claude ran on one laptop, a MacBook Air with an M5 chip and 16 GB of memory: the training, the test flights and the small language model.

<details>
<summary><b>Models, settings, drone and camera</b></summary>

These are the settings behind the [test results](#how-it-was-tested).

| Part | What was used |
|---|---|
| **The agent's model** | Claude Sonnet 5.5 through Anthropic's API, at low effort. It was compared with Qwen3.5 4B, run on the laptop with Ollama (4-bit, 16,384 tokens of context) |
| **Second look** | Claude Sonnet 5.5, also at low effort |
| **Person detector** | RF-DETR Small, fine-tuned with PyTorch on the laptop's GPU: 512 × 512 pixel crops, two at a time, with an update every 16. It reports a person from a score of 0.62 |
| **Ground model** | The detector's image backbone with a small network on top, both trained on FloodNet. Colour rules read the satellite picture |
| **Agent loop** | Python, with LangGraph for the loop and MCP for the tools |
| **Simulated drone** | 600 seconds of battery, 30 of them never planned into. 15 m/s in level flight, 6 m/s up and down, and a stop of 2 seconds for each photo |
| **Simulated camera** | 1280 × 960 pixels, 70° wide, pointing straight down. A photo from 33 m shows 46 × 35 m of ground |
| **Search area** | 2.0 × 1.3 km of Canoas at 3.6 cm per pixel, with 16 named places, 14 of them used for missing people, and one no-fly zone |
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

**The trained weights are not in this repository.** Without them, the page uses a stand-in detector that knows where the people are and misses small ones at a set rate, and hand-written colour rules for the ground. [Train the detector yourself](docs/development.md#train-the-detector-yourself) has the commands.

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

[What is in each file](docs/files.md) is on its own page.

## More to read

- **[How it works inside](docs/architecture.md)**: the map, the messages, the arithmetic and the rules.
- **[Experiments and trade-offs](docs/decisions.md)**: what each experiment decided, and what each choice cost.
- **[The theory behind it](docs/theory.md)**: search theory, camera geometry, the detector and measuring, and [the research it builds on](docs/theory.md#10-further-reading).
- **[How it was built](docs/development.md)**: the story in six stages, from the first simulator to the benchmark.
- **[The design log](docs/design-log.md)**: the full record of what was tried, the pass marks set beforehand, and what failed.

## Licence and credits

The code is under the [MIT licence](LICENSE). The maps and photos, and pictures made from them, keep their owners' licences:

| What | Source | Licence |
|---|---|---|
| Canoas drone map | São Paulo fire service (CBPMESP) via OpenAerialMap | CC BY 4.0 |
| Canoas satellite picture | Maxar Open Data Program | CC BY-NC 4.0, so not for commercial use |
| Mitzpe Ramon drone map | Ecophysiology Group via OpenAerialMap | CC BY 4.0 |
| HERIDAL photos | Božić-Štulić et al. | CC BY 3.0 |
| FloodNet photos | Rahnemoonfar et al. | CDLA-Permissive 1.0 |
| VisDrone photos | AISKYEYE team, Tianjin University | None stated, so this repository includes no VisDrone photos |
