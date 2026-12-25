# Experiments and trade-offs

The [README](../README.md) explains what each part of Lookout does and why. This page has the evidence in one place: every
experiment that decided how something was built, and what each choice cost.

**Contents:** [Experiments](#experiments) · [Trade-offs in the architecture](#architecture) · [in the models](#models) ·
[in the experiments](#how-it-was-tested)

## Experiments

Each one answered a question that decided how the next part was built. For the later ones, what would be counted was written down before the test was run, usually with a pass mark. Some failed theirs.

| | Question | What came out | What it changed |
|---|---|---|---|
| 1 | Is one fixed height enough? | No. With a stand-in detector on a small real map, a plain sweep found 76% of people from 30 m. From 25 m the battery ran out halfway (53%), and from 70 m people were too small (31%) | The drone changes height as it searches |
| 2 | Should the language model give flight orders? | No. In 11 flights with a small local model, its orders overrode the search maths in 95 of 156 decisions, 24 times to send the drone back to the place it had just been sent‡ | Rebuilt: the agent reads, code flies |
| 3 | How much is reading worth? | A lot. The drone photographed 1.0 of 12 people with nobody reading, 4.0 with keyword rules and 9.1 with perfect reading† | The agent has one job, reading |
| 4 | Can a model check doubtful spots? | Claude can: it kept 80% of the real people and passed about 7% of everything else. A small local model called 9 to 17 of 19 other things a person† | Claude takes the second look |
| 5 | Does the second look help on real people? | Yes. In one photo from 33 m, the share of real residents spotted rose from 11–15% to 30–35% | It is switched on, and the search is planned with these rates |
| 6 | Would training on computer-made people help? | No. The detector learned the drawing: it spotted 95% of drawn people, up from 42%, but fewer real ones in shrunk photos, 59% instead of 75%† | Dropped, though it would have made the missions look better |
| 7 | Does a trained model read the ground better than colour rules? | Only on the drone's own photos, and by a little. A first check had them level, 51 of 67 spots against 54. A larger one had the model ahead, 70% against 59% of 153 spots (90% range of the lead 2 to 20 points). On the satellite picture the rules are far better, 78% against 42% of 120 spots† | Rules read the satellite picture, the model only the drone's photos |
| 8 | Do the computer-made people pass for real? | No. A model shown one of each picked out the drawn one 70% of the time. The mark was 60%, and guessing gives 50% | Real residents set the search's numbers |
| 9 | Which commander gets the drone to more people? | Claude, level with perfect reading. Over 50 missions it got the drone to 116 of the 172 people a report placed, an answer key to 112 and keyword rules to 50 | [The results](../README.md#2-can-the-agent-read-the-intel) |
| 10 | How good does the intel have to be? | With the right place for everyone, 70% of the missing people got into a low photo. With the part of the place as well, 96%, and all of that gain was in places of 420 m or longer. With a wrong place that nobody corrected, or no place at all, none did | [The results](../README.md#1-how-good-does-the-intel-have-to-be) |
| 11 | Would a bigger camera help? | Not by itself. On paper it brings about 50 more false alarms for every extra person it finds | [Not built](design-log.md#23-photographing-more-ground-set-25-december-before-running-result-at-the-end) |
| 12 | Does training on real flood pictures help the detector? | A little, but not enough. With 45 real people from another day's map of Canoas, it found 1.09 times as many people at the same number of false alarms (90% range 1.02 to 1.17). The mark, set beforehand, was 1.25. An AI model counted the people†. In 48 flights it found 100 computer-drawn missing people instead of 80, out of 222, with 214 false alarms instead of 169. The limit was 186† | Nothing. [The detector stayed as it was](design-log.md#30-training-on-real-flood-pictures-25-december-the-detector-stayed-as-it-was) |
| 13 | Would equal weights for all ground find more people? | No clear difference. In 384 simulated flights with the right place reported, 87% of people got into a low photo instead of 84% with everybody out of the water (90% range of the gain -1 to +6 points), and 86% with either when everybody was in it. A low photo of a roof mostly shows the water beside it too† | Nothing. The weights stayed |

‡ Counted on 20 December 2026. The records of those 11 flights were not kept, so this can't be checked again.

† From working files that are not in this repository. The [design log](design-log.md) and [the story of how it was built](development.md) have the details. Every other result on this page is printed by a script in [`experiments/`](../experiments/README.md), except the first, which a command in [the theory page](theory.md#3-the-sweep-and-its-limit) prints.

## Trade-offs

Every choice below had an alternative. Where both were tried, the numbers are given. The others were decided on paper.

### Architecture

| We chose | Instead of | Because | What it costs |
|---|---|---|---|
| **The agent reads, code flies** | The agent giving flight orders, as in the first version | Its orders overrode the search maths in 95 of 156 decisions, 24 times to send the drone back to where it had just been sent‡ | It can't point at a spot that is far from any named place |
| **One job for the agent** | Letting it also choose each stop of the flight | A small model that also gave orders read 3 of 16 reports correctly, instead of 12†. And with perfect reading, code alone already got 9.1 of 12 people into a photo† | The search maths looks only one stop ahead, and the agent can't correct that |
| **The drone never waits for the agent** | Hovering until the answer comes | Hovering uses up the same ten minutes of battery | An answer can be out of date by the time it arrives |
| **A case file in which every line names its report** | Letting the model keep notes in its own words | One wrong report can be undone without touching the rest, and code can check every line | The agent can only say what the form has room for |
| **Only the rescue team can close a case** | Believing the agent when it says "safe" | It once marked two missing brothers as safe because a report said other children were† | A real rescue counts only once it is in the team's records |
| **No approval step in flight** | A person confirming each change | Waiting for a person uses up the battery. People can still send reports or call the drone back at any time | A wrong reading costs search time |
| **An MCP server between the agent and the search** | Calling the Python functions directly | Every answer goes through the same checks, and the agent can be swapped without touching the drone | One more layer, which Lookout's own loop could do without |
| **Keyword search in the team's notes** | Embeddings and a vector database | The notes are three short files | A question can miss a note that uses other words |

### Models

| We chose | Instead of | Because | What it costs |
|---|---|---|---|
| **Claude Sonnet 5.5 as the commander** | Qwen3.5 4B, a small model on the laptop | On the seven missions both flew, the drone reached 15 of 19 reported people instead of 5, and a decision took 3.5 seconds instead of 24.5 | About $0.22 a mission, and it needs a connection |
| **A strict detector and a second look** | A loose cut-off, which misses fewer people | A looser detector, trained on countryside photos alone, spotted 39–48% of real people in one photo, but also put 52 boxes on other things in an area smaller than five football pitches. The strict one with the second look spots 30–35%, and made no such mistake there | $0.05 to $0.10 a flight. Small cut-outs leave the drone. People the detector gives next to no score are still missed |
| **Two heights, with a model for each** | One fixed height | From 120 m, water and roofs are clear but a person is 13 pixels long. From 33 m a person is 47 pixels long, but a photo covers only 46 × 35 m | Climbing and descending use battery |
| **Colour rules for the satellite picture** | The trained ground model | The rules were right on 78% of 120 spots, the model on 42%† | They were written by hand, so another city may need new ones |
| **Training on real photos only** | Adding computer-made people | With them, the detector spotted 95% of drawn people instead of 42%, but only 59% of real ones in shrunk photos instead of 75%† | A lower score on these missions than it could have had |

### How it was tested

| We chose | Instead of | Because | What it costs |
|---|---|---|---|
| **Computer-made missing people** | Photos of real victims | The answers are known, and nobody real is placed in a disaster | They are easier to spot than real people: 21% in one photo from 33 m, against 11–15% |
| **Generated missions that nobody had read** | The six written by hand | Three of those had shaped the design, so testing on them would flatter it | The reports come from phrase lists. When calls were written in free words, the agent named the right place for 67% |
| **Three readers on all 50 missions** | All five, as planned | The small local model takes most of the time, and after seven missions it was far behind. So Claude, the answer key and the keyword rules flew all 50 | The small model and the drone with nobody reading are only known from seven missions |
| **31 clean test photos** | All 101 | The other 70 seem to show ground from the training or validation photos. With them the score is 91%, not 86% | With so few photos, the gain is only known to be 10 to 24 points |
| **An AI model counting the real people** | A person counting them | It could count 84 squares, picked at random (the drier ones twice as often, which the shares allow for), without seeing the detector's answers | 35 people is a small sample, and no person has checked most of it |

All the models are set in one file, [`models.toml`](../models.toml), so any of them can be swapped and compared on the same missions.
