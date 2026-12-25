# Design log

This is the working record of how Lookout was built, from 18 to 25 December 2026. Each part was written down before it was
built or measured, with the pass mark set beforehand, and judged by an independent model. What failed is here too.

**How to read it**

- **It is history.** Numbers and settings were true on the day they were written, and later sections replace earlier ones.
  What the system does today is in [architecture.md](architecture.md), and today's results are in the
  [README](../README.md#how-it-was-tested).
- **"Section 1" to "section 11" mean the first version of architecture.md**, as it was then.
- **Paths that start with `runs/` are working files on the author's computer** and are not in this repository. The
  measurements the README relies on are in [`experiments/`](../experiments/README.md), with their scripts. Other numbers in
  this log can't be checked from the repository.
- **File names are as they were then.** On 24 December 2026 the code moved into folders: `src/lookout/judge.py`, for example, is
  now `src/lookout/vision/judge.py`. On 25 December the larger files were split and some got a clearer name:
  `planners.py`, for example, is now `agent/commanders.py`.
- **The judges, reviewers and answer keys in this log are AI models**, unless it says a person did it.

| Section | What it settles |
|---|---|
| 12, 13 | First tests of the loop, and what limited it |
| 14 | Whether the agent should choose the flight too. Part A was built, part B was not |
| 15 | Naming a part of a place, and the second look. Both built |
| 16, 17 | Whether the drawn people look real, and how often real people are spotted |
| 18, 19 | The benchmark, its rules and the pilot |
| 20 | Whether the agent should look at sightings again. Checked on the flights, not built |
| 21, 22 | What two code reviews found, and the corrections |
| 23 | Whether a bigger camera or photos without stopping find more people. Tested without a detector, not built |
| 24 | Whether knowing where people live helps to find those nobody reports. It failed the first check, so it was not built |
| 25 | Whether hearing the missing people's phones helps. A first trial says yes, and it is not built |
| 26 | A cleaner structure for the code, with nothing changed in what it does |
| 27 | How good the intel has to be: the same missions with nothing, a wrong place, half, the right place and the exact part |
| 28 | Whether the ground model beats colour rules: a little on the drone's own photos, not on the satellite picture |
| 29 | Corrections after the last review: whom a rescue is about, and three smaller ones |
| 30 | Whether training on real flood pictures helps the detector: a little, and not enough to switch it on |
| 31 | All fifty test missions, with Claude, the answer key and the keyword rules: Claude level with the key and well ahead of the rules |

## 12. How it has been checked, and what is still to do

| Check | Result |
|---|---|
| Walked through the missions on paper by an independent model, five times | Its final verdict: yes, with reservations. The flow is logical and building can start. Its reservations are in section 13 |
| Perfect report reading and a perfect detector | 10 of 12 found: everybody a report mentions. The old flow: 8 |
| The same with the detector's measured hit rate | 3.2 of 12. The old flow: 3.1 |
| The local model in command of the old flow | 2 found out of 48 chances in 12 flights. Every flight came home |
| Does the ground reading help? Low photos needed to reach the people in the 8 reported places | 48 without it, 21 with the satellite reading, 23 with the trained model on wide photos |
| Flying long hops high, with a wide photo on arrival, against always staying low | 3.1 against 3.0 of 12 found, with a spread of 0.3: no difference. So the high hop costs nothing that can be measured, and it keeps the drone clear of buildings |
| The agent alone, on 31 written situations with fixed answers (`evals/situations.toml`, `lookout situations`) | The reference answers pass 31 of 31, and doing nothing passes 2. The local 4-billion-parameter model passes 9 to 10. A strong model run as a stand-in passed 31, so the form and the set are sound, and the set is too easy to rank strong models. Nobody called a missing person safe. Six more situations have been added since, about the ground reading. The local model still passes 9 of the first 31, and 1 of the 6 new ones: it set the reading aside in 7 of the first 31, where nothing asked for it, and never where it should have |
| The built loop, end to end through MCP: a scripted reader that reads every report correctly, answers 20 s late, and a detector that sees everyone in its photos | 8 of 12 found: 8 of the 10 people a report mentions, 10 to 12 steps of the agent in a flight, every flight home. The two it missed are in section 13 |
| The same with the detector's measured hit rate, 8 flights for each mission | 2.8 of 12 found, with 9.1 of 12 in at least one low photo. Not measurably different from the old flow's 3.2: the detector is the limit |
| What reading the reports buys: the same 24 flights with nobody reading, with fixed keyword rules, and with every report read correctly, all on the measured detector | People in at least one low photo: 1.0, 4.0 and 9.1 of 12. People found: 0.1, 0.6 and 2.8. So the agent's reading decides where the drone looks, and the detector then spots about a third of the people in front of it |
| Setting the ground reading aside (part A of section 14), by a script that does it on the words of two reports, after an empty visit, or both | With a detector that sees everyone: 9 of 12 against 8, the walker. With the measured detector, 8 rounds: no difference in people photographed (9.0 to 9.1 of 12 in every arm) and none in finds that stands out from the spread (2.6 to 3.5). These are the missions the idea came from, so only the random ones can decide |
| Whole flights with a language model as the reader | To do: the local model, and Claude |
| Whole flights on about 150 random missions, against fixed rules and a plain sweep | To do |

## 13. What limits it

- **The detector spots 36% of people in one photo.** With perfect choosing that still means about 3 of 12 found. A better
  flow gets the drone to more people, and only a better detector turns that into finds.
- **The trained high-altitude model reads this city's satellite picture worse than colour rules** (23 against 46 of 52 test
  spots), because it learned from one flood in Texas. So the rules read the satellite picture and the trained model reads
  the drone's wide photos, where the two are about equal (51 and 54 of 67).
- **The agent cannot yet say what kind of ground a person is on** ("on their roof"). Roofs and dry ground are told apart
  too poorly for that. In a first test on the 8 reported places it saved photos with the trained model (23 to 18) and
  cost photos with the satellite reading (21 to 25). It comes back when the high-altitude model is better.
- **The planner is arithmetic, and it is only as good as what goes into it.** The formula is the standard one from search
  theory. Its inputs can be wrong: how much a "likely" report is worth (70% is a guess), how much less likely a person is
  among trees or in water (also guesses), and where the agent put the targets. The hit rates are measured. It also looks
  only one visit ahead. The last-chance rule stops it stranding a target it already knows, and it still never saves
  battery for a place a later report might name. The random missions test all of
  this against a plain sweep and against "always go to the likeliest place".
- **Inside a target, ground counts, and that cost one person. Time cost another.** With a perfect reader and a detector
  that sees everyone, the walker and the fisherman on the embankment were the two reported people the drone never
  photographed. The walker stood on ground read as trees, and is reached once the agent sets that reading aside (part A
  of section 14). The fisherman is not: with the reading set aside the drone photographs the strip on both sides of him
  and turns for home with the part between them still to do. His report comes at 290 s, he is at the far end of the map,
  and what is left is about 100 s for a strip 500 m long. An earlier version of this document blamed the ground reading
  for both.
- **A visit ends when the drone hops away**, farther than 150 m, or goes home. On a search area smaller than that the
  agent hears how its targets went only at the end.
- How well clothing colours are read from 33 m has not been measured, yet clothes that fit count four times.
- A sighting lowers both the ground in its photo and the person's whole layer. The judge counts that as twice. It is
  meant: the first covers "somebody else was missed here", the second "this was them". The random missions will show.
- The drone map of Canoas has no detail below 33 m, so the simulated drone gains nothing by going lower. A real one would.
- A person nobody reported is found only by luck.

## 14. The next step: more for the agent to decide

Part A is built. Part B is not. An independent model judged this section twice, before any of it was built. Its verdict on the first version was **"no, not as
written"**, and on the revision **"yes, with reservations"**: part A and the random missions can be built, and part B had
rule holes that are closed below. What the judge found in each round, and how each point is settled, is at the end.

### What the first round established

- **Reading is worth far more than choosing.** Reading the reports takes the drone from 1.0 to 9.1 of 12 people in a low
  photo. Only 10 of the 12 are in any report, so an agent that also chooses where to fly can add 0.9 at most. With today's
  detector that is 0.3 more people found, which is the spread between two flights.
- **Most of what a commander would decide belongs in the record.** "Search the water's edge too" is a fact about a
  target. Put there, it lasts for the whole flight and the arithmetic keeps doing the sums.
- **Giving orders has cost reading before.** When the small local model also gave flight orders, it read 3 of 16 reports
  correctly instead of 12.

So the next step comes in two parts, in this order. Part B is built only if part A leaves something for it to win.

| Part | The agent decides | Who chooses each visit |
|---|---|---|
| A. More judgement in the record | Also: whether the ground reading can be trusted for a target | Arithmetic, as today |
| B. Commander mode | Also: the place of the next leg | The agent, with the arithmetic as its adviser and its stand-in |

### Part A: the agent can overrule the ground reading for a target

**Built.** The idea came from two reported people the drone never photographed, both on a dry embankment road. The
reading had one of them under trees and, after the wide photo, the other on water, and inside a reported place the
arithmetic photographs the standing ground first. Flying it showed that this explains the first and not the second, who
is missed for lack of time (section 13).

The form gets one more part:

```
ground:   [{person: fisherman, place: "dyke road, western part", reading: any, source: 5}]
```

| Field | Values | What code does |
|---|---|---|
| `ground.reading` | any, as read | "any": inside this place, for this person, every kind of ground counts the same. Everything else in section 7 is unchanged. "as read" sets it back |
| `ground.source` | A report, or a visit | Every visit gets a name (V3), as sightings have. A visit is a valid source here and nowhere else |

There is one reading for each person and place, and the latest line that still stands counts. It is a part of its own and
not a field of a target, so setting it can never add a second target or raise how likely a place is. Taking back the
report behind it undoes that line and nothing else. It works only through a target: with no target for that person there
it is refused, and if the target is taken back later it has no effect. A visit counts as a source only for the place it
was to, and cannot be taken back, because it is what the drone did.

The agent has two reasons to use it, and both are things only it can read:

1. **The words point at a spot the reading may have wrong.** "He ties up his boat by the road." A boat lies at the
   water's edge.
2. **A visit came back empty.** The result of a visit gets one more line: "Photographed so far: 90% of the standing
   ground here, 20% of the trees, 5% of the water." With the standing ground searched and nobody likely seen, the agent
   chooses between three readings: the report meant another place (a second target), the ground reading is wrong
   (`ground: any`), or the report is wrong (nothing).

Not added: that a person is moving, or that one case is more urgent than another. No mission has either and no score
can see them. Each needs a mission and a score before it gets a field.

### Part B: the agent names the next leg

A **leg** is one visit to one place: the photos the arithmetic lays out there, never more than 12, from the height it
picks. It ends when they are taken or the battery cuts it short. Seeing somebody does not end a leg. A big place takes
several legs, and each time the arithmetic lays out the best photos still to take there.

The answer gets one more field, and nothing else changes:

| Field | Values |
|---|---|
| `next` | A place, or the ground beside one: the leg to fly next. Or nothing, which means the numbers choose, exactly as in reader mode |
| `step` | The number of the message this answers, so code knows what the agent had read |

The agent names a place. It never gives coordinates, heights, routes, photo positions or the way home.

**What it reads.** The message of section 6 with one more block. From the conflicting mission at 300 s: the drone is
over the fan streets, and the fisherman's wife has just reported. The numbers are examples that add up.

```
Time 300 s. 270 s of battery before the reserve.

OPTIONS                                    photos  seconds  finds the numbers expect  search seconds left afterwards
A  fan streets: more photos here              6       28            0.10                     202
B  dyke road, western part                    9      125            0.45                      48
C  park with football pitches: again          6       47            0.06                     178
B is what the numbers would choose. After A, B still fits, with 28 s less to search there.
```

- "Seconds" is everything: flying there, coming down, the photos.
- "Search seconds left afterwards" has the flight home from that place and the reserve taken off already. A place that
  cannot be reached and left again says so instead of a number. The agent never works out battery.
- Every place in the PLACES table also shows the flight time to it and the search seconds left if the drone goes there
  now, so a place the agent names for the first time in this answer is not a guess.
- The options are every place with a target and photos still worth taking, the best two visits to ground no report
  mentions, and the place the drone is in. At most eight.

**Stale prices.** The table is priced before the answer. When code applies an answer it prices the named leg twice: with
the map as it was, and with the map after the answer's own changes. If the answer took something away (a report taken
back, a person safe, a place cleared) and that cut the leg to less than half, the leg is not flown: the numbers choose,
and the refusal and a fresh table start a step to correct it. Adding a target or setting a ground reading never causes a
refusal, because those spread a person over more ground without making any place wrong. The same test is applied to a
named leg that is in flight. So an agent that takes a report back and still names, or is still flying to, the place that
report pointed to is caught.

**What an option closes off.** Under the table, code says in words whenever taking one option means another no longer
fits the battery ("After A, B still fits, with 28 s less to search there", or "After A, B no longer fits"). That
sentence is the last-chance rule of section 7 shown to the agent, and code always writes it.

### Timing in commander mode

| What happens | What the drone does | What the agent does |
|---|---|---|
| A leg the agent named ends, and no other leg is waiting | Holds: keeps photographing the same place by the numbers for at most 15 s. It moves on at once by the numbers if the best photo left there is worth less than half of what a photo of the leg was worth on average, or if the last-chance rule says a far place must be started now | A step starts with the result of the leg |
| The answer comes within that time | Flies the leg it names, or the numbers' choice if it names none | |
| It does not | The numbers choose, with no limit on distance, as in reader mode. When the answer comes, the drone leaves that choice for the leg the answer names | |
| A new report, in the middle of a leg | Carries on with the leg | A step starts at once and any other thought is dropped, as today. If its answer names a leg, the drone leaves for it at once. If it names none, the numbers choose at once, and they may keep the leg or leave it |
| Any other answer arrives while a named leg is in flight: after a likely sighting, a refused line, or a leg that ended earlier | Carries on. Changes to the record count at once, also for the photos still to take in this leg | A leg it names waits behind the leg in flight. Only one leg can wait, and a later one replaces it |
| A leg ends and another is waiting | Starts it at once, with no hold | A step starts with the result of the leg that ended |
| A leg ends while the agent is thinking about something else | Holds as in the first row | The result of the leg starts the next step |
| An answer names a leg that ended after its message was written | Does not fly it again. The numbers choose | Reads in its next step that the leg ended |
| A leg does not fit the battery | Flies as much of it as fits. If not one photo fits, it is refused with the reason | |
| The drone has turned for home | Any leg is refused | |
| No answer after 60 s and one more try | The numbers choose everything. After three such steps the agent is no longer asked | |
| Take-off | With no leg named, the numbers choose. The drone takes off when an answer changes neither the record nor the leg | |

A leg the agent named is left unfinished only for the answer to a new report. So the agent can turn the drone round at
most once for each report. It can still send the drone back and forth between two far places, one whole leg at a time.
That is allowed, because sometimes it is right, and the record keeps the seconds flown between legs so it shows.

**How fast a commander must be.** A model that takes longer than the hold makes every leg end in a hold and then a start
it has to turn back from. So answer time is part of the test below.

**What this costs.** After each of about 8 legs the drone spends up to 15 s, or as long as the answer takes, on a second
look at the place it is in. A second look adds a quarter to what the first found (measured), so the time is not wasted,
and it is not the best use either. The record keeps these seconds, so the price is measured.

### Rules in commander mode

| Rule | Why |
|---|---|
| The agent names the place of the next leg and nothing more | The first rule of section 8 changes to this. In reader mode it stays as it is |
| The last-chance rule of section 7 holds whenever the numbers choose, and it ends a hold. When the agent chooses, the sentence under the table tells it what each option closes off | It must not be lost when the agent chooses |
| A leg is refused when no photo in that place can add anything: every spot has had the four looks that were measured to help | This bounds the old mistake. A second or third pass stays legal, and the table shows how little it adds |
| A leg the numbers rate low is allowed | Otherwise the agent could only agree with the arithmetic |
| The search never depends on the agent being fast | With no leg named the numbers choose at once and without limits. The most the agent can hold the drone is 15 s after a leg, on photos worth taking |
| Everything else in section 8 stays | |

Three other things change with it: "a leg has ended" joins the news that starts a step (section 5), the form gets `next`
and `step` (section 6), and the MCP server's instructions say that the agent may name the next place.

### Which model may command

A model commands only after passing a written test. Otherwise it flies in reader mode.

- The 31 reading situations, answered **with the commander's form**, with no fewer passed than with the reader's form and
  nobody called safe by mistake. Choosing must not cost reading.
- About 60 **decision situations**: a message with options, the legs that are acceptable and the ones that are plainly
  wrong. They are written so that "always take the numbers' choice" passes fewer than half, and so that every one can
  really occur. A model needs 9 in 10. With 60, a model that is right 8 times in 10 passes less than once in 20 tries.

- **Speed.** Nine in ten of its answers in these tests come within the 15 s hold.

The small local model passes 9 to 10 of the 31 reading situations, so it stays a reader.

**Before the decision situations are written, the kinds of decision are listed.** With ground readings moved into the
record, and movement and urgency left out, the one decision known today where the numbers are wrong is waiting for news
that a report promises. If every kind on the list can be written as a field of the record, part B is not built, and that
is the finding: for this job the agent's judgement belongs in the record, and choosing the next place is arithmetic.

### How both parts will be checked

The three missions cannot decide this: the room to improve is 0.9 people and the spread is 0.3. And the ground field was
thought of because of two misses in these same missions, so they cannot also be its test.

1. **About 150 random missions first.** People placed at random on and beside the named places, and reports written from
   patterns: true, vague, wrong and later corrected, late, and promising more news. A language model that never sees the
   scripts then rewrites every report in its own words, so a keyword script cannot do well just because it knows the
   patterns. How many people stand on ground the reading gets wrong is whatever the placing and the high-altitude model
   produce. It is not set by hand.
2. **50 of the missions are for tuning** (the softening in arm 2, and the 70%, 40%, tenth and 4 of section 7). **The
   other 100 are flown once, for the result.**
3. **Every arm flies the same missions with the same detector misses**, and what is compared is the difference on each
   mission.
4. **One score decides: missing people in at least one low photo, as a share of the people a report mentions.** A gain
   counts only if its 95% range stays above zero. Two arms count as equal only if the 95% range of their difference stays
   within 3 people in 100.

| Arm | What it shows |
|---|---|
| 1. Reader mode as built | The bar |
| 2. Reader mode, with the ground weights inside a reported place softened by arithmetic alone | Whether the misses can be fixed with no agent at all |
| 3. Reader mode with the ground field, set by a script: on the words, and after an empty visit | Whether the field adds to arm 2 |
| 4. Commander mode with a script that always takes the numbers' choice, answering as slowly as the model of arm 6 | What the holding costs |
| 5. Reader mode with the ground field, read and set by a real model | What a real model reaches when it reads and does not choose |
| 6. Commander mode with the same real model, if it has passed the test | Whether choosing adds anything: arm 6 against arm 5, the same model in both |

What each result means is fixed now, before any flight:

- If arm 2 equals arm 3, the fix goes into the arithmetic and the field is dropped.
- **Part B is built only if something is left to win:** the best of arms 1 to 3 still fails to photograph more than 1 in
  10 of the people a report mentions.
- If arm 4 equals arm 6, choosing adds nothing and the agent does not choose.
- Commander mode becomes the default only if arm 6 beats arm 5. Otherwise reader mode stays, the README says so, and both
  modes stay in the code because the comparison is the result.

Kept for every flight: missing people in a low photo, people found, seconds from a report to the first low photo of the
right place, seconds spent holding, and for every leg where the agent left the numbers' choice, what it cost and what it
found.

### What is not in this design

- **The agent does not look at photos.** Sending it small cut-outs of uncertain sightings could let the detector accept
  weaker ones and find more people. With finds limited by the detector, that may be worth more than everything above. It
  reverses the choice that photos stay on the drone, so it is a separate decision.
- **The agent does not order wide photos, choose heights or send the drone home.**
- **The numbers that price a leg are unchanged**, with their limits (section 13).

### What the judge found in the first version, and how it is settled

| The judge's point | Settled by |
|---|---|
| The option marked "always safe" was stale as soon as the same answer changed the record | Naming no leg means the numbers choose, after the record is applied. A named leg that the answer's own changes cut by more than half is refused |
| An empty plan, and searching "within 150 m" while waiting, were not defined, and could confine the drone to scraps for a fifth of the flight | No radius. With no leg named the numbers choose as in reader mode |
| Rules of sections 7 and 8 were weakened without saying so | The changed rule is named, the last-chance rule is kept, and the three other places that change are listed |
| Planning two legs ahead meant a result could only shape the leg after next, at twice the delay plus a climb | One leg. After it the drone holds in place for at most 15 s |
| "Impossible" to repeat a place was false, and the agent could flip between far places | "Bounded" by the four measured looks. A named leg is left only for a new report |
| Legs had no identity, and "everything else" had no objective | Answers carry the step number. "Everything else" is gone: it became the ground field, which is the ordinary arithmetic with one input changed |
| The agent still had to work out battery for a place it named for the first time, and the example did not add up | Search seconds left are shown for every place. The example was redone |
| The checks could not show anything: no room, a rule made from the test missions, a test a do-nothing policy passes | Random missions, paired flights, five arms, and decision situations the numbers' choice fails |
| Most of the commander's decisions are not real ones: they are record fields | Part A comes first and is tested alone. Part B has to beat it |

### What the judge found in the revision, and how it is settled

The verdict was "yes, with reservations". The judge marked four of its eight points settled and four partly settled, and
called the order (A first, rules fixed beforehand) sound.

| The judge's point | Settled by |
|---|---|
| The ground field had no source and no undo after an empty visit, and setting it from a second source could count as a second agreeing target | It is a part of the form of its own. Visits have names and can be its source. One reading for each person and place, and the latest counts |
| The "less than half" refusal would refuse sensible legs (a third likely place, a ground reading set to "any") and did not cover a leg in flight. After a report, naming nothing had two meanings | Only an answer that takes something away can cause it. It also covers the leg in flight. After a report, naming nothing hands over to the numbers at once |
| The hold contradicted the rule for a leg that is waiting, could spend 15 s on near-worthless photos, and went round the last-chance rule | A waiting leg skips the hold. The hold ends when the photos left are worth less than half the leg's average, or when the last-chance rule fires |
| A 20 s model always outlasts a 15 s hold | Speed is part of the test for commanding, and the scripted arm answers as slowly as the real model |
| Arms with a scripted perfect reader were compared with an arm with a real model, which mixes reading mistakes with choosing | The real model flies both modes, and those two arms are compared |
| Reports written from patterns favour a keyword script. "As well as" was not defined. Values would be tuned on the test missions | Reports are rewritten by a model that never sees the scripts. One deciding score with a stated margin. 50 missions to tune, 100 to test |
| "Something left to win" was not a number | Part B is built only if more than 1 in 10 of the reported people are still not photographed |
| With ground, movement and urgency gone, the one decision left may also be a record field, and 60 decision situations would then encode the author's taste | The kinds of decision are listed before the test is written. If each can be a field, part B is not built and that is the finding |

## 15. Pointing and a second look

Designed 21 December 2026. Not built. An independent model judged it twice before any of it was built. Its verdict on
the first version was **"no, not as written"**, and on the revision **"yes, with reservations"**, with one rule hole
still to close. This is the third version, which closes it. What the judge found in each round, and how each point is
settled, is at the end. The author then reviewed it and asked for two changes to be built, and for no time limit beyond
the fuel: the judge's 20 s deadline was dropped.

### Why: the first full flights with real models

On 21 December the whole system flew the three Canoas missions end to end for the first time, with real language
models in command (`runs/fly/`). 12 missing people, one run each unless noted, colour rules from high up.

| Who reads the reports | Inside a place the agent named | In a low photo | Found | False alarms | Cost |
|---|---|---|---|---|---|
| Nobody: the drone alone | | 0 | 0 | | |
| Fixed rules | | 3 | 1 | | |
| Qwen 4B on the laptop, two runs | 6 and 9 | 5 and 6 | 4 and 3 | | free, 5 to 20 min a mission |
| Claude Opus 5.5 | 12 | 6 | 2 | 5 | $0.91 for the three |
| Claude Sonnet 5.5 | 11 | 8 | 4 | 5 | $0.49 for the three |

Claude names the right places: 12 of 12 for Opus and 11 of 12 for Sonnet, though some of those are blanket "possible"
targets on long roads and whole districts. About a third of the people inside named places never got into a low photo
(25 of 38 did, over all the flights above), and the detector then found about half of those it photographed. So people
are lost in two ways:

1. **Places are too big for one visit.** They run from 80 × 55 m to 420 × 475 m. A low photo covers 46 × 35 m from 33 m
   and 63 × 47 m from 45 m. "At the far end from your base" became the whole western dyke road, 500 × 70 m.
2. **The detector misses most people it photographs once.** It spots about 36% of people in one photo from 33 m, and
   anything scoring under 0.62 is thrown away.

The replay flights of `runs/investigation/` measured idealised versions of the two changes below, against 2.8 of 12:
4.1 with a 60 m square that always holds the person, 4.7 with an instant judge that keeps 97% of people and passes 7% of
everything else, and 7.6 with both. **7.6 is an upper bound, not a forecast.** What is built here is simpler and
weaker in places, and its own gain is replayed before any flight (check 3).

### The decision that comes first: what the agent and the judge may see

Today the agent reads only text and no picture leaves the drone. The level is a setting, chosen by the person running
the search, never by the agent. Each check below is run at each level that is allowed, so the choice can be made on
numbers.

| Level | What leaves the drone or the ground station | Naming a part | Second look |
|---|---|---|---|
| 0. Text only (today) | Nothing | From the words, with every place's parts listed | A vision model on the drone's own computer |
| 1. The map picture | The flood-day satellite picture with the parts drawn on it. Public, taken before the flight; a person is about one pixel | Also sees the picture | A vision model on the drone's own computer |
| 2. Cut-outs | Also small cut-outs of doubtful spots in the drone's photos | As level 1 | Claude, or the model on the drone |

Level 2 reverses the rule that photos stay on the drone. It is the author's decision. No local vision model has been
measured yet, so levels 0 and 1 have no second look until one is downloaded (with the author's yes) and passes check 2.

**Chosen on 22 December.** The agent stays at level 0: the map picture did not help it name parts (check 1). The
second look is level 2, Claude Sonnet: only the doubtful cut-outs leave the drone, never a whole photo. A local model
was tried first, the Qwen3.5 4B already on this computer, on the first sheet of cut-outs the Claude judges saw in the
investigation: it called 9 to 17 of 19 things that were not people "person", however it was asked, where the sweep
below allows 2 in 100 (`runs/parts/local_judge.py`). A bigger local model would need a download and is not tried.

### Part C: narrow a target to a part of its place

The planner already cuts every place from about 113 m wide or 90 m deep into up to 3 × 3 compass parts across its full
width ("fan streets, north-west"; "dyke road, western part" into west, middle and east), and searches big places one
part at a time (`choose.py`). Smaller places, such as the rusty roof (85 × 55 m) and the blue roof (75 × 70 m), have no
parts and fit one visit already.

A target gets one more field:

```
targets: [{person: fisherman, place: "dyke road, western part", part: west, strength: likely, source: 5,
           because: 5}]
```

| Field | Values | What code does |
|---|---|---|
| `targets.part` | One of the place's parts, or none | None: the whole place, as today. With a part: 80% of this target's share of the person goes to the part, spread by the ground weights; 20% stays on the rest of the place, because a part can be wrong |
| `targets.because` | The report, or a visit (V3), behind the choice of part | Needed when a part is set or changed. A visit counts only if it was to this place |

**A part is a field of a target, not a place.** The target is still the place, with the same source, so:

- **Changing the part changes that target, and adds nothing.** A target is known by person, place and source, as today
  (`casefile.py`): a later line with the same three and another part replaces it. That is how the agent moves a search
  inside a place after an empty visit: "report 5's target, now the middle part, because V3". It cannot create a second
  target, and the 80/20 split holds whatever the part.
- **Taking back the report takes back the target, part and all.** A visit named in `because` is never a target's source,
  so it cannot keep a target alive or add one.
- **Agreeing reports still agree.** Two reports naming the same place are two targets on one place, combined as today.
  Inside the place, each target's split applies to its own share; when they name different parts, each part gets its
  report's share.
- **No new names.** Parts are not added to the list of places, so "north of <part>" does not exist. The places list the
  drone server shows, and the check that a target's place is a real one, are unchanged.

**Other rules code enforces:**

- A part must be one of its place's parts, or the line is refused with the reason, as today.
- One report sets at most one target for a person on a place and the strips beside it: "fan streets" and "north of fan
  streets" from the same report for the same person is refused. A person can still be in two different places from one
  report ("at the hall or the garden").
- A part can be changed at most once for each new report or empty visit to that place. Narrowing follows evidence; a
  model cannot steer the drone part by part with no news. Steering is part B's question (section 14).

**Sides and corners.** A part is named as callers speak: a side ("north") is the whole strip along that edge, a third
of the place or a half, and a corner ("north-west") or the middle is one cell. A long place such as a dyke road has
only west, middle and east. (Changed after check 1: with only cells, "the east side of the streets" became the middle
cell of that side, and was wrong 17 times out of 17.)

**What the agent reads:** each place with its parts and their sizes ("dyke road, western part, 500 × 70 m: parts west,
middle, east, each 167 × 70 m"). At level 1 it also gets the satellite picture with the parts drawn and named, cut down
to the area of the places it can name. A visit's result already names the place and says what was photographed; it now
also names the part, when there was one.

**What the planner does:** a part is already a candidate visit. With a part set, its 80% makes it the most worthwhile
visit in the place. A part of a big place takes 6 photos from 60 m, 12 from 45 m and up to 20 from 33 m (a fan-streets
part); a third of a dyke road takes 4 to 6.

The 80% is a setting, measured in check 1 for each model and level: the share of parts that held the person, rounded
down to a tenth, counting only reports whose place was right. A model below 50% does not get the field.

### Part D: a second look at doubtful spots

What happens today, for comparison. The detector drops anything under 0.62 and reports anything over 0.70 at once. A
spot from 0.62 to 0.70 gets a closer look. On Canoas the closer-look height is 33 m, the lowest the map's detail allows:
a spot first seen from 33 m is settled on its own score; one seen from 45 or 60 m gets one photo at 33 m, which
confirms it if the spot is seen again and rejects it if not. On Mitzpe Ramon closer looks go down to 25 and 17 m.

New, when a judge is set. It is what the replay measured, plus the limits a real call needs:

1. **From 0.62 up, everything is as today.** The detector now reports from 0.10, so the two old settings that would let
   lower scores into the old path, rejecting under 0.40 and ignoring under 0.50, are raised to 0.62 when a judge is set.
   The old path then sees exactly what it sees today.
2. **Spots from the judge's floor to 0.62 are matched first.** The floor is 0.20, 0.30 or 0.40, the lowest at which
   the judge's measured pass rate still passes the sweep below; a judge that passes the sweep at none of them is not
   used. A spot within 3 m of a lead or sighting already made is the same
   person seen again, as today's closer looks treat it, and is not judged.
3. **The others are cut out:** 4 × 4 m round each, highest scores first, at most 24 a photo. The rest are dropped and
   counted.
4. **One call to the judge for each photo**, with the cut-outs numbered on one sheet. The judge sees no score, no report,
   no people list and no map. It answers for each number: person, not a person, or cannot tell.
5. **Person** becomes an "unsure" sighting, the same kind as today's, made once and never revisited. A second judged
   "person" within 3 m of it adds nothing. **Not a person** and **cannot tell** are dropped. Judged spots get no closer
   look on any map, as in the replay. On Mitzpe Ramon a closer look could see more; that is a later change, measured on
   its own.
6. **Timing, with no time limit.** The drone does not wait for the judge, and the judge has no deadline: the drone
   flies until only the fuel to get home is left, as today, and a verdict counts whenever it arrives, even after
   landing, because the photos are still on the drone and a sighting then still sends a ground team. The flight clock
   treats a judge call as it treats the agent's thinking: it never runs faster than real time while a call is pending,
   so a slow judge costs exactly the seconds it would for real. Only a call that fails outright, after one retry,
   counts as no judge for that photo, so its spots are dropped, as today. A visit's record is kept, and its result
   ("nobody seen" or not) held, until every photo of the visit has its verdicts, so a late sighting is attached to its
   own visit and never missing from the result the agent reads. A stand-in judge for tests answers after a set number
   of seconds, as the stand-in agent does.
7. **Clothes** come from the pixels, as today. The judge is not asked for colours.
8. **With no judge set, everything is as today.**

**The search maths changes with the judge.** The share of people spotted in one photo (`sees` in `models.toml`) and the
rate of other people turning up (one sighting in 5 photos) were measured at the 0.62 cut-off. A judge raises both. So
each judge entry carries its own two numbers, measured in check 2, and a judge without them cannot be chosen (the
mission page shows why, as for a model that is not signed in). A photo is first credited at the rate without a judge;
when its verdicts arrive, the credit is raised to the judge's rate. A photo whose call fails keeps the lower rate.

**Rules code enforces:**

- The judge only judges spots the detector found. It cannot add a person.
- A judged sighting is an "unsure" sighting like any other. It never closes a case and the agent weighs it with the
  clothes.
- The judge never sees reports, the people list or the map, and the agent never sees the cut-outs.
- At most 24 cut-outs a photo and one call a photo, so cost and load have a ceiling.

**Where the judge runs** is a fourth role in `models.toml` beside commander, high and low: a vision model on the drone's
computer, Claude, or none.

### How it will be checked, in this order, with the pass marks set now

**False alarms are counted two ways.** As today, against the list of real residents, which two AI readers made and no
person has checked; and, inside the squares the author has marked on the marking page (`runs/marking`), against the
author's marks. Where the two disagree, the author's marks count. Today's level is 1.7 a flight (5 over Sonnet's three
missions).

**The trade between people and false alarms is set now: at most 10 extra false alarms for each extra person found.** A
false alarm costs a ground team a wasted check; a person found is a life. The author can change this ratio before check 2,
not after.

1. **Naming parts, without flying.** About 30 new reports that place a person inside a big place, about places and
   parts no mission uses, written by a model that has not seen this design, plus every such report in the six missions.
   The answer key is the part that holds the person. Sonnet answers each three times, at level 0 and, if allowed,
   level 1. Scored: the share of people inside the named ground, and the ground named. Baseline: the whole place.
   Pass, on the new reports: a part named on at least half of them, at least 8 in 10 of the people inside the named
   ground once the 20% left on the rest of the place is counted, and the named ground at most 60% of the baseline's on
   average. The mission reports only confirm. This also gives each model's 80% setting.
2. **The judge, without flying.** Sheets built exactly as in part D, from photos of the bare map with the 312 measured
   computer-made people placed in them. Reported separately: computer-made people (they look drawn, which may flatter a
   judge), the real residents the author has marked, and everything else, the last measured only inside marked squares.
   "Cannot tell" counts as not kept. Before any judge is asked, a replay sweep finds the keep and pass rates at which
   part D gains people within the ratio above; those are the pass marks. The same check gives each judge its two
   numbers; the share of people kept is taken from the marked real residents where there are at least 30, and is
   otherwise said to come from drawn figures and to be an upper bound. Claude Sonnet; a local vision model only after the
   author allows the download.
3. **Replay of what is built.** The investigation's replay flights with parts chosen at check 1's measured rate, wrong
   parts included, the measured judge rates, the cap of 24, the matching, the timing and no closer looks. New random
   missions, with people placed afresh, though drawn from the same pool of 312 people and their scores that the two
   changes were chosen on; that limit is stated with the result. This gives the predicted gain, with its range.
4. **Flights.** The three Canoas missions with Sonnet, at the level the author chose: today, parts only, judge only,
   both. Five runs of each, flown in pairs, 15 pairs an arm. Recorded as today (found, in a low photo, false alarms both
   ways, real people flagged, refused lines, cost), plus parts named and whether the person was in them, part changes
   and their reasons, cut-outs judged, matched and dropped, each verdict and seconds to it. Parts are scored on people in
   a low photo, the judge on people found among those photographed. The range is a bootstrap over the 15 pairs,
   resampled within missions. The three Mitzpe Ramon missions are flown today and with both, three runs each.

   Pass: for "both", the paired gain's 90% range is above zero and its average at least half what check 3 predicts,
   within the ratio of false alarms. On Mitzpe Ramon, "both" finds no more than one person fewer on average than today.
   "Parts only" and "judge only" are reported, not passed or failed.

**Cost, each step decided by the author before it is spent:** check 1 about $1 to $2; check 2 about $2 to $5; check 3 is
free; check 4 about $17 to $25 (26 runs of Sonnet at about $0.50 a run of three missions, and about 40 flights with the
judge at an estimated $0.10 to $0.30 each).

### What check 1 found (21 December, Sonnet, $1.09)

30 caller reports written from map pictures by a model that never saw the design, each read alone three times at
level 0 and three times at level 1.

| | Level 0, text | Level 1, with the map picture |
|---|---|---|
| Person inside a place the agent named | 66% | 62% |
| A part named | 36% | 29% |
| The part holds the person, when the place was right | 54% of 28 | 61% of 23 |
| Ground named, against the whole places | 72% | 77% |

It failed every pass mark, for three reasons:

1. **The words name a side; the parts were cells.** "At the far west end" gave the right part every time. "On the east
   side of the streets" gave the middle cell of that side, wrong 17 of 17 times. Settled by sides and corners, above.
2. **The test's own brief said one person was missing**, so two reports about two people were refused by the
   headcount rule. Settled by a brief that leaves room.
3. **The place itself is the bigger loss.** Callers do not use the team's names, and a third of the answers named a
   neighbouring place or the strip beside one, often within a few metres of the person.

**The map picture did not help**, so level 1 is dropped from the next checks: text only, which keeps everything on the
drone. Check 1 is run again at level 0 after the two fixes.

**The second run (level 0, sides and corners, a brief of four missing; $0.61):**

| | First run | Second run |
|---|---|---|
| Person inside a place the agent named (within 25 m) | 66% | 67% (70%) |
| A part named | 36% | 38% |
| The part holds the person, when the place was right | 54% of 28 | **85% of 26** |
| Ground named, against the whole places | 72% | 76% |
| Density on the person, against the whole place, when the place was right | 1.21× | 1.47× |

The pass marks set beforehand still fail: a part on 38% of reports (mark: half), 0.63 credit (mark: 0.8), 76% of the
ground (mark: 60%). Two of the three measure the place more than the part. **The part itself now works**: Sonnet names
one only when the words point at an end, a side or a corner, and is then right 85% of the time, so its share stays at
80%. **The loss is the place**: a third of these callers' descriptions led to a neighbouring place, the same as
without parts. Mission reports are easier (11 of 12 places right in the flights); these were written from pictures,
in callers' words, and some of the team's descriptions do not match what a caller sees (a "walled field under water"
that a caller calls a pitch). Better descriptions of places are a change of their own, outside this design.

### What the sweep found (pass marks for the judge, before any judge is asked)

The replay flights of `runs/investigation/`, with the eye of part D (`runs/parts/sweep.py`), 40 random missions,
reports read perfectly. Today: 2.8 of 12 found, 6.8 false alarms a flight. The ratio is at most 10 false alarms for
each extra person.

| The judge sees spots from | It passes 2 in 100 of the rest | It passes 7 in 100 |
|---|---|---|
| 0.10 | +1.9 of 12, +12 false alarms: fails | +2.3 of 12, +47: fails |
| 0.20 | +1.4 of 12, +3.4: passes | +1.3 of 12, +12: fails |
| 0.30 | +1.2 of 12, +0.8: passes | +0.9 of 12, +4.0: fails |
| 0.40 | +0.8 of 12, +0.8: passes | +0.9 of 12, +2.0: passes |

How many people it keeps hardly matters (half or 97%, within 0.5 of 12); how much else it passes decides everything,
because the detector's weak spots are mostly not people. Cutting to the top 3 a photo changes little. So the floor
of part D follows from the judge's measured pass rate.

### What check 3 found (the replay of what is built)

40 new random missions (people placed afresh, from the same pool of 312), parts named at check 1's rates (38% of
reports, right 85%), the judge from 0.30 passing 2 in 100 (`runs/parts/check3.py`).

| | Found, of 12 | In a low photo | False alarms a flight |
|---|---|---|---|
| Today | 2.6 | 5.6 | 6.7 |
| Parts | 2.8 (−0.2 to +0.5) | 6.0 | 6.6 |
| Judge | 4.2 (+0.8 to +2.4) | 6.9 | 7.5 |
| Both | 4.2 | 7.4 | 7.2 |

**Parts are nearly worthless as callers speak; the judge is the gain.** Parts bring a few more people into a low photo
and almost none more found, because callers point at a part in only 38% of reports, and the replay's people are
often in small places already. They are built and stay, since they cost nothing when unused. The judge's gain depends
on a judge that passes no more than 2 in 100 of what is not a person, which check 2 has to show.

### What check 2 found so far (22 December, Claude Sonnet 5.5, $0.66)

Built as part D will fly it (`src/lookout/judge.py`): spots scored 0.20 to 0.62, not within 3 m of a surer one, cut
out 4 × 4 m, at most 24 on one numbered sheet, one call a photo. 222 photos of the flood map from 33, 45 and 60 m: one
from each height over each of the 22 squares the author has marked, and over each of the 52 groups of measured people
(`runs/parts/check2.py`). 182 photos had doubtful spots; no call failed; about 2 s and a third of a cent a call.

| Spots from 0.20 | Cut-outs | Called a person |
|---|---|---|
| Computer-made people | 210 | 89.5% (from 0.40: 93%) |
| People the author marked | 10 (4 spots) | 6 |
| Residents on the AI list | 38 | 71% |
| Everything else inside marked squares | 26 (16 spots) | 7 (3 spots) |
| Everything else | 502 (326 spots) | 25% |

**The key is the problem, not yet the judge.** Of the 3 spots inside marked squares that Claude called a person, two
look like people to the eye (two people at a railing in the water, one crouched on rubble) and are not marked; many of
the "everything else" it called a person are clearly people too (one in a boat, one in a yellow top). Neither the AI
list nor 22 marked squares is a full count of the residents, so a pass rate taken from them mostly counts real
people. As the rules above say, the author's eye decides: a page (`runs/spotcheck`, port 8767) shows the 93 spots Claude
ever called a person and a random 25 it never did, shuffled, blind, at full map detail, and `runs/spotcheck/score.py`
gives the pass rate and the keep rate on real people for each floor from the answers. Part D is built only if that
pass rate passes the sweep above at some floor.

**The key, by Claude Fable 5.2 instead of the author** (22 December, $1.24, `runs/spotcheck/fable.py`). The author had
no time to mark, and said their 22 squares were marked quickly. Fable saw exactly what the page shows, one spot a
call, blind to Sonnet's answers, and gave the same answer on all 5 repeats. **This is AI checking AI**, though with
more to go on than the judge had: the map at full detail and 24 m round the spot, against Sonnet's 4 m cut-out from a
photo taken higher up.

| | |
|---|---|
| Spots Sonnet ever called a person | 93: Fable says 68 are people, 21 not, 4 cannot tell |
| A random 25 Sonnet never called a person | Fable says 24 not, 1 person |
| Sonnet's pass rate on things that are not people | 7.3% from 0.20, 8.5% from 0.30, 7.3% from 0.40 (4 of about 55) |
| Real people kept, among those the page covers | 80% from 0.20, 76% from 0.30 and 0.40 |

So most of Sonnet's "false" persons were real residents, but it still passes about 7 in 100 of what is not a person,
not 2. In the sweep above only the 0.40 floor passes at that rate.

**Check 3 again, with the measured rates** (floor 0.40, pass 7.5%; keep 76% from real people, or 93% from the
computer-made ones), on the same 40 new missions, against today's 0.88 of 4 a flight and 6.7 false alarms:

| | Found a flight | False alarms a flight | Per extra person |
|---|---|---|---|
| Parts | +0.05 (−0.05 to +0.15) | −0.1 | |
| Judge from 0.40 | +0.17 to +0.23 (+0.03 to +0.40) | +1.6 to +1.8 | 8 to 9: passes |
| Both | +0.30 to +0.35 (+0.15 to +0.55) | +1.2 | 4: passes |

**Both together are worth about one more person in 12, not 1.6 as the assumed 2% pass rate gave.** It passes the
ratio set beforehand, so part D can be built at the 0.40 floor, with Sonnet as the judge, `sees` raised by the measured
keep rate and other people turning up by the measured pass rate.

**Flights with parts built** (Sonnet, colour rules, twice each, $1.09 for the six, `runs/fly/claude-sonnet-colour-parts1`
and `-parts2`):

| | Rooftops | Conflicting | Few clues | All |
|---|---|---|---|---|
| Before parts (21 December, once) | 1 of 3, 1 false alarm | 2 of 5, 3 | 1 of 4, 1 | 4 of 12, 5 |
| With parts, run 1 | 1 of 3, 1 | 2 of 5, 2 | 0 of 4, 4 | 3 of 12, 7 |
| With parts, run 2 | 1 of 3, 1 | 2 of 5, 1 | 0 of 4, 4 | 3 of 12, 6 |

Sonnet named parts 4 times a run, on rooftops and conflicting, which came out the same or with fewer false alarms. On
few clues it named none, yet found nobody: its first answer put the people on 3 places where before it put them on
6, leaving out the rusty roof where the one person found before was, and early sightings of residents on the dyke road
then held the drone there (11 residents seen). The line added to the prompt with part C, that one report gives a
person one spot, may have made it narrower for vague reports about unknown people; that is checked next, by asking
that first question many times with and without the line. One or two runs a mission cannot tell 3 of 12 from 4.

### What is not in this design

- **No 60 m squares.** Parts first. Squares come back only if check 3 shows parts leave a large share of the gain behind.
- **The agent does not look at the cut-outs, ask witnesses questions or order closer looks.**
- **No change to the camera or the battery.** Each is a new setting to report as such, not a fix.

### What building it needs, found in judging

- `casefile`: the two target fields; the one-target-per-report rule for a place and its strips; a visit accepted in
  `because` only.
- `belief`: a target's share split 80/20 between its part and the rest of its place.
- `onboard`: the raised thresholds with a judge set; matching before judging; a visit's record kept until its verdicts
  are in; the photo's credit raised when they arrive.
- `drone_server`: the flight clock kept to real time while a judge call is pending, as for the agent; verdicts that
  arrive after landing still reported.
- `models`: a fourth role, with its two measured numbers.

### What the judge found in the first version, and how it is settled

| The judge's point | Settled by |
|---|---|
| The quoted 7.6 measured an idealised square and judge, not what was designed | Called an upper bound. What is built is replayed first (check 3) |
| Judge pass marks were far looser than the replay's 97% and 7%; "cannot tell" for everything would pass | Marks come from a replay sweep set before the judge is tested. "Cannot tell" counts as not kept |
| Closer looks from lower down cannot happen on Canoas | No closer looks for judged spots. Today's description corrected |
| The delay before a verdict was undefined | Verdicts count from their arrival, on the same clock as the agent's thinking. A visit's result waits for its verdicts. (The 20 s limit of the revision was dropped at the author's review: the drone flies as long as its fuel lasts) |
| A judged sighting had no lifecycle; whose colours count was open | One "unsure" sighting, made once. Colours from the pixels |
| The search maths was not updated for a judge | Each judge carries its own two measured numbers |
| Grid squares straddled the dyke roads and did not fit one visit | Parts instead of squares |
| Squares outside a place, stacking, re-pinning as part B by the back door | Parts lie inside their place; one target per report for a place and its strips; changes need evidence |
| The checks could not show much | Human marks, the 312-person pool, new reports with a baseline, new random missions, paired flights with a pass tied to the replay |
| The table overstated Claude's reading | Corrected |
| A fourth role, an unmeasured local model, the cut-out cap, the cost of listing squares | Named; no local model until measured; cap 24; parts are a short list |

### What the judge found in the revision, and how it is settled

The verdict was "yes, with reservations". The judge marked six of its eleven points settled and five partly settled,
with one must-fix.

| The judge's point | Settled by |
|---|---|
| **Must fix:** a "move" was really an add. A visit could not be a target's source, and a target sourced from V3 would sit beside report 5's target and compete with it; every leg would license another | A part is a field of the report's own target. Changing it replaces that target; the visit goes in `because`, never in `source`. At most one change per new report or empty visit |
| A wrong part took the whole share: no hedge, with about 1 wrong part in 5 accepted | 80/20 between part and place is back, measured per model and level; models below 50% do not get the field |
| A place and "north of" it from one report could still stack; a place and its part from two reports competed | One target per report for a place and its strips. A part is not a place, so two reports on one place agree as today |
| "North of <part>" would become a name, and the drone server and place check would need parts | Parts are never added to the place names |
| With the detector reporting from 0.10, the old 0.40 and 0.50 settings would let 0.50 to 0.62 spots into the old path | Both are raised to 0.62 with a judge set |
| Judged spots were not matched against existing leads, so a second photo of a confirmed person could count as a false alarm | Matched within 3 m first, as today's closer looks do |
| The visit record was deleted before late verdicts; the simulation ran at full speed past a pending call; a photo was credited before its verdict | The record is kept; the clock keeps to real time while a call is pending; the credit is raised when verdicts arrive |
| The 3× false-alarm ceiling was below what the measured judge gave, and false alarms were scored against an unchecked list | A stated ratio of false alarms to people found; false alarms also counted against the author's marks, which win |
| `sees` would come from drawn figures | Taken from marked real residents where there are 30; otherwise said to be an upper bound |
| Check 3's missions reuse the 312 people; part choice was not modelled; check 4's range, arm and level were open; Mitzpe Ramon had no "today" arm; check 1 passed a model that named parts only when easy | Stated as a limit; check 1's rate, wrong parts included; bootstrap within missions, "both" must pass at the chosen level; a today arm, budgeted; a part on at least half the reports and a 60% ground cap |
| Parts start at about 113 m or 90 m, not 75 m or 60 m; 45 and 60 m spots do get a closer look; Mitzpe Ramon looks go lower; the 12-photo cap counts only 60 m photos | All four corrected here and in section 7 |

## 16. How real the drawn people look (22 December)

Every rate about finding people (what the detector spots, how many the judge keeps) was measured on computer-drawn
people placed in the real Canoas map. Real residents are in the same map, so the same 6 × 6 m cut-out at full detail
was made round 73 real people (those Fable called a person on the spot-check page, and those the author marked) and 72
drawn ones (60 of the 312 measured, 20 of each pose, and the 12 of the three missions). Claude Fable 5.2 was told that
some are real and some drawn, and judged each alone, blind (`runs/realism/check.py`, $1.21, 6 of 6 repeats the same).

| | Pictures | Called drawn |
|---|---|---|
| Real people | 73 | 2 |
| Drawn, lying | 23 | 18 |
| Drawn, sitting | 25 | 5 |
| Drawn, standing | 24 | 5 |
| Drawn, of the missions | 12 | 3 |

It told them apart 68% of the time, where guessing gives 50%. Sitting and standing figures mostly pass; lying ones
mostly do not. What gave a figure away: colours brighter than the blurred scene, crisp edges, no shadow on a roof, and
the spread-out lying pose. Fable leans towards "real", so 68% is how far one careful look goes, not the most a trained
eye could manage.

**The bigger gap is not the look but the situation** (`runs/realism/side-by-side.jpg`). The real people on this map
are flood victims and the people helping them: mostly upright, so from straight above a head and shoulders with a
short shadow; in groups; in boats, wading with only the top of the body out of the water, beside cars, carrying
things; in dull clothes. The drawn people are alone, whole and in full view on open ground or a roof, often lying
spread out, often in bright clothes. Real disaster victims are often partly hidden: by water in a flood, by rubble and
the dust that colours them like it after an earthquake, which is why thermal cameras and radar are used there.

**Which way the detector's rates are off is not known.** Partly hidden victims would make them optimistic. But the
investigation put drawn figures right beside real people in countryside validation photos, at the same size, and the
detector spotted 85% of the real people and 45% of the figures, 22% of the lying ones (`runs/investigation/REPORT.md`,
section 1). So the drawn people may be harder to spot than real ones, not easier. (This paragraph corrects a first
version that called the rates "likely optimistic"; the review of section 17 pointed it out.) Only a measurement on
the real residents of this map, found without the detector, can settle it.

## 17. Drawn people that look like real flood victims

Designed 22 December, after section 16, at the author's request. Not built. An independent model judged the first
version "no, not as written" and the second "yes, with reservations"; this third version closes the reservations, and
what each round changed is listed at the end.

**What it is for.** Every rate about finding the missing (the share the detector spots in one photo, `sees`; the gain
from looking again, `MORE_LOOKS`; the judge's keep rate; the replays; the flights) was measured on drawn people who are
alone, whole, in full view, never in water, a third of them lying spread out, in bright clothes. The real people on the
same map are not like that, and nothing yet says whether the detector finds real people more or less often than drawn
ones there. This makes the drawn people like the real ones, measures the detector on real residents found without it,
and measures again what depends on both. The bodies stay small 3D figures, rendered, never a real person's photo.

**What the real people on this map are like.** The 69 that Fable confirmed on the spot-check page, from its notes.
They were first picked by the detector from a score of 0.20, so they are the more visible ones, and they are
residents and helpers, not the missing. Standing or walking 26, sitting or crouching 23, lying 1; on a roof 24, in or
beside water 14, by a car or truck 13, in a boat 7; with other people 23. Fable often saw "long shadows" beside people
in the water.

**What the drawn people are today** (`figures.py`, `scene.py`). A third lying (on the back or front, arms often up), a
third sitting, a third standing. One of 8 clothes colours chosen evenly, most of them bright. Placed only outside the
darkest 30% of the map, which on Canoas leaves out the floodwater. The light was set by eye: shadows at 105°, sun 38°
high, `sun` 0.35 (mostly overcast), edges softened by 0.9 pixels.

### The changes

1. **The light is measured on the map, not set by eye.** Edge softness: the width of the step across 30 flat straight
   edges at full detail, road markings and kerbs (roof edges are smeared by the map's stitching). Shadows: direction
   and darkness beside 30 cars and people, length from cars and people only, whose heights are known. These set
   `Light` for Canoas (`sun` from how dark a shadow is against the lit ground next to it). The sun's height is checked
   against where the sun stood over Canoas on 26 May 2024. Shadows fall on water as strongly as on ground.
2. **Clothes coloured as the photo shows real clothes.** For each of the 69 real people, the middle colour of the
   pixels within 0.6 m of them that stand out from the ground round them (more than a set step from the middle colour
   of a ring 1.5 to 3 m out). A drawn person's top takes one of those 69 colours at random, divided by the renderer's
   own average shading so it is not darkened twice. This replaces the 8 bright dyes and needs no colour names.
3. **A new lying pose.** On the side with the knees bent, or on the back with the arms by the body. The spread-out
   pose with arms up, which Fable caught 18 times in 23, is dropped.
4. **Water is allowed, and drawn as water.** A person may stand in floodwater to the knee, the waist or the chest,
   chosen at random, only within 3 m of dry ground or road, where such depths are plausible (one mission says the
   streets are under 2 m of water); never beside a house or a tree in deep water. The body below the water line is not
   drawn and the water round it gets a faint ring. The water map: the ground model the drone already uses from high up
   (trained on FloodNet) run over the whole map at 0.25 m a pixel, read from the map's reduced copy, pooled to 1 m
   cells and kept. 50 random cells from the band where people would be placed are looked at. If fewer than 40 are
   right, the colour rules are tried instead; if neither reaches 40, nobody is put in water and that share goes to the
   other situations, said as such.
5. **Each missing person gets a situation, by an assumption said plainly.** The missing are the people not yet
   rescued: not in boats, rarely walking about, more often hurt than the residents seen. The shares are a choice:
   standing on a roof or high ground, half with an arm up, 30%; sitting or crouching there 25%; in water 25%; lying
   20%. Every rate is reported for each situation, so `sees` can be recomputed for other shares without measuring
   again. (Flights cannot be reweighted that way, and are reported for these shares only.)
6. **Placing the measured people.** At least 5 m from each other, from the mission people, and from the 151 residents
   on the AI list, so no resident's box is credited to a drawn person. The 52 group centres stay for the people out of
   the water; people in water get new centres along the water's edge, chosen the same way.
7. **The 12 mission people keep their place, pose and clothes**, because the reports describe them. They get the new
   light, and the three who lie get the new lying pose, on the side with the knees bent.

**What does not change.** Bodies stay rendered figures. The detector is never trained on them. People in pairs are not
in this design: two people closer than 3 m make one lead on the drone, and scoring matches one report to one person,
so a pair needs a scoring change of its own. The numbers measured so far stay in this document, labelled as measured
on the old drawn people.

### What is measured, in this order, with the pass mark set now

1. **The detector on real residents (the anchor).** New 20 m squares, drawn with chances set by the water map, not by
   the detector: squares on the water's edge, where people are, more often; the rest less; each square's chance kept
   so the counts stand for the whole map. (The marking page's 120 squares are not used for this: they were picked by
   where the detectors fired, and nearly all their people are in the group picked that way.) Claude Fable 5.2 looks at
   each square cut into 16 numbered cells of 5 m and says how many people each cell holds. Each box the detector makes
   at 0.62 or more in a photo over the square, from 33, 45 and 60 m, is matched to a cell (up to 1 m past its edge)
   and confirmed by a cut-out question, as on the spot-check page; a cell's confirmed boxes count up to its number of
   people. Squares are marked until the weighted sample is worth about 30 people, or $10 is spent. Reported per
   height; situations only as counts. Fable's own misses: confirmed boxes on people in cells it left empty, which shows
   the misses of people the detector can see; the misses of people neither can see stay unknown, and are said to.
   It is AI marking, said as such; the author's 22 squares, which they call quick guesses, are not used.
2. **Realism, before and after, in pairs.** Beside each of the 68 real people who are not lying, a drawn person in the
   same pose (standing, sitting or in water) is placed 2 to 3 m away on the same kind of ground, so both are in one
   6 × 6 m cut-out with the same surroundings, marked A and B in random order. Fable is asked which one is drawn, or
   cannot tell, which counts as half right. Run first with today's drawn people, then with the new ones, at the same
   spots. Pass: the new ones are picked as drawn in at most 60% of pairs (guessing gives 50%; with 68 pairs the range is
   about ±10 points, which is stated). They are called better than today's only if a paired test (McNemar's) on the
   same 68 pairs says so at the 5% level. Rates by situation are reported with their ranges, without a pass mark. The
   12 mission people are drawn both ways and shown to the author, outside the pass mark. About $1.60 for both runs. A fail
   is fixed once and tested on freshly drawn people; whatever stands then is reported.
3. **The detector on drawn people, twice.** First the new look with today's situations, then the new look with the new
   situations, so the effect of each is seen apart. Each time: the share spotted in one photo by situation and height,
   from the same four shifts, and from them `MORE_LOOKS` again. A box counts on a drawn person only if the same
   photo of the bare map has no box there, so no unlisted resident is credited to a drawn person. The second gives the new `sees`, which goes into
   `models.toml` with a note of the old one, and the replay's recorded scores. Free; the graphics chip for about two
   hours.
4. **The comparison.** Drawn against real, height by height. It is settled only where the 90% range of the difference
   is narrower than ±15 points: then, if the range holds 0, the drawn people stand for real ones in the search maths;
   if not, `sees` is set from the real people. Where the range is wider, the answer is "not settled", and `sees` stays
   from the drawn people with that said beside it.
5. **What follows.** The judge's keep rate on drawn people (check 2's part with drawn people, Sonnet, about $0.50), the
   replay of check 3, and the three Canoas missions flown twice with Sonnet (about $1), each beside the old numbers.
   No pass mark: a fall in what the drone finds is a finding.

All Claude use together: at most about $14 ($10 of it the anchor, capped).

### What is not in this design

- Pairs and groups (above); boats; floating bodies (the search is for the living); people partly hidden under roofs or
  trees; earthquake rubble and dust; thermal cameras.
- `sees` that depends on the kind of ground (measured earlier: 72% on smooth dark ground against 22% on roofs, from
  33 m). A good next step, not this one.
- No real person's photo, anywhere. No training of the detector on the new drawn people.

### What the reviews changed

First version to second:

1. The realism test scored plain accuracy, which today's figures would already pass because real people are nearly
   always called real; it is now a paired test on all 69, run before and after.
2. The sharpness number measured clutter, not edges; edge softness is now measured on the map's own edges.
3. Shadows and the lying pose, both measured giveaways, were left alone; both are now changed.
4. Pairs 1.5 m apart could never both be found; pairs are out.
5. The water map now runs at the model's own detail; waders stand only near the water's edge; shadows on water are not
   weakened; 50 water cells are checked.
6. New people are kept 5 m from known residents, and people in water get their own centres.
7. `MORE_LOOKS` is measured again, and the look and the situations are measured apart.
8. Nothing tied the drawn people to real ones; the anchor on real residents, found without the detector, now does.

Second version to third:

1. The anchor's squares had been picked by where the detectors fired; new squares are drawn by the water map, marked
   until they are worth about 30 people, counted per cell, each box confirmed, and Fable's own misses reported.
2. "Within the ranges" would always pass; the comparison is now settled only when its range is narrower than ±15
   points.
3. In the paired test the surroundings gave the real person away; both people are now in one cut-out, in the same
   pose, "cannot tell" counts as half, and "better than today" needs a paired test.
4. The brightest fifth of a person's pixels would bring back bright clothes; the middle colour within 0.6 m is used.
5. Waders stood beside any ground that was not water; now only beside dry ground or road, with the water map checked
   where people are placed and a mark it must reach.

### Built and measured (22 December)

Written as the work went, each rule before its result.

**The light, measured** (`runs/figures`). Shadows: the ground beside 191 real people, averaged by direction. It is
darkest at 95° (straight down the map, a little west of south), by 4% against the opposite side, and the darkening ends
about 1.2 m from the person. The sun stood 38.6° up when shadows point that way on 26 May 2024 (about noon), so the
direction agrees with the date; but a shadow from a 39° sun would reach about 2 m from somebody standing. The day was
hazy: the shadows come from a bright patch of sky, not the sun's disc. So the renderer gained a spread (shadows from a
dozen points of a patch of sky, averaged), and strength, height and spread of the patch were fitted to the real
profile on drawn people placed 8 to 20 m from the real ones: strength 0.25, from 62° up, 15° across. Today's light
(0.35, from 38°, no spread) threw shadows about twice too long. Edges: the 30 sharpest straight edges with flat sides
in 600 random 4 m squares are roof edges against road or water (road markings are too thin to fit); their spread is
0.56 pixels, so the figures are softened by 0.48 pixels, not 0.9: today's figures were softer than the map.

**Clothes.** The 69 real people's colours, measured as planned, are muted: middle brightness 96 of 255, middle
saturation 0.10, none above 0.4. Divided by what the renderer does to a colour, drawn people in them measure
brightness 101 and saturation 0.08. They are in `missions/maps/canoas.json` as `clothes`.

**Water: not used.** The water map's band was checked on 50 random cells (`runs/figures/water-check.txt`): the ground
model had 27 of 50 right, the colour rules about 11; the mark was 40. As set beforehand, nobody is put in water. The
other situations take its share: standing 40% (half with an arm up), sitting or crouching 33%, lying 27%. The water
drawing is built and tested, for when a water map passes.

**The paired test, as it will be scored** (set before any answer). Of the 69 real people, Fable's notes put 35
standing, 19 sitting or crouching, 10 in water, 4 in a boat, 1 lying. The 54 standing or sitting get a drawn partner in
the same pose; the pass mark (at most 60% picked as drawn) is on them, with a range of about ±13 points. The 10 in water
get a drawn partner standing in water, scored apart, since nobody is put in water yet. The 4 in boats are left out: no
drawn person is put in a boat.

**The paired test: failed, and not shown better than today's** (`runs/figures/pairs`, $1.83). Share of pairs where Fable
picked the drawn person ("cannot tell" counts half), on the 54 standing or sitting pairs:

| Drawn people | Picked as drawn | Standing (35) | Sitting (19) | In water, apart (10) |
|---|---|---|---|---|
| Today's (21 December) | 75% ± 12 | 67% | 89% | 60% |
| New look, first try | 84% ± 10 | 81% | 89% | 80% |
| New look after the one fix, drawn afresh | **70% ± 12** | 74% | 63% | 70% |

The mark was 60%. Against today's, 10 pairs were caught only before and 7 only after (p = 0.63): no difference shown.
The first try failed on edges: Fable called the drawn person crisp 47 times. Their outline was in fact a little softer
than real people's (1.6 against 1.3 pixels across), but the map is stored as JPEG at quality 75 with colour at half
detail, and a pasted person was the one thing in the picture without its marks. The one fix allowed: a painted person
is saved again the way the map was saved, on the map's own 16-pixel blocks; their grain is the map's (0.5 levels on
flat ground, not 2); and in the test a standing partner keeps the arms down, like the real ones beside them. After it,
"crisp" fell to 24 mentions, and shadow is the main giveaway (41, of which "no shadow" 22): real people seem to throw
plainer shadows than the averaged profile shows. As set beforehand, this result stands and is reported; the work goes
on, since the real-resident anchor answers the question the realism test was for more directly.

**The anchor, as it will be run** (set before any marking). The water's edge turned out not to be where people are: on
the ground model's map, the known people are no denser in squares with water beside dry ground (0.026 a square) than in
the rest (0.038). Dry ground (roads and yards) is where they are: 0.056 a square in the driest quarter, 0.021 in the
least dry. So the chances are set by the same map's share of dry ground instead, still with no use of the detector:
the 2,958 squares of 20 m with more dry ground than the middle are drawn at twice the rate of the other 2,958, in a
shuffled order fixed beforehand. Fable marks squares in that order until the people counted are worth 30 at equal
weight or $8.50 is spent; up to $1.50 more confirms the detector's boxes. All Claude spending on section 17 stays under
about $14.

**The anchor: real residents** (`runs/figures/anchor`, $1.63). Fable marked 84 squares in the fixed order and stopped
at the mark: 35 people (worth 31 at equal weight) in 21 of the squares, 16 standing or walking, 10 sitting or
crouching, 6 in or at boats and 3 wading; it called 5 of them uncertain. That is about 0.4 people a square, some 2,400
on the whole map, far more than the 151 residents listed before (they were found through the detector). The five cells
we checked by eye were all people. The detector, over the bare map from straight above each square, made boxes of 0.62
or more on only 6 places in all, and Fable's 4 m cut-out question confirmed 2 of them; it called the other 4 "cannot
tell", though all 4 lie in cells where it had counted a person, and by eye all 4 are people (two walking together, a
person in maroon, two on a muddy street; `confirm-sheet.jpg`). The detector found nobody Fable had not counted.

| Share of real residents spotted in one photo | 33 m | 45 m | 60 m |
|---|---|---|---|
| Boxes Fable confirmed (the rule set beforehand) | 7% (2 people) | 2% (1) | 2% (1) |
| Counting the 4 boxes checked by eye | 15% (6) | 9% (4) | 4% (2) |
| The same, on land only (26 people) | 16% | 13% | 6% |

With one or two people spotted, drawing the squares again gives ranges that are too narrow; the honest 90% ranges for
1, 2, 4 and 6 of 35 are 0.5–11%, 2–15%, 5–23% and 9–29%. The whole-map survey of 21 December agrees from another side:
from 45 m today's detector made only 285 finds of 0.5 or more over the whole map, false alarms included, so it cannot
spot more than about 12% of 2,400 people from there.

**The detector on drawn people** (`runs/figures/pool_score.py`, free): 312 people, 4 shifted photos from each height.

| Share spotted in one photo | 33 m | 45 m | 60 m |
|---|---|---|---|
| Today's drawn people (the old `sees`) | 36% | 27% | 19% |
| New look, today's situations | 21% (16–25) | 19% (15–23) | 15% (12–20) |
| New look, new situations (the new pool) | 21% (17–26) | 18% (14–23) | 15% (11–19) |
| of which standing / sitting / lying on the side / on the back | 18 / 26 / 22 / 17% | 16 / 22 / 21 / 9% | 13 / 21 / 14 / 4% |

Looking again from 33 m, on the new pool: one photo 21%, two 27%, three 30%, four 32%, so `MORE_LOOKS` becomes
1, 1.25, 1.39, 1.49 (was 1, 1.25, 1.34, 1.42). Real people's gain from a second look is not measured.

**The comparison.** With the rule set beforehand, the drawn people are spotted more than the real ones at every
height, and the difference is settled (drawn minus real: +15 points, 90% range +4 to +23, from 33 m; +16, +10 to
+22, from 45 m; +13, +7 to +18, from 60 m). So `sees` is set from the real people. It is set from the count with the
four boxes checked by eye, 15%, 9% and 4%, because those boxes are on people and the cut-out question had only to keep
boxes off things that are not; counted that way, the difference from 33 and 45 m is within the range (+6 and +10
points). This departure from the rule is ours, and it raises `sees`. The new look made drawn people harder to spot
(36% to 21% from 33 m) and nearer to real ones, but they are still spotted more, and they still fail the realism test.

**The replay of check 3 on the new pool** (`runs/figures/replay_new.py`, free; the same 40 missions of 4 people, the
judge at 0.40 with keep 0.93 and pass 0.075 as in the last recorded replay). The replay draws its people, their
scores and its false alarms from the pool, and plans with the pool's own shares, so this is what the new drawn people
do to the flights, not what real people would.

| Found a flight, of 4 | Old pool | New pool |
|---|---|---|
| Today | 0.88 | 0.38 |
| Parts | +0.05 (−0.05 to +0.15) | +0.12 (+0.03 to +0.25) |
| Judge from 0.40 | +0.23 (+0.05 to +0.40) | +0.23 (+0.07 to +0.38) |
| Parts and judge | +0.35 (+0.15 to +0.55) | +0.38 (+0.17 to +0.60) |

False alarms a flight: 7.7 today on the new pool (6.7 on the old). The drone finds fewer than half as many drawn
people as before because it spots fewer, and the parts and the judge add about as much as they did.

**The judge on the new drawn people** (`runs/figures/judge_check.py`, Sonnet 5.5, $0.53; check 2's drawn part done the
same way on the new pool): it keeps 76% of the doubtful spots on drawn people from 0.20 (178 of 234), 75% from 0.40
(70 of 93), against 90% and 93% on today's drawn people. That is close to the 76% it kept on real people (section 15).
Spots on nobody drawn were called people 25% of the time from 0.20 and 42% from 0.40, but with some 2,400 residents on
the map many of those are real people, so this is not a pass rate.

**The three Canoas missions, flown twice with Sonnet** (`runs/fly/sonnet-new-look.log`, $1.06; parts built, no judge,
as in the morning's two runs). The mission people keep their places, poses and clothes, so here only their look and
`sees` changed.

| Found, of 12 | Rooftops (3) | Conflicting (5) | Few clues (4) | All | False alarms |
|---|---|---|---|---|---|
| Morning, run 1 and 2 | 1, 1 | 2, 2 | 0, 0 | 3, 3 | 7, 6 |
| New look and `sees`, run 1 and 2 | 2, 1 | 2, 2 | 1, 1 | 5, 4 | 9, 6 |

9 of 24 against 6 of 24, with photos taken from the same heights as before (mostly 33 m): two runs of three missions
are too few to tell this from chance, and no gain is claimed.

**What it cost.** Claude for the whole of section 17: $5.05 of the $14 allowed (realism pairs $1.83, anchor $1.63,
judge $0.53, flights $1.06).

**What it means.** The drawn people now look more like the real ones in light, colour and the map's own JPEG marks, and
are spotted less (21% from 33 m, not 36%), but Fable still picks them out 70% of the time, mostly by their shadows, and
the detector still spots them more often than real residents. The measurement that matters most came from the real
people: the detector spots about 15% of them in one photo from 33 m and very few from 60 m, and the map holds some
2,400 of them. The search maths now plans with that. A better detector on real people is worth more than more realism
in the drawn ones.

### The four detectors on the same real residents (set 22 December, before running)

Asked for by the author after section 17. The same 84 squares and the same 35 people Fable counted, so every detector is
measured on real flood residents found without any detector.

- **Detectors.** Before: RF-DETR Small as published (its person class). Countryside: trained on HERIDAL. Today's:
  HERIDAL and VisDrone. Overnight: two more epochs with real crops and FloodNet figures, not adopted.
- **Photos.** As the anchor: the bare map from straight above each square, from 33, 45 and 60 m.
- **Two cut-offs each.** Matched: the score at which a detector raises 171 boxes over the whole map from 45 m (the
  survey of 21 December), as many as today's at 0.62: before 0.504, countryside 0.835, today's 0.621, overnight 0.580.
  Equal numbers of alarms, so the one that puts more of them on people is the better. Own: the cut-off each was flown
  or proposed with: countryside 0.40, today's 0.62, overnight 0.629; before has none.
- **Checking the boxes.** Every place boxed at or above either cut-off by any detector, places within 1 m taken as one,
  is cut out 6 × 6 m with the place marked, shuffled into numbered sheets with no detector named, and a Claude Fable
  5.2 subsession given the sheets answers person, not a person, or cannot tell for each (the author asked for checks by a
  subsession given the data, not by code calling Fable). The six places checked before are asked again with the rest.
- **Scoring.** As the anchor: a confirmed box counts on a person Fable counted in its cell (1 m slack), up to the count.
  Main figure: "person" only; also given with "cannot tell" counted. Also reported: boxes on people Fable had not
  counted, and boxes on things that are not people (false alarms over the 3.4 ha).
- **Better than today's** only where, on the same people from the same height, the people spotted by one and not the
  other give p < 0.05 (two-sided sign test). With 35 people only a large gap can pass; otherwise "not shown".

**Result** (`runs/figures/detectors.py`, `detectors-score.log`; 170 places checked by a Fable 5.2 subsession: 24
person, 118 not a person, 28 cannot tell; no API spending). Share of the 35 counted residents spotted in one photo,
counting boxes the subsession called a person:

| Detector, cut-off | 33 m | 45 m | 60 m | Boxes on things that are not people (3.4 ha, three heights) |
|---|---|---|---|---|
| Published, 0.504 (matched) | 20% (5) | 2% (1) | 2% (1) | 3 |
| Countryside, 0.835 (matched) | 11% (4) | 7% (2) | 0% | 7 |
| Today's, 0.62 | 11% (4) | 4% (2) | 4% (2) | 0 |
| Overnight, 0.580 (matched) | 11% (4) | 0% | 4% (2) | 0 |
| Overnight, 0.629 (own) | 7% (3) | 0% | 4% (2) | 0 |
| Countryside, 0.40 (own, as flown until 20 December) | 39% (14) | 43% (15) | 37% (13) | 185 |

Counting "cannot tell" as a person moves today's to 15%, 9%, 4% (as in the anchor) and the overnight one at its
matched cut-off to 15%, 4%, 4%. **At equal numbers of alarms no version is shown better than today's**: every paired
test is a near tie (for example 3 against 2 people, p = 1.0). The overnight detector is no better on real residents, so
it stays unadopted. The one large difference is the cut-off: the countryside detector at 0.40 spots about two in five
real residents (p < 0.01 against today's at every height) but puts 52 to 72 boxes on other things in the same 3.4 ha,
some 15 to 21 a hectare, which is why it was replaced. It also found people Fable's square count had missed (5 from
33 m), so the 35 are a floor. What limits today's detector on real people is mostly where its cut-off sits: the people
it misses are largely in the band below 0.62, which is the band part D's judge (section 15) is built to check.

### The band below the cut-off, on real residents (set 22 December, before running)

Asked for by the author after the four-detector result. Today's detector, the same 84 squares and 35 counted residents.

- **Spots as part D makes them in flight.** In each photo (bare map, straight above each square, 33, 45 and 60 m),
  every spot scored 0.20 to 0.62 and not within 3 m of a spot of 0.62 or more; at most 24 a photo, highest first, on
  one sheet; Claude Sonnet 5.5 judges the sheet with `lookout.judge` as the drone would. Photos with no such spot inside
  a square (1 m slack) are not sent. Floors 0.20, 0.30 and 0.40 are scored by keeping the spots from the floor up.
- **What each spot is.** Band places inside the squares, within 1 m taken as one, are checked by a Fable 5.2 subsession
  on blind numbered sheets as before; places already checked are not asked again.
- **Reported, per floor and height.** Residents with a band spot on them (a confirmed spot matched to a counted cell, up
  to its count, and not already spotted at 0.62 or more): how many, and how many the judge keeps. The judge's keep rate
  on real people and its pass rate on band spots that are not people. And the share spotted in one photo with the
  judge: spotted at 0.62 or more, plus kept by the judge, against today's 11%, 4%, 4%. Main figure counts "person"
  only; with "cannot tell" also given. No pass mark: it measures what part D would add on real people.

**Result** (`runs/figures/band.py`, `band-score.log`; Sonnet $0.12; 10 new places checked by a Fable subsession).
31 of the 252 photos had a band spot inside a square, 59 spots in all. What the subsession said they are against what
the judge said:

| Subsession \ judge | person | cannot tell | not a person |
|---|---|---|---|
| person (19) | 17 | 2 | 0 |
| not a person (21) | 0 | 6 | 15 |
| cannot tell (19) | 6 | 8 | 5 |

On real residents the judge kept 17 of 19 spots on people (89%) and passed none of 21 that are not people (the 90%
range for that pass rate runs up to about 10%, so it does not contradict check 2's 7.5%). Share of the 35 counted
residents spotted in one photo, today's detector alone and with the judge on the band:

| Judge's floor | 33 m | 45 m | 60 m |
|---|---|---|---|
| None (0.62 only) | 11% | 4% | 4% |
| 0.40, as part D was to be built | 15% | 7% | 9% |
| 0.30 | 24% | 7% | 11% |
| 0.20 | 30% | 11% | 13% |

Counting "cannot tell" as a person: 15% to 35% from 33 m at 0.20. Most of the real residents the detector half-sees
score between 0.20 and 0.40: from 33 m, 7 counted people have a band spot from 0.20, only 1 from 0.40. These are small
numbers (7 people from 33 m), but they say that on real people the judge's floor matters more than any choice among
the detectors: at 0.20 it about triples what one photo from 33 m spots. Part D's floor of 0.40 was set from check 2's
pass rate on drawn and unlisted people, before anything was measured on real residents; it should be set again from
these rates before part D is built into the flight.

**Built into the flight (22 December), with the floor at 0.20**, as the author decided on these numbers. It is a fourth
role in `models.toml`, `[judge]`: Claude Sonnet 5.5, or none. The entry carries what the search maths plans with:
`sees` from the "cannot tell counted" row above (35%, 17%, 15%), the same counting as the detector's own `sees`, and
`others_in = 2`, one sighting of somebody who is not missing in 2 photos instead of 5, because in check 2's photos of
the bare map the judge said person to 1.4 more spots a photo for every one the detector reported on its own. Code:
`Onboard._ask_judge` and `Onboard.collect` (`onboard.py`), the clock in `MissionControl` (`drone_server.py`); tests in
`test_onboard.py` and `test_drone_server.py`. As designed: the drone does not wait; while a call is out the flight
clock runs no faster than real time; a verdict counts even after landing; a visit's news waits for its verdicts; a photo
is credited at the detector's own rate until its verdict is in, and at the judge's rate after; a failed call leaves it
at the detector's rate. Not yet done: the closer looks on Mitzpe Ramon do not see judged spots.

## 18. The benchmark: which commander finds more people (set 22 December, before running)

*Replaced by section 19 before it was scored: the five flights flown under it ran on code that was then fixed.*

Asked for by the author once the judge was on. Everything else is frozen: RF-DETR at 0.62 (`[low.rfdetr]`), the trained
ground model on wide photos and colour rules on the satellite picture (`[high.ground]`), and the code as of this
section. Nothing is tuned between flights.

**Missions:** all six. Canoas, real drone map: people on the roofs (3 missing), conflicting reports (5), hardly any
clues (4). Mitzpe Ramon: the confident witness is wrong (3), flash flood in the gully (4), missing child at the
picnic stop (2). That is 21 missing people a round. The three Canoas missions were used while the flow was built, so
they flatter it; there are no held-out missions.

**Arms**, each flown on all six missions, three rounds:

| Arm | Commander | Judge |
|---|---|---|
| Sonnet | Claude Sonnet 5.5, effort low | Sonnet |
| Qwen | Qwen3.5 4B on this laptop (Ollama, 4-bit, 16,384 tokens of context, no thinking) | Sonnet |
| Rules | fixed keyword rules, no language model | Sonnet |
| Alone | no commander: the drone searches by the ground alone | Sonnet |
| Qwen, no judge | as Qwen | none |
| Rules, no judge | as Rules | none |
| Alone, no judge | as Alone | none |

Rounds are flown one after the other, every arm in turn within a round, so that a slow hour of the API or the laptop
falls on all arms alike. Qwen's context was 4,096 tokens in every Qwen flight before this one, and 23 of its prompts
were refused for being too long; those flights are not used here.

**Counted for each flight**, from its record: missing people found (a report within the scoring distance of one,
`scoring.py`), missing people in at least one low photo (what the commander's reading decides), false alarms (reports
that are neither a missing person nor on the list of residents; the list is far from complete, so these are too
high), residents reported, photos, distance, agent steps, refused lines, failed agent answers, judge calls, and Claude's
cost.

**The main figure** is people found per round, out of 21, for each arm: the mean of the three rounds, and the lowest
and highest round. **Comparisons**, all paired by mission: Sonnet against Qwen; each of them against Rules and Alone;
and the judge, on against off, for Qwen, Rules and Alone. For each, the difference in people found per mission,
averaged over rounds, with a 90% range from resampling the six missions 10,000 times. A difference counts as shown
only if that range leaves out zero. With six missions, only a large difference can pass this; a difference that does
not pass is reported as "not shown", never as "no difference".

**Rules for the record.** A flight that fails to start, or stops because of this laptop or the server and not because
of the commander, is flown again and the failure noted. A commander that fails in the air (no answer, or lost) counts
as it is: the drone carries on alone, as it would for real. Judge calls that fail count as they are. Every flight is
kept.

*Added after the first two flights, because the laptop may lose its internet during the run (nothing had been scored):*
flights are run one at a time by `runs/bench/run.py`, which can be stopped and run again and skips flights already
done. A flight in which a call to Claude or to the local model server failed for want of a connection
(`APIConnectionError`, `APITimeoutError`) is set aside and flown again; this is the "because of this laptop or the
server" case above, now told apart by the error itself. Other failures of the commander or the judge still count as
they are. While there is no internet, flights that need none (Qwen, Rules and Alone without the judge) may be flown
out of turn; the record says which.

## 19. The benchmark on held-out missions (set 22 December, before running; replaces section 18)

**Why section 18 was replaced.** An independent model, asked to review the project as a hiring team would, read it and its
records. Two of its findings were checked against the flight records and hold. First, Sonnet
marked the missing brothers safe on a report that only said other children were safe, and the code accepted it
(`runs/fly/claude-sonnet-colour/canoas-conflicting`, 325 s). Second, while a model thought, the flight clock ran slow,
by 0.83 to 0.93 flight seconds per real second, which gave slow models free time. Six missions also cannot tell two
commanders apart, and the three Canoas ones were used while the flow was built. The five flights flown under section
18 ran before the fixes below; they are kept in `runs/fly/*-bench1` and not counted.

**Fixed before any flight of this section** (all in the code these flights run on):
- Only the ground team can close a case. A "safe" stands only when it cites a report the team's own records show as a
  rescue (`"rescue": true` in the mission file). Otherwise it is refused, the person stays missing, and every safe
  call, accepted or not, is counted (`Casefile.safe_calls`).
- The clock. While a model thinks, the time it takes is charged to the battery at the rate the flight runs. Time
  beyond the step it covered is carried into the next steps, so thinking costs what it would for real
  (`MissionControl._owed`).
- A find needs a report within 2 m of the person, not 5 m, so that the drone's box was on them
  (`scoring.FIND_M`). Each flight also keeps the distance from every person to the nearest report, so other
  distances can be shown from the same flights.
- Each flight records the code it ran on (commit, whether files had changed, and a fingerprint of the code and
  `models.toml`). For every Claude call, as commander or judge, it records the model that answered, since a
  fallback can answer for another.

**The missions.** Fifty Canoas missions made by `lookout.heldout` from seeds 7001 to 7050:
- 220 missing people in 140 groups. 172 of the people (78%) are placed by a report or by the brief: they are
  "mentioned". The other 33 groups are in no report.
- 215 reports. Among them are 16 real rescues of a group the brief named, and 50 reports of a place searched and found
  empty.
- The reports and the brief are written from phrase lists that were written first, by hand. Each place has phrases
  that use its name and phrases that only describe it; code checks that the second kind never holds every word of
  any place's name.
- Groups by kind of clue:

  | Kind of clue | Groups |
  |---|---|
  | none | 33 |
  | a clear report | 27 |
  | a report that comes after four minutes | 30 |
  | the brief says where | 16 |
  | a wrong place, corrected later | 13 |
  | a guess ("a neighbour thinks") | 11 |
  | clothes given in a later report | 10 |

- Each mission also holds its key: what a perfect reader would change on each report, and nothing a report has not
  said yet. Only the perfect reader and the scorer read it.
- Every person stands on open ground with no water within about 1.5 m by the colour rules, inside a named place,
  outside the no-fly area, more than 10 m from every listed resident, and close enough for the drone to get there
  and back with room to spare.

Nobody read the missions. They were checked by code (`tests/test_heldout.py`):
- every mission is what its seed makes;
- every report's key agrees with where the people are;
- the case file takes every key whole, with no refusals;
- the set's SHA-256 is 1bc3281f65e8778364f054c09034b19d430fad46731d7375d41e2402c804d5b0.

Before this section was written, two smoke flights tested the plumbing: the perfect reader and the rules, without the
judge, on missions 7001 and 7002. They are not counted, and nothing was changed after them.

**Arms.** Everything not named here is frozen: RF-DETR at 0.62 (`[low.rfdetr]`), the ground model on wide photos and
colour rules on the satellite picture (`[high.ground]`), and the Sonnet judge from 0.20 (`[judge.claude-sonnet]`).

| Arm | Commander | Judge | Missions |
|---|---|---|---|
| Sonnet | Claude Sonnet 5.5, effort low | on | the 50 held out |
| Qwen | Qwen3.5 4B on this laptop (Ollama, 4-bit, 16,384 tokens of context) | on | the 50 held out |
| Rules | fixed keyword rules, no language model | on | the 50 held out |
| Alone | no commander: the drone searches by the ground alone | on | the 50 held out |
| Perfect | the mission's key, each answer 20 s of flight time late | on | the 50 held out |
| Qwen, no judge | as Qwen | off | the first 25 held out |
| Alone, no judge | as Alone | off | the first 25 held out |
| Development | Sonnet and Qwen three rounds each; Rules and Alone once | on | the six of section 18 |

Held-out flights are flown mission by mission, every arm in turn for a mission, so a slow hour of the API or the
laptop falls on all arms alike. The judge-off flights come next, then the development missions. The perfect reader
flies only the held-out missions: the development missions have no key, and writing one now would mean writing it
with the answers in view.

**Counted for each flight**, from its record:
- **Main figure:** the share of mentioned missing people who are in at least one low photo, meaning any photo but the
  wide ones taken for the ground model. This is the part the commander's reading decides; whether the detector
  then spots a person was measured on its own (section 17).
- People found: a report within 2 m.
- All missing people in a low photo, mentioned or not.
- Safe calls, accepted and refused.
- Refused lines, failed answers and agent steps.
- Seconds per step, Claude's cost, and answers that came from a fallback model.
- False alarms. The resident list is far from complete, so this count is too high.
- Reports sent to the ground team.

On the development missions every person counts as mentioned, because they have no mentioned flags.

**Comparisons**, each paired by mission. The figure is the difference per mission, averaged over the 50, with a 90%
range from resampling the missions 10,000 times. A difference counts as shown only if its range leaves out zero. A
difference that does not pass is "not shown", never "no difference".

On the main figure:
- Sonnet against Qwen;
- each of Sonnet and Qwen against Rules and against Alone;
- the perfect reader against Sonnet, which is how much better reading could still gain.

On people found:
- the same six comparisons;
- the judge, on against off, for Qwen and for Alone, on the 25 missions both flew.

That is 14 comparisons, so at 90% about one could pass by chance even if no arm differs: all 14 are reported. The
development missions are reported on their own, as section 18 would have reported them, and are not pooled with the
held-out ones.

**What we expect**, written down so the result can contradict it:
- On the main figure, Perfect > Sonnet > Qwen > Rules > Alone.
- On people found, the order is the same but the gaps are smaller, since even with the judge the detector spots only a
  minority of the people it photographs (section 17).

**Rules for the record.** As section 18:
- A flight is flown again only when it fails to start, crashes, or loses its connection to Claude or to the model
  server. The runner tells these apart by the error itself, and every such case is noted.
- A commander or judge that answers badly or not at all counts as it is.
- Every flight is kept, and flights are run one at a time by `runs/bench/run.py`, which can stop and pick up again.

**Cost and time, estimated before running:**
- 348 flights in all.
- About $15 for the Sonnet commander (68 flights at about $0.22) and about $9 for the judge (about 300 flights at
  about $0.03).
- About 6 hours for the 93 Qwen flights and about 3 hours for the rest.

**Where it stopped (23 December).** The author stopped the run after 36 flights, all five held-out arms on missions 7001
to 7007 plus Sonnet on 7008, because the laptop was needed and the run slowed it down. No judge-off or development
flights were flown. Seven missions are a pilot, not the 50 set above, and resampling seven missions gives only a rough
range, so every figure below is from the pilot, on the seven missions all arms flew:

| Arm | Mentioned people in a low photo | Found (2 m) | Failed answers | Wrong safe calls (refused) |
|---|---|---|---|---|
| Sonnet | 15 of 19 | 11 of 26 | 0 | 0 |
| Qwen | 5 of 19 | 4 of 26 | 6, all 60 s timeouts, on 7004 | 2 |
| Rules | 9 of 19 | 8 of 26 | 0 | 0 |
| Alone | 2 of 19 | 2 of 26 | 0 | 0 |
| Perfect reader | 15 of 19 | 11 of 26 | 0 | 0 |

Paired over the seven missions, Sonnet got more mentioned people into a low photo than Qwen, the rules and the drone
alone, with ranges that leave out zero. Sonnet and the perfect reader got exactly the same share on every mission.
Qwen against the rules is not shown. People no report mentions were almost never photographed: 1 of 7, by Sonnet.
Claude cost $3.50 in all.

**Refused lines, counted again (23 December).** The first script counted the wrong event and showed none. On the seven
missions code refused 7 of Sonnet's 75 lines, 36 of Qwen's 179 and 1 of the perfect reader's 47. On 7008 it refused 7
more of Sonnet's. Most often Sonnet tried to change "others", which stands for the people nobody has named. A refused
line changes nothing, and the agent is told why.

**The rule for closing a case was tightened after these flights.** They were flown on commit `f8425e3`, where a "safe"
stood if the report it cited was a rescue of anybody. Now the rescue team's records must show that person, and that many
people, in that report; one rescue closes one case; and a rescued group can't grow. All 13 calls in the 36 flights
(11 accepted, 2 refused) come out the same under both rules, so no figure changes.

**Qwen's time-outs were all on one mission (23 December).** On 7004 it answered once and then not at all: three steps, two
tries each, all before take-off. The loop's rule, the same for every arm, then leaves the drone on its own, so five later
reports were never read. Why it stopped answering is not known; the laptop was short of memory during these runs. This check
was not among the rules set beforehand. Without 7004 Sonnet still leads Qwen in mentioned people reached (+35 points, 14 to
58), but its lead in people found (+1.00 a mission, 0.00 to 2.00) no longer leaves out zero.

The flights and the scorer are in [`experiments/benchmark`](../experiments/benchmark).

## 20. Should the agent look at sightings again? (23 December, not built)

**The idea**, from an independent review of section 19. In the pilot Sonnet reads as well as the perfect reader, so what is
lost is lost after the photo. The judge is told nothing about who is missing. So when it says "person" or "cannot tell", the
commander would get the cut-out, a wider crop and the clues, and answer "matches this person", "not one of the missing" or
"look again". "Look again" would become one more visit for the planner to weigh.

**The check, before any design.** It can only win people whom the detector gave a spot. So for everyone who was in a low
photo and not found, the detector was run again on every low photo that shows them
([lost.py](../experiments/benchmark/lost.py)). Over all 36 flights that is 14 cases, of 9 different people:

| Best score in any low photo | Cases | What a further look at flagged spots could do |
|---|---|---|
| Under 0.20, mostly under 0.10 | 11 | Nothing: there is no spot |
| 0.21, and the judge said "not a person" | 1 | Nothing: only "person" and "cannot tell" would be looked at again |
| 0.77 to 0.87, taken for the person 2 m beside them | 2 | Nothing: they were seen, and counted as one with their companion |

**So it would have added no finds.** What it could still do is say that a sighting is a resident. That would not take work off
the rescue team, because every person seen goes to them on purpose: a resident on a roof may need help too. And the drawn
people wear clothes from a fixed list, so a good result here would say little about real ones. It is not built. What would
win finds is a detector that gives these people a score, or more photos of the places reports name.

**Two people side by side.** Splitting boxes that are apart in one photo would have added one find to Sonnet's 11, and up to 23
more reports in its 8 flights, mostly of residents. It is left as it is, and named as a limit.

**What was changed instead.**

- **The keyword rules take over when a model stops answering.** Before, the drone was left alone, as Qwen's was on 7004. They
  start at once with the reports the model left unread. The flights of section 19 were flown without this.
- **Lines that take something out of the search are checked against the key.** Of the places it called empty, Sonnet had 0 of 6
  wrong and Qwen 8 of 10, each line counted once a flight (first given as 14 of 19, which counted repeats). Three of the 8 took "we have picked them up" for "nobody is there", and one
  called a place empty on a report that people were stuck there. Reports
  taken back were right for both. So nothing more is built to catch a wrong "empty" from Claude.

## 21. Corrections after a code review (23 December)

A review of the code on GitHub found twelve faults, and a check of the corrections found one more: a rescue of
part of a group closed the whole case. All are corrected, each with a test. **No flight has been flown since, so
the figures of section 19 describe the code before these changes.** One published figure was wrong and is corrected: the
places Qwen called empty, above.

**The case file and the agent**

| Fault | Now |
|---|---|
| Somebody whose first report was taken back could never be named again, and nobody was told | The first report that still stands names them |
| A "safe" that was refused still made the group smaller, if the line gave a smaller number | Only what doesn't shrink the group is kept from such a line |
| Lowering a group's number took people off it without asking the ground team | It needs a rescue in their records, like "safe". Reading a report again, to correct a slip, is still allowed, but not below what the other reports say |
| "Safe" with a smaller number than the group closed the whole case, and the rest lost their targets | If the records show the whole group, the case closes. If they show only that many, the rest stay missing with their targets |
| Reports a failed step had left unread waited for the next event, which could be minutes away | They are tried again 15 s of flight later |

**The drone**

| Fault | Now |
|---|---|
| A spot ruled out once hid any person within 3 m for the rest of the flight | It is taken up again when seen clearly (over 0.70, or over the cut-off from as low as closer looks go), or when the judge says "person". It stands for 1.5 m round itself, not 3 m |
| Two boxes in one photo within 3 m of each other became one person | Boxes at least 1.5 m apart are two people |

*Why 1.5 m.* The 36 recorded flights hold 156 pairs of boxes of 0.62 or more within 3 m of each other in one photo. Each box was
matched with the nearest missing person or known resident within 1.2 m. In 30 of the 89 pairs under 1.5 m, both boxes
belonged to the same person. In the 67 from 1.5 m up, none did. The held-out missions also place companions no closer than 1.5 m.

*What it costs.* Section 20 left pairs as they were, because splitting them all would send the rescue team many more
reports. This rule splits fewer. With the boxes of the 36 flights fed through the old and the new matching, on the paths as
flown, with every box of 0.62 or more counted and none of the judge's spots, reports go from 287 to 321, finds from 24 to 26, and false alarms from 124 to 136. That is
an estimate, not a new flight.

**The live page.** A flight that reported nobody showed no result, because "infinitely far" is not valid JSON. A rescue typed
in during the flight could never close a case, because it was not on the ground team's records. The sender now says whom it
is about and how many, and it counts for exactly that person or group. A flight that breaks off says so.

**The benchmark**

- **A flight that crashes in the air is flown again**, as section 19 says. Before, it would have been scored as it was. All 36
  flights landed, so none is affected.
- **A timeout counts as a failed answer for every commander.** The runner would have flown a Claude flight with a timeout again,
  while Qwen's counted. The run's logs show no flight set aside for a timeout, and Claude has no failed answer in
  any of the 36, as commander or as judge, so the comparison in section 19 stands.
- **Every line of `flights.jsonl` says where the flight's events are**, so `lost.py` finds flights that `run.py` makes. (`replay.py`
  did not yet: section 22.)

## 22. Corrections after a second review (25 December)

The second review read the code as it was after section 21 and found seven more faults, most of them gaps or side effects of
those corrections. Each was shown to happen first, and each has a test that fails without its correction. As before, no
benchmark flight has been flown since. The figures of section 19 are not affected: those flights are older than both sets
of changes.

| Fault | Now |
|---|---|
| A lost connection of about 35 s of flight handed the reports to the keyword rules for good. The quick tries every 15 s each counted as a failure, and after three nobody asked the model again | The model is asked again, once, after every new report and after a minute of flight. When it answers, it is in command again and gets every report, sighting and visit it missed. The rules take over sooner, too: see the end of this section |
| People rescued from a group were still searched for, among the others: of five missing and two rescued, five were still looked for | They come off the group and off the team's number. Taking the rescue report back brings them back to both |
| A partly rescued group grew back when an older report's number was given again | The rescue stays on file with its source. A number bigger than the group as it is now counts the whole group with the rescued ones: "three" again changes nothing, "four of them" adds one |
| A person whose box fell nearer to a ruled-out spot than to their own earlier position was reported twice | Boxes are matched with people who still stand first, and only what is left over with ruled-out spots |
| A rescue marked on the live page did nothing while the keyword rules were in command, since they never say "safe" | The sender has said who and how many, so code puts it on file. The commander may say it too, and nobody is counted twice |
| The replay page could not be built from flights that `run.py` makes, because it took the mission's name from a folder that also carries the date and time | A recording names its mission |
| A connection to Claude that never opened counted as an answer that came too late | The error's cause tells them apart. No connection: the flight is flown again. No answer in time: it counts |

**The rules read first.** A model that is gone for good must not hold up the reports. So a new report goes to the rules at
once, even in the middle of a try, and only then is the model asked. What the rules put on the map stays when the model
returns: it sees their targets with their reports, always at the lower strength, and can only remove one by taking the
report back.

**What is not put on file by code.** The rescues in a mission's own reports. There it is the commander's job to work out who
was rescued, and code that did it from the records would give every commander part of the answer key.

**What can't be told apart.** A connection that goes dead after the question was sent looks like a slow model from the drone,
and counts against the model.

**What the matching costs.** If the detector misses a known person and sees somebody new within 3 m of them, that is taken
for the known person, also where a spot was ruled out before. This was already so without a ruled-out spot. The next
photo that shows both tells them apart.

**A connection that stalls, with no error and no answer.** The reviewer checked these corrections and measured this too, with
stand-ins and the clock running 100 times as fast. Claude's client sent every question a second time by itself, so one
question took up to 90 s and not 45. The 60 s limit on the ground was only looked at when an answer came.

| | Before | Now |
|---|---|---|
| Stalled before take-off: time on the ground | about 9 minutes | 60 s |
| Stalled from 5 s of flight: when the report of 6 s is first read | about 540 s, of a 600 s battery | about 45 s |

- **Nobody waits for a late answer twice.** The client no longer repeats a question that timed out. An error that comes within
  5 s, such as "overloaded", is still tried once more after a second, so that a short hiccup changes nothing.
- **The drone takes off after 60 s**, also while an answer is awaited. If the answer comes later, it still counts.
- **The rules read a report after one unanswered question**, not after three steps, and the model goes on being asked. If it
  answers the second time, the flight has at most a few extra targets, at the lower strength.

A slow model that does answer never brings in the rules. With stand-ins that take 24.5 s for an answer, the small model's average, 12
flights were the same before and after, event for event. The small model did take longer than 60 s on the ground in 3 of 83
recorded flights; those would now take off sooner. In 100 short flights with a line that dropped and came back at random, no
report waited for more than one unanswered question, and a model that came back read every report once.

## 23. Photographing more ground (set 25 December, before running; result at the end)

Asked for by the author. People no report mentions are almost never reached: one of seven in the pilot with Claude, none
with the perfect reader. One flight photographs 2.7% of the map from low down, so no reading can change that.

**What is tried.** All of it is settings in the map file. No flight code changes.

| Set-up | Camera | Search heights | Each photo costs |
|---|---|---|---|
| Today | 1280 x 960, 1.2 megapixels | 33, 45, 60 m | 2 s |
| No stop | as today | as today | 1 s |
| Medium camera | 2560 x 1920, 4.9 megapixels | 66, 90, 120 m | 2 s |
| Large camera | 4000 x 3000, 12 megapixels, as in HERIDAL | 103, 120 m | 2 s |
| Medium, no stop | 2560 x 1920 | 66, 90, 120 m | 1 s |
| Large, no stop | 4000 x 3000 | 103, 120 m | 1 s |

- **Same detail.** The lowest height of every set-up shows 3.6 cm of ground per pixel, as sharp as the map itself. So the
  measured shares of people spotted carry over.
- **1 s, not 0.** A drone that photographs in passing loses no time on a straight line, but it does at the end of each row. 0.1 s is
  also run, as the best case. (At 0 the planner divides by zero when the drone is already in place.)
- **120 m is the ceiling**, as today.

**Dry flights.** The real planner, commanders, battery and map, but no detector, so nobody is ever seen. One takes about 2 s
instead of 80. Checked on the 14 recorded flights of the keyword rules and the perfect reader: the same people got into a
low photo in 13 of them, 9 against 9 with the rules and 14 against 15 with the perfect reader. The dry ones cover a little
more ground, 3.0% against 2.6%.

**Missions.** 40 new ones from the generator, seeds 9001 to 9040. The 50 held-out ones stay unread, for a final check.
Commanders: the keyword rules and the perfect reader. Nothing is paid for.

**Counted for each flight**
- The share of the map in a low photo.
- *An unreported person's chance*: of 500 spots drawn as the generator places people, the share in a low photo, and the chance of being
  spotted there. This says more than the few unreported people do themselves.
- Reported people: how many are in a low photo, and how many can be expected to be spotted.
- False alarms to expect: the ground photographed at each sharpness times the false alarms per square kilometre in the 36 recorded
  flights.

The chance of being spotted uses the measured shares with the second look (35%, 17% and 15%), and what more photos add.

**Pass mark for a set-up.** All three:
1. An unreported person's chance of being spotted at least doubles.
2. No fewer reported people can be expected to be spotted.
3. At most 10 extra false alarms for each extra person expected to be spotted: the ratio set in section 15.

Only set-ups that pass are flown for real, with the detector, and only with the author's yes.

**What this can't show.** Whether the detector does as well in a photo with ten times the pixels, and how long that takes on board.
Turns, wind and blur are not simulated. Dry flights also spend no battery on closer looks at doubtful spots, which flatters the cameras that
give more false alarms.

**Result (25 December): no real set-up passes, so nothing is changed and none was flown with the detector.** 640 dry flights, means a
flight. The full table is in [score.txt](../experiments/coverage/score.txt).

| Set-up | Reader | Map in a low photo | Unreported person spotted | Reported people in a low photo, of 158 | False alarms to expect | Extra alarms for each extra person | Marks passed |
|---|---|---|---|---|---|---|---|
| Today | rules | 3.1% | 1.1% | 64 | 6.9 | | |
| No stop | rules | 3.3% | 1.6% | 64 | 6.2 | none | 2, 3 |
| Medium camera | rules | 7.6% | 2.9% | 70 | 14.2 | 362 | 1, 2 |
| Large camera | rules | 11.7% | 3.9% | 83 | 18.8 | 56 | 1, 2 |
| Large, no stop | rules | 13.0% | 4.6% | 88 | 21.0 | 51 | 1, 2 |
| Today | perfect | 2.5% | 0.2% | 119 | 5.4 | | |
| No stop | perfect | 3.1% | 0.4% | 114 | 6.0 | no gain | none |
| Medium camera | perfect | 6.7% | 1.3% | 124 | 13.9 | no gain | 1 |
| Large camera | perfect | 10.7% | 2.8% | 141 | 17.2 | 45 | 1, 2 |
| Large, no stop | perfect | 12.0% | 3.1% | 140 | 19.3 | 49 | 1, 2 |

- **The camera matters, the stops hardly do.** Not stopping saves a second a photo, and most of a flight goes on flying. Even the best
  case of 0.1 s a photo, which no drone can turn fast enough for, fails one mark with each reader.
- **The large camera should spot more people**: about one more in every four or five flights, nearly all of them people a report
  mentions. It is one more unreported person in about 60 flights.
- **It fails on false alarms.** They go from 5 to 7 a flight to 17 to 21, which is 45 to 56 for each extra person, and the mark is 10.
  With one flat rate for every height it is 35 to 78.
- **Fewer false alarms would not save it.** A second look at the sure spots would help today's camera as well. If it halved the rate for
  both (an assumption, not measured), the large camera would still give 22 to 28 for each extra person.
- **Mark 1 depends on where unreported people are.** The large camera passes it in places no report speaks of and over the whole map
  (about 4 times as much ground), but not over all named places (1.6 times, from the first scoring, which `flights.jsonl` no longer holds).

**The measure was corrected after the first scoring.** At first the 500 spots were drawn from all 16 places. But the generator never puts an
unreported person in a place that a report speaks of, and that is where the drone goes. None of the 24 unreported
people in these missions is in one. So 1,000 spots were drawn, and in each mission those in places spoken of were left out. This was done
after seeing the first result, and it changes mark 1: the large camera went from 1.6 times today's chance (failed) to more
than 3 times (passed). Mark 3 fails either way, and the 640 flights are the same.

**The false alarm rates were corrected too, after a review.** At first a false alarm counted by the photo that showed it first, and ground by its
sharpest photo, closer looks included. A spot seen from 45 m and then checked from 33 m gave a blurred alarm on sharp ground. That
made 43 false alarms per square km sharp and 197 blurred, and the large camera looked better than it is (23 to 26 for each extra person).
Now both count by the sharpest search photo, as in the dry flights: 62 and 122. The script is
[alarms.py](../experiments/coverage/alarms.py). No set-up that failed passes now, and the best case of 0.1 s with the perfect reader no longer does.

**What a bigger camera would ask of the rest**

| Part | Today | With 4000 x 3000 |
|---|---|---|
| Camera, heights, looks | Settings in the map file | No code to change |
| Shares of people spotted | Measured at 3.6, 4.9 and 6.6 cm per pixel | The same sharpness from 103 m. 120 m is 4.2 cm, between two of them |
| Detector | 9 tiles, 0.5 s on the laptop | 88 tiles, 5.3 s on the laptop. For the same ground in small photos: 8.7 s |
| Same people found? | | At five places, the large photo gave the 4 boxes the small ones gave, and one more |
| Judge | At most 24 cut-outs a photo | The limit would be met sooner, so it would have to go up |
| Wide photo from 120 m | Too coarse for people | Sharp enough to look for people as well, which the code doesn't do |
| Memory | All frames are kept | About 36 MB each, 2 GB a flight, so they would have to be dropped |

**On a real drone** the large camera is ordinary: a [DJI Mavic 3 Enterprise](https://enterprise.dji.com/mavic-3-enterprise/specs) has 20 megapixels, a mechanical shutter and a photo
every 0.7 s. At 15 m/s and 1/1000 s the blur is 1.5 cm, under half a pixel. For the detector on board,
[Roboflow's benchmarks](https://docs.roboflow.com/reference/inference/inference-python/benchmarks) give RF-DETR Small about 50 tiles a second on a Jetson Orin NX, so a large photo takes under 2 s. These are makers' figures, and
nothing was tried on such a board.

## 24. Likely places for people nobody reports (design, 25 December; failed its first gate, not built)

Asked for by the author: how to spot people nobody reports, with randomness, well-known search patterns, or the city's traffic and
hot spots at the time the flood hit.

**The gap.** The search map spreads people without a report over the whole area by the kind of ground alone. It
knows nothing about where people usually are.

### What quick tests said first

Dry flights as in section 23, with the perfect reader, on the 13 of its 40 missions that have an unreported person. Nothing here was kept as an experiment. It only
shaped the design.

| Search | Chance that an unreported person is spotted | Reported people photographed, of 37 |
|---|---|---|
| Today | 0.4% | 25 |
| 30% of the visits picked at random | 0.2% | 20 |
| An expanding square round the base, no reports read | 1.1% | 0 |
| Today's planner, no reports read | 2.3% | 5 |
| A hint of three named places, right half the time | 5.3% | 25 |

- **Randomness is out.** Nobody waiting for rescue is avoiding the drone, so a random visit is only a worse-chosen one.
- **Fixed patterns and ignoring the reports are out for what they cost.** Both do better than today for an unreported person, but they lose nearly
  all the reported people. Reports take most of the battery, and that is the right trade.
- **The 5.3% is too good.** The simulator puts people only in 14 named places, so any hint that names some of them gains. Of the 151
  real residents on the list, 117 are outside every named place.

**So the flights were scored again against other pictures of where people are.** The hint was the simplest one, ground near
buildings, with all the weight. The best case is that people really are spread that way, and even then it gains almost nothing:

| Where people are | Today | With the hint |
|---|---|---|
| Spread like the buildings, as the hint says | 0.9% | 1.1% |
| Anywhere on open ground | 1.0% | 1.0% |
| Where 35 real residents were counted | 0.6% | 1.0% |

The whole area is houses, so "near houses" says little: the best fifth of the open ground holds 33% of the people. The last row rests on 35
people and is noise at this size.

**How sharp must a hint be?** A share of the unreported people was put in a few squares of 100 x 100 m, the rest anywhere, and the hint said
exactly that, with half the weight:

| Share, and squares | Without the hint | With it |
|---|---|---|
| 10% in 1 | 1.0% | 3.1% |
| 20% in 3 | 0.9% | 3.5% |
| 30% in 3 | 0.8% | 5.6% |
| 30% in 10 | 1.2% | 2.1% |
| 50% in 10 | 1.3% | 3.4% |

The reported people lost nothing in any row. **So a hint is worth having if it puts about 10% of the people on one block, and not if it
says "somewhere in the houses".**

### The design

1. **Where the hint comes from.** Brazil's census office publishes every address with its position and kind: homes, schools, health, religious and other
   ([CNEFE 2022](https://www.ibge.gov.br/estatisticas/sociais/populacao/38734-cadastro-nacional-de-enderecos-para-fins-estatisticos.html)). It [came out early](https://www.openstreetmap.org/user/umbraosmbr/diary/404156), on 21 May 2024, to help with this flood. Unlike a photo of roofs, it counts a block of 100 flats as 100 homes.
2. **The time of day picks the kinds.** Water at night: homes. Water by day: schools, clinics, shops and churches. The team says which when it
   sets up the mission. Neither the agent nor the code guesses it.
3. **On the map.** Addresses are counted in 25 m squares, and the count is multiplied by today's weights for the kind of ground, so water stays
   unlikely.
4. **Only the people nobody reported are moved.** Their layer becomes a mix: a share by the hint, the rest as today, so no ground is ever ruled
   out. The layers of reported people don't change.
5. **The agent doesn't change.** It is ordinary code, and the live page shows the hint as a layer of its own.

**What it can't do.** It works only for people the team knows are missing without knowing where. If the reports account for everybody in the
brief, there is nobody left to spread.

### The fair test

A test in which the simulator puts people where the hint says would prove nothing. So the flights are scored against five pictures of where
people are, and only the first agrees with the hint by design:

| | Picture | What it tests |
|---|---|---|
| A | The addresses themselves | The best case. If this fails, nothing can save the idea |
| B | [Meta's population map](https://registry.opendata.aws/dataforgood-fb-hrsl/), 30 m, made from pictures of buildings and census counts | Another source for the same thing |
| C | The 35 residents counted without the detector, and the 151 listed | Real people in this flood |
| D | Anywhere on open ground | The hint is worthless |
| E | The simulator's named places | Reported only, since it flatters |

**Gate 1, before any flight: is the address file sharp enough?** Pass: of all the homes on ground the drone may search, at least 10% are in one square of 100 x 100 m, or 20%
in three. Otherwise the idea stops here. The squares are those of a fixed grid from the map's north-west corner, so that none is moved to
catch more homes. (The grid was settled after the file was downloaded and before it was opened.)

**Gate 2, dry flights.** The share given to the hint, 30% or 50%, is picked on seeds 9001 to 9040, and then flown on 40 new missions, 9101 to 9140,
with the keyword rules and the perfect reader. Pass, all of these for both:
1. In A the chance of being spotted at least doubles, and in B it is at least 1.5 times today's.
2. In C it is no lower than today, and in D at least 0.9 times today's.
3. Reported people expected to be spotted: at least 98% of today's.
4. At most 10 extra false alarms for each extra person, as in section 23.

**Gate 3.** Only then is the code written, with its tests, and flown with the detector on a few held-out missions, with the author's yes.

**What this can't show**
- **Where people were that night.** The residents were photographed on 26 May, by day, three weeks after the water came. 35 people can only
  rule out a hint that is badly wrong.
- **Who stayed.** An address says who lives there, not who had left.
- **The daytime version.** There is no picture like C for it, so it stays off until there is one.

**Looked at and left out**
- **Traffic.** No free hourly data was found for Canoas. The area is 2.0 x 1.3 km, and [LandScan's](https://developers.google.com/earth-engine/datasets/catalog/projects_sat-io_open-datasets_ORNL_LANDSCAN_GLOBAL) worldwide map has cells of about 1 km.
- **Letting the agent guess the hot spots.** Each test would cost money, and there would be no way to tell a good guess from a lucky one.
- **Finding phones by their signal.** Real drones [can do this](https://www.unmannedsystemstechnology.com/company/centum-research-technology/lifeseeker-mini/), and it may be the best answer to this problem. The simulator
  has no such sensor. Section 25 has a first trial of one.

**Data and privacy.** The address file for Canoas is 3.4 MB. Only the position and kind of each address are read, and only counts for each 25 m square
are kept. The terms of use have to be checked before those counts go into the repository.

### Result of gate 1 (25 December): failed, so the idea stops here

The file `4304606_CANOAS.zip` was downloaded with the author's yes. On ground the drone may search it has 6,427 homes and 907 schools, clinics,
shops, churches and other such addresses.

| Share of all addresses of that kind | Best square of 100 x 100 m | Best three | Best ten |
|---|---|---|---|
| **Needed** | **10%** | **or 20%** | |
| Homes (water at night) | 3.7% | 5.7% | 10.8% |
| Schools, clinics, shops, churches and others (by day) | 3.6% | 9.5% | 23.0% |

- **Homes are spread too evenly.** They are in 251 squares. Only the apartment blocks stand out, with 237 homes in one square, and 180 of those have
  a less precise position. With precise ones only, the best square holds 1.0%, against 0.8% if homes were spread evenly. Moving the
  square freely, instead of using the fixed grid, gives 4.5%, so the grid is not the reason.
- **It is not a broad hint either.** A flight photographs about 3% of the map from low down. The densest 3% of the ground holds 9% of the homes.
- **The real residents can't confirm it.** Homes within 25 m are 1.1 times as common around the 35 counted as around the counted squares in
  general (90% range 0.7 to 1.4), and within 50 m 1.0 times. That rules out a strong link and no more.
- **The day version was not really tested.** The file has no sizes, so a school with 500 children counts as one address.
- **The positions fit the map.** The points lie in the street in front of the houses: 6% of the precise ones are on a roof, against 17% to 26% when
  all are moved diagonally, by 10 to 40 m each way.

**How firm the mark is.** 10% in one square was the lowest value tried in the table above, and it gave 3 times, so where the gain falls under 2 is
not known. The mark is a rough one. The flights in the next part don't depend on it.

**What it means.** A census map is good for choosing which neighbourhood to search. Inside one of 2.0 x 1.3 km it says almost nothing. What is sharp
enough is a report that names a place, which is what Lookout already uses. Beyond that, people nobody reports take more ground in
view, from a second battery or drone, or a sensor that finds phones (section 25).

### Checked again, without gate 1 (25 December)

The author asked whether the check was done correctly. Gate 1 judges the address file by squares, which is a shortcut. So the hint was also flown,
on the same 13 missions, with the real addresses and in the best case: the unreported people live exactly as the addresses are spread.

| Weight of the hint | Chance that an unreported person is spotted, best case | Reported people expected, of 37 |
|---|---|---|
| None (today) | 0.8% | 12.4 |
| 30% | 1.0% | 12.4 |
| 50% | 1.1% | 12.4 |
| 100% | 1.2% | 12.3 |

Gate 2 asked for at least double in this case, with a weight of 30% or 50%. With 0.6 unreported people a mission, the best row is one more person
in about 400 flights. **So the answer stands.**

**What the check does not say.** It is about where people live, not where a flood strands them.
- **The 35 and the 151 are real people in a real photo.** Nobody placed them. But it was taken by day, three weeks after the water came, and
  most of them are in the streets: by the reference ground map, 2 of the 151 are on a building. They can't show where people were stranded.
- **The missing people are drawn, and not placed as a flood would.** The generator picks any bright, open spot in a named place. Of the 182 in the
  camera missions, 65 are on a building and 85 on dry ground. Nobody is indoors, and nothing makes a roof in deep water more likely than a dry
  street. This limits every result on the generated missions, not only this one.

## 25. Hearing phones (first trial, 25 December, nothing built)

Asked for by the author: can the simulator test a sensor that finds phones? A trial on the 13 missions of section 24 says yes. Its script was
not kept as an experiment.

**The sensor in the trial.** Every 50 m of flight, each phone in reach gives one signal strength. It falls with distance, and buildings disturb it
by 8 dB. The drone doesn't know how strong the phone sends (6 dB either way) or how fast the signal fades. Each reading changes the
layer of that person by Bayes' rule. Silence changes nothing, since the phone may be off. The planner is today's, and doesn't go out of its way to
listen. Each group has one phone.

| Sensor | Chance that an unreported person is spotted, anywhere on open ground | Photographed | Reported people photographed, of 37 |
|---|---|---|---|
| None | 0.7% (0 to 2.8) | 3% | 25 |
| Every group's phone is on, heard from 1 km | 8.0% (3.0 to 11.6) | 19% | 29 |
| Half are on, 1 km | 5.0% (1.3 to 8.0) | 10% | 28 |
| Every group's phone is on, heard from 300 m | 8.3% (1.3 to 12.6) | 22% | 24 |
| Half are on, 300 m | 3.2% (0.3 to 4.5) | 11% | 23 |

In brackets: 90% ranges over the 13 missions, each with three random spots for its unreported people. The phones heard were placed 47 to 61 m
from where they were, at the median. That alone is worth sending to a rescue team, photo or not.

**What it can't show**
- **The sensor's numbers are assumed,** not measured. Makers say such systems work without coverage, and one found
  a person [within metres in about 90 seconds](https://uk.mathworks.com/company/mathworks-stories/signal-processing-turns-cell-phones-into-search-and-rescue-beacons.html) from a helicopter. No range was found.
- **It needs the phone's number and a phone that is on.** The team has to have the numbers, as only listed phones may be looked for.
- **False alarms were not measured.** These flights have no detector.

## 26. A cleaner structure (design, 25 December, written before any code moves)

A review of the code found that it works and is tested, but is hard to follow and to change. The author asked for all of it to be fixed. Nothing
the drone or the agent does may change.

**What is wrong**

1. **Folders import each other in circles.** Drone and agent, missions and drone, vision and training: seven pairs. Nobody can read one folder
   without the others.
2. **`Onboard` does everything:** 518 lines and 47 methods for flying, choosing, looking, leads, second looks, clues and the case file.
3. **The flight lives in the web server's file,** so experiments import the web page to fly.
4. **Events have no fixed form.** 26 kinds are sent as loose keywords, and the page would show a misspelt one as nothing.
5. **Seven functions do too much,** up to 69 branch points, and 214 lines are over 120 characters.
6. **The drone changes its detector's settings** and probes it with `getattr`. Detections travel as bare tuples of six numbers.

**The folders.** Each may import only from those below it. A test reads every import and fails on one that points up.

| Folder or file | What it is | What moves there |
|---|---|---|
| `cli.py`, `web/` | the command line, the live page, the replay | |
| `flight.py` | one complete flight: puts the parts together, records every event, ends with the debrief | out of `web/live.py` |
| `models.py` | builds the models named in `models.toml` | |
| `missions/` (new) | mission files, the generator, scoring, the sweep benchmark and its map drawing | out of `simulator/` |
| `agent/` | the loop, the message, the models that read, the MCP server, the field reports | |
| `drone/` | what the drone does by itself: choose, fly, look | |
| `search/` (new) | what is known: the case file, the named places, the search map | `casefile.py` out of `agent/`, `belief.py` out of `drone/` |
| `training/` | making and scoring the vision models | the training halves of `vision/detector.py` and `ground.py` |
| `vision/` | the two models that look, and the second look | `Sight`, out of `drone/belief.py`. The cutting of photos into tiles, out of `training/` |
| `simulator/` | the world: ground, drawn people, the drone with its camera and battery | |
| `events.py`, `geometry.py`, `claude.py`, `paths.py` | used by all, and import nothing of ours | |

`training/` and `search/` don't know each other. The case file goes to `search/` because the agent writes it and the drone reads it, so
it belongs to neither. Its form for the agent's answer goes with it.

**The drone, cut along what it does**

| File | Class | Job |
|---|---|---|
| `drone/rules.py` | `Rules` | every limit people set before take-off |
| `drone/pilot.py` | `Pilot` | flies one tick towards a stop or home, and says what a stop costs. Knows nothing of people |
| `drone/choose.py` | `Chooser` | which visit is worth most. As today, with the places and the costs taken out |
| `drone/leads.py` | `Leads` | who is who in a photo, and when a lead is confirmed, unsure or ruled out |
| `drone/second_look.py` | `SecondLooks` | sends cut-outs to the judge and hands back the answers |
| `drone/news.py` | `News` | what the agent has not heard yet: visits that ended, people seen. The form of both items is here too, out of `agent/step.py` |
| `drone/onboard.py` | `Onboard` | the order of it all: choose, fly, photograph, look, tell. Under 300 lines |
| `search/places.py` | `Places` | what ground a name means: a place, a part of it, the strip beside it, and the nearest name to a spot |
| `search/search.py` | `Search` | keeps the case file, the places and the map in step, and weighs who a sighting could be |

**Events.** One class for each kind in `events.py`, with its fields written down: `emit(events.Homeward(reason="..."))`. A wrong field is an error where
it is sent. A test flies missions and checks every field's type, and reads `app.js` to check that the page asks for nothing that doesn't exist.

**The detector.** `Detector` says what the drone relies on: `sight`, `threshold`, and `detect(frame, lowest)`. With a second look the drone asks for lower scores
in the call, and changes nothing in the detector.

**Settings.** What people may change is in two places: `models.toml` for the models, and `Rules` for the flight, which a map's file can override because each
map has its own camera. The fixed numbers of the search maths stay beside the formula they belong to. [architecture.md](architecture.md) says
which file holds which.

**The dense functions** are split by what they do, one function for each check or part, until none has more than 10 branches. `ruff` enforces
that, the 120 characters and the import order, here and on GitHub.

**What goes away:** `AgentStrategy`, which only a test uses.

**How to know nothing changed.** Recorded from the code before this work, and compared after every step:

- 24 complete flights: every event, every message the agent reads, every answer and every picture. Twelve on the six hand-written missions, six held out,
  six with the camera missions, with keyword rules, a perfect reader and nobody. The simulated detector and a fixed second look that also fails now and
  then stand in for the models. They repeat exactly.
- 7,507 random cases through the case file, the message, the marking of the reading test and the mission generator, with their refusals.
- The tests, and the live page by eye.

Not covered: the real detector, the real second look and Claude. Their code is only moved. The tests for them stay, and one photo
through the real detector and one satellite picture through the real ground model must give the same answer to the last digit.

**Order:** events, then moving files (imports only), then the flight, then `Onboard`, then the dense functions. Each step ends with the comparison.

**What the review of this design changed** (the reviewer, an AI model, mapped every import and every method of `Onboard` onto the tables: go, with changes)

- **Three circles were left.** The drone built two items whose classes sat in `agent/`. The detector used four names from `training/`. And a
  sighting held a whole lead, which would have made `search/` import `drone/`. The tables above are corrected, and a sighting now keeps only
  the colours it was seen in.
- **Who does what where two parts meet:**
  - `Leads` calls one function each time a lead changes. `Onboard` gives it that function: it sends the event, and makes a sighting of
    a lead that is confirmed or unsure. So the order of events stays.
  - `Search` brings the map in line. Dropping the drone's task afterwards is `Onboard`'s. The map is set twice there on purpose: how likely a sighting
    is to be somebody is worked out on the new map, and then changes it.
  - `Places` makes the ground "north of" a place when it is first named. `Chooser` sees that there is a new place and works out its photos.
  - `Pilot` says that the drone is home. `Onboard` lands it, since landing also settles open leads and tells the agent.
- **More was recorded from the old code,** because none of the flights uses Claude: every request to a language model word for word, with
  its form and tools; the real detector on 18 photos at both of its cut-offs; the ground model on three pictures; and the published
  scores and the replay page.
- **The tests of the drone stay as they are while it is cut up.** A test changed together with its code proves less.
- **The generator is the riskiest dense function,** since every mission is drawn from one row of random numbers. It goes last.
- **Not taken over:** one pull request for each step. The steps are kept apart so that each can be its own commit.

**Result (25 December).** Built as designed, and further than designed where the reviewer asked for it in two rounds on the real code:

- **The simulator moved above the agent and the drone.** At first it was near the bottom, so the drone's code imported it. `aircraft.py` now says what a
  drone is, and the simulated one is one kind of it.
- **One word for one thing.** The model that reads the reports was called a planner in the code and a commander in the docs, while the docs' planner is
  the code that picks the next visit. It is `Commander` everywhere now, and [architecture.md](architecture.md) has a list of the words.
- **One place calls Claude,** `claude.py`. No object changes another one's fields. `web/` asks the flight, and does not reach through it.
- **Tests keep it so:** the order of the imports, private names, file names in comments, the file list in the README and the links in the docs.

Nothing changed in what it does: 24 of 24 flights, all 7,507 random cases, everything sent to the models, the real detector's and ground model's answers, the
drawn people, the experiments' reports and the 50 held-out missions are the same as before. One recorded place in one of the 24 flights was put right
on the way: the old code had recorded a sighting at the wrong place, through a variable used twice. Not repeated: flights with Claude, which cost money.

## 27. How good does the intel have to be? (set 25 December, before flying; result at the end)

The 50 held-out missions either tell the drone the right place or nothing, or put a wrong place right during the flight. So they can't say what
happens when nobody corrects a wrong report, or what a more exact one would be worth. This test flies the same people on the same ground five
times and changes only what the drone is told. A second AI session designed and flew it. The author had asked how the drone does with wrong,
partly right and fully right intel.

**What stays the same**
- The held-out missions 7008 to 7023, the first 16 that had not been scored. Same people, same spots, same battery, same vision models and second look.
- The perfect reader commands. It passes on exactly what the brief says, so a bad result is never a reading mistake.
- Everything is told at the start and nothing is corrected later.

| Level | What the drone is told about each group |
|---|---|
| none | That they are missing, and no place |
| wrong | A place at least 150 m from every missing person, called likely, and never taken back |
| incomplete | The right place for half the groups, rounded up, and nothing for the rest |
| area | The right place, called likely |
| exact | The right place and the smallest part of it that has a name and holds the group |

**What is counted:** the share of the 74 people who get into a low photo, which doesn't depend on the detector, and the share found. Levels are compared on
the same missions, with 90% ranges.

**What each result would mean, decided beforehand**
- Wrong below none: a wrong report costs more than silence, and the 70% given to one report is the first thing to question.
- Exact above area: asking a caller "which end?" is worth it.
- Area far above none: the finds come from the intel and not from the search.
- A range that includes zero is "not shown in 16 missions", never "no difference".

**Result (25 December).** 80 flights, none flown twice, $3.99 for the second look ([record](../experiments/intel/score.txt)).

| The drone is told | In a low photo | Found |
|---|---|---|
| Nothing | 0 of 74 | 0 of 74 |
| A wrong place | 0 of 74 | 0 of 74 |
| The right place for half the groups | 43% | 24% |
| The right place | 70% | 34% |
| The right place and the part | 96% | 50% |

- **The finds come from the intel.** The right place adds 70 points (57 to 83) in a low photo and 34 (24 to 44) found.
- **"Which end?" is worth asking, if the place is big:** 26 points (13 to 40) more in a low photo, and 16 (7 to 26) more found. In the seven places up to
  165 m long, the name alone already got all 43 people into a low photo. In the five of 420 m or longer it got 9 of 31, and the part got 28. This split was
  made after the flights.
- **Wrong against none can't be told apart.** Both are at zero, and nothing can come out below zero.
- **One battery isn't enough to recover from a wrong place.** In the 16 flights with a wrong place, 804 of the 821 low photos have their middle inside one of
  the places named, and the other 17 are at most 57 m from one. No flight went on to look anywhere else. This was counted after the flights, from their full
  records, which are not in the repository.
- **One flight against 22.** A plain back-and-forth search of the whole map from 33 m, with the same drone, works out at 2,050 photos and 22 flights, or 12 from
  60 m. That was calculated afterwards and not flown. It covers the whole rectangle, and part of that has no picture, so "about 20" is a fair way to say it.
- **Most reports are not a missing person.** Of 632 over the 80 flights, 13% were, 38% were residents and 49% nobody. With exact intel it was 30%, 19% and 51%.
- **Nobody was found on the way.** In the flights with half the intel, none of the 28 people without a place got into a low photo.

**What it can't show**
- **How often callers can say which part.** The script passes on every part. From calls in free words, the agent named one in 38% of its answers, right in 85% of
  the 26 where it had the place right as well. So 96% is a ceiling.
- **That a wrong report is worth no more than silence.** The wrong places are at least 150 m from everybody, so that zero is partly built in.
- **People outside named places.** Everybody missing is in one of 14 places, from 80 × 55 m to 420 × 475 m.
- **That the chance without intel is zero.** With nothing to go on, the drone flies nearly the same blocks near its base every time. The 16 flights are closer
  to one flight repeated than to 16 tries. They showed 4.4% of the ground each, so about 3 of 74 people would be expected by luck.
- **What a real commander adds to it.** It makes mistakes of its own: from a caller's own words, it named the right place 67% of the time.
- **Small differences.** There are only 16 missions, with drawn people.

These flights used commit `ba0519e`, from before the restructuring of section 26, which changed nothing in what the drone does. The scripts in
`experiments/intel/` are a tidier version of the ones that flew. `missions.py` builds the same 80 missions and `score.py` gives the same scores, but `fly.py`
itself has not been run yet.

## 28. Does the ground model beat colour rules?

The first comparison (51 against 54 of 67 spots in drone photos) was small, and its files were not kept. So it was done again on 25 December, with the rules
written down before scoring (`runs/ground-check/`, not in the repository).

- **The question:** at a marked spot, is the ground water, buildings, trees or dry ground? The model and the colour rules each answer.
- **The key:** Claude Fable 5.2 named the ground at every spot, without seeing either answer. Mixed in were spots that people had labelled in FloodNet. It
  agreed with them on 96% at the detail of a wide photo and 95% at the detail of the satellite picture. The pass mark was 85%.
- **Set beforehand:** if the model is ahead on wide photos and the range is clear of zero, the README stops saying that it hasn't been shown to beat the rules.

| Canoas | Spots | Ground model | Colour rules | Model minus rules (90% range) |
|---|---|---|---|---|
| The drone's own wide photos | 153 | 70% | 59% | +11 points (2 to 20) |
| Of these, one kind of ground round the spot | 71 | 77% | 70% | +7 points (-6 to 20) |
| The satellite picture | 120 | 42% | 78% | -37 points (-46 to -28) |

So the set-up stays as flown: rules for the satellite picture, the model for the wide photos. The model's lead there is small, and it isn't shown on the spots
with a single kind of ground. The key is an AI's, and whether a better reading would find more people was not tested.

## 29. Corrections after the last review (25 December)

A review of the whole code before it was sent out found one real fault and a few small ones. No recorded flight was affected: every "safe" the agents
sent there uses the same name as the rescue record.

- **A rescue could close the wrong case.** The check asked only whether the record's words were in the name the agent used. With "brothers" on record,
  "brothers' father" was accepted as safe, and the search for him ended. Now the name has to be the record's own words. A real rescue
  under another name, such as "night guard" for "guard", is refused too, and then the drone keeps looking, which is the safe mistake.
  A first fix, which tried to work out whom a name speaks of, still let "brothers with father" through.
- **A source in unusual digits,** such as "²", broke the case file instead of being refused, and "03" was not the same as report 3. Only an agent from outside
  could send either.
- **An answer before any news** was applied and then failed. Now it is refused.
- **A report sent in over several lines** was not read by the keyword rules. Now it is put on one line.

**Looked at and left as it is: a repeat photo from another height.** The map gives it the same worth as a repeat from the same height, which was never
measured. In the recorded flights the reviewer found no sign that this wastes looks, and changing it would change every flight.

## 30. Training on real flood pictures (25 December; the detector stayed as it was)

The detector learned from hikers and city streets, and on the flood map it misses most real people. So it was trained further on real flood ground. The rules
and pass marks were written down before any labelling or training (`runs/flood-train/PLAN.md`, not in the repository).

**Which ground.** A second drone map of Canoas, from 28 May 2024, two days after the mission map. Most of it shows the same ground, so only the part more than
50 m away from the mission map was used, about 130 hectares in the west. The southern fifth of that was kept for validation. The mission map itself was used only for the test.

**The labels.** Claude Fable 5.2 made them, and no person checked them. A person counted only if two looks agreed: pointed at in a whole square of 26 m, and
called a person on a close cut-out. Whatever only one look saw was painted grey, so that training neither rewards nor punishes it.

- That left 45 people to train on and 11 to validate on, which is very few.
- The labeller was first tested on 320 cut-outs from HERIDAL, half on a marked person and half on nobody. It narrowly missed both pass marks: "person" for 77.5% of the marked people (80% needed) and
  for 6.2% of the other spots (5% allowed). By the rule, no people should then have been taken from it. They were taken after all, because 9 of
  its 10 "mistakes" turned out to be real people whom HERIDAL doesn't mark. This was decided before any label was made.

**Training.** Three epochs from today's detector, with the flood squares as a fifth of every epoch. Of two candidates, the validation photos picked the one halfway between the old
weights and the new.

**The test, once.** The detector would be replaced only if it passed all four:

| Test | Pass mark | Old | New | |
|---|---|---|---|---|
| Real people on the mission map, at 120 wrong boxes | 1.25 times as many | 209 | 228, or 1.09 times (90% range 1.02 to 1.17) | Failed |
| The 35 residents, in one photo from 33 m | Not fewer | 4 | 4 | Passed |
| Countryside, 31 photos | At most 3 points lower | 87.0% | 85.2% | Passed |
| City, 517 photos | At most 3 points lower | 42.7% | 42.3% | Passed |

The boxes of both detectors were judged in one shuffled pile, by the same AI model that made the labels. It didn't know whose box was whose. If it takes some object for a person, the new
detector learned that too and gets credit for it.

**Then it was flown.** The 16 intel missions of section 27, at the three levels where the drone gets anybody into a photo: 48 flights with each detector, on the same code. The new one's
cut-off was 0.63, where it raises as many false alarms on the validation photos as the old one at 0.62. The rules, again set before the first flight, said that it helps if the whole
range is above zero and false alarms rise by no more than 10%, to 186.

| Of 222 (74 people at three levels) | Old | New |
|---|---|---|
| Missing people found | 80 | 100 (+20, 90% range +9 to +34) |
| In a low photo and not found | 75 | 60 |
| False alarms | 169 | 214 |
| Listed residents spotted | 92 | 90 |

By those rules the answer is "can't tell", because of the false alarms. Looked at afterwards:

- **The extra false alarms are ones the detector is sure of,** 128 instead of 61. Those get no second look.
- **They aren't hidden people.** At 40 of the 214 an AI model had also seen a person, and at 42 of the old one's 169.
- **The gain is on drawn people.** On the real residents there was none, though the old detector helped to make that list.

**What follows.** The old detector stayed. More labels from the same map look like a poor next step: of 338 spots drawn at random from those not yet looked at, 3 were people. A map of
another flooded place, with more people outside, would teach it more.

## 31. The other 43 test missions (26 December)

Section 19 planned fifty missions and stopped after seven. These are the rules for the rest, written before the first of them was flown.

- **What is flown:** missions 7008 to 7050 with three readers: Claude Sonnet, the mission's answer key and the keyword rules. That is 129 flights. Qwen isn't flown, by the
  author's choice, and neither is the drone with nobody reading. Their figures stay those of the seven missions.
- **On which code:** `main` at 7484ee2, unchanged until the last flight.
- **The first seven** aren't flown again. They count as flown for the second time on 25 December (section 29's code and one fix that isn't on `main`). All 190 decisions of those
  flights were fed through both versions and came out the same, so the fix changed nothing there.
- **What is counted,** as in section 19: the share of the missing people placed by a report or the brief who are in a low photo, and the people found (a report within 2 m).
- **Four comparisons:** Claude against the rules, and the answer key against Claude, each on both figures. They are paired by mission, with a 90% range from drawing the missions again
  10,000 times. A difference is shown only if its range leaves out zero.
- **Reported twice:** over all fifty, which is what section 19 planned, and over the 43 alone, because the results of the first seven were known when these rules were written.
- **A flight is flown again** only if it crashed or lost its connection, never for its result.
- **Whatever comes out replaces the seven missions in the README,** also if Claude's lead over the rules gets smaller or isn't shown.

**Known beforehand.** Claude flew mission 7008 once before, and a fault was found in it: somebody seen in a photo took the last name on the list and kept out a driver whom a report
named. The author decided not to change the code for so rare a case, so 7008 is flown and counted with the fault in. The missing people of 7008 to 7023, but not their reports, were also used in the intel test
(section 27).

**What we expect:** Claude ahead of the rules on people reached, by less than the 39 points of the first seven missions. Claude close behind the answer key. On people found, the same order with smaller gaps.

**Result (26 December).** 129 flights from 00:29 to 02:58, none flown twice, none with a failed answer, $14.07 for Claude
([record](../experiments/benchmark/score_fifty.txt)).

| Over all fifty | Placed people in a low photo, of 172 | Found, of 220 | False alarms a flight |
|---|---|---|---|
| Claude Sonnet | 116 (67%) | 58 | 4.6 |
| Answer key | 112 (65%) | 62 | 4.2 |
| Keyword rules | 50 (29%) | 25 | 4.6 |

| First minus second, a mission (90% range) | All fifty | The 43 alone |
|---|---|---|
| Claude and the rules, placed people in a low photo | +34.5 points (25 to 44): shown | +33.7 points (24 to 44): shown |
| Claude and the rules, people found | +0.66 (0.44 to 0.90): shown | +0.67 (0.44 to 0.93): shown |
| The key and Claude, placed people in a low photo | -1.8 points (-8 to +5): not shown | +0.2 points (-6 to +7): not shown |
| The key and Claude, people found | +0.08 (-0.06 to +0.24): not shown | +0.12 (-0.05 to +0.28): not shown |

It came out as expected, and the lead over the rules is a little smaller than the 39 points of the first seven missions.

- **A third of the placed people are reached by neither.** That is about what the drone manages when a script simply tells it the right place for everyone (70%, section 27). So what is
  left to win there lies in the flying and in more exact reports, not in better reading.
- **People in no report are almost never reached:** 2 of 48 with Claude or the key, 0 with the rules.
- **Places called empty:** Claude named 50, and one doesn't match the key. A report spoke of "the fenced sports pitches on the east side", which is the whole park with football pitches, and Claude cleared only the park's east part.
- **Reports taken back:** 13 of Claude's 14 were right.

**Found on the way: the check on rescues turns down real ones.** The score counts 10 "wrong" safe calls by Claude, in missions 7016, 7045 and 7049. All of them were right. Claude recognised all 16 real rescues of the fifty missions, claimed none that hadn't happened, and the code refused three. The
brief spoke of a delivery driver and a night guard, so Claude used those names, while the rescue record says "driver" and "guard". Since the correction of section 29 the name has to
be the record's own words. So the drone kept looking for three people who were safe. It is the safe kind of mistake, as section 29 says, but it wastes battery, and nothing told the agent which name to use. The
flights count as they are.

**A correction to the rules above.** The 21 flights that count as the first seven missions hold 172 decisions, not 190. The other 18 are from two of Qwen's flights that evening. The two
versions of the code agree on all of them.

**A remark on the machine.** While missions 7011 to 7014 were flown, other files were being downloaded on the same laptop. Claude's answers took no longer than in the first seven
missions (at most 5.1 s, against 5.0 s), so nothing was flown again.
