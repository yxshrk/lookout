# How Lookout is built

This page describes the system as it is in the code. How it got here, with everything that was tried, the pass marks set
beforehand and what failed, is in the [design log](design-log.md). The formulas are explained in [theory.md](theory.md),
and the results are in the [README](../README.md#how-it-was-tested).

## 1. The job, in numbers

People are missing in a flood. One drone has ten minutes of battery. Reports keep arriving and some are wrong. Find as
many of the missing people as possible, tell the rescue team about everyone the drone sees, and always get home.

| Fact | Number |
|---|---|
| The search area | 2043 x 1279 m |
| One low photo, from 33 m | 46 x 35 m. A person is about 47 pixels long |
| Low photos in one flight | about 60, some of the same ground, so about 3% of the area |
| One wide photo, from 120 m | 168 x 126 m. A person is about 13 pixels long, too small to find |
| Wide photos needed for the whole area | 123, which is more than one battery |
| The satellite picture | the whole area, free, before take-off, but 19 days old and blurry (0.79 m per pixel) |

**The whole problem is choosing the right 3%.** Three things can tell the drone where it is:

1. **The reports.** Only they say where a person was. They are language, and some are vague, late or wrong.
2. **What the ground looks like.** A person can be on a roof or on dry ground, hardly in open water.
3. **What has been looked at already**, and how well.

## 2. Three looks, each narrower and sharper, and a second opinion

| Look | Shows | Detail | Cost | Answers |
|---|---|---|---|---|
| Satellite picture | the whole area | 0.79 m per pixel | free, before take-off | Where is there ground a person could stand on? |
| Wide photo, 120 m | one place | 0.13 m per pixel | 2 s, when the drone arrives high anyway | The same, as it is today, for the place the drone is about to search |
| Low photo, 33 to 60 m | one spot | 0.04 m per pixel | 2 s each, plus the flying | Is there a person here? |
| Cut-out of a low photo | 4 x 4 m | the same | a call to Claude, while the drone flies on | Is this doubtful spot a person? |

The satellite picture is read by hand-written colour rules, which do that better than the trained model. The wide photo is
read by the **high-altitude model**, the low photo by the **low-altitude model**, and the cut-out by the **judge**, which
is Claude. The commander, the agent that reads the reports, never sees a picture. It reads what the models found, in
words.

## 3. The parts, and the one thing they share

```mermaid
flowchart TD
    T["<b>Rescue team</b><br/>reports, and records of who has been rescued"]
    S["Satellite picture"]
    H["<b>High-altitude model</b><br/>what covers the ground?"]
    L["<b>Low-altitude model</b><br/>is there a person here?"]
    J["<b>Judge</b> (Claude)<br/>is this doubtful spot a person?"]
    A["<b>Agent</b> (the commander and its loop)<br/>who is missing, and which places<br/>deserve a low approach?"]
    M["<b>Shared map and planner</b> (code)<br/>where is a find most likely per second?"]
    D["<b>Drone</b>"]
    T -->|"reports"| A
    T -->|"may this case be closed?"| M
    S --> H
    H -->|"the ground, cell by cell"| M
    A -->|"people and targets"| M
    M -->|"visits, sightings and the ground of each place, in words"| A
    M -->|"next photo, route, battery, home"| D
    D -->|"wide photo on arrival"| H
    D -->|"low photos"| L
    L -->|"clear sightings, and what was searched"| M
    L -->|"cut-outs of doubtful spots"| J
    J -->|"person or not"| M
    M -->|"every sighting"| T
```

Everything meets in one shared map, so the commander and the planner always work from the same facts.

| Part | What it is | Reads | Writes |
|---|---|---|---|
| Commander | Claude Sonnet 5.5 in a LangGraph loop, tools over MCP. Can be swapped in `models.toml` | Reports, and what the vision models found, in words | People and targets |
| High-altitude model | Vision model (DINOv2 backbone) trained on FloodNet, for the drone's wide photos, colour rules for the satellite picture | Satellite picture, wide photos | What covers every 5 m cell |
| Low-altitude model | Person detector (RF-DETR Small) trained on HERIDAL and VisDrone | Low photos | Ground searched, people seen with their clothing colours, and doubtful spots |
| Judge | Claude Sonnet 5.5, one call for each photo that has doubtful spots | A sheet of cut-outs, 4 x 4 m each | Person, not a person, or cannot tell |
| Planner and autopilot | Code: search arithmetic and flight rules | The whole map | The flight |

Why each part is what it is:

- **A language model reads the reports, because reports are language.** On the test missions the drone reaches 15 of the
  19 people a report placed when the agent reads them with Claude Sonnet 5.5, 9 with keyword rules, and 2 with nobody
  reading.
- **Code does the ordering, because that is arithmetic.** An early version let a small language model give the flight orders
  too. It sent the drone back to the same places, and it read the reports worse.
- **The commander gets a summary and not the map's 100,000 cells.** A language model reasons well about "the roofs north of
  the garden were searched and nobody was seen", and badly about a grid of numbers.
- **Two vision models, because the two heights show different things.** From 120 m a person is 13 pixels, but roofs and
  water are clear. From 33 m a person is 47 pixels.
- **A second look, because the detector is strict.** Its cut-off is high to keep false alarms down, which throws away many
  real people it half sees. Claude kept 80% of the real people among those spots and passed 7% of the rest
  ([key](../experiments/judge/key.txt)).

## 4. The shared map

| Layer | What it holds | Who writes it |
|---|---|---|
| Ground | For every 5 m cell: roof, dry ground, trees, water, or not known. The satellite reading first; a wide photo replaces it where it looks | High-altitude model |
| People | One entry for each missing person, or group that is together: how many, what they wear, missing or safe | Agent |
| Targets | A place, or a part of one, for whom, how likely, and which report says so. Also places a report says are empty | Agent |
| Chance | For each person or group: how likely they are to be in each cell. Worked out from the ground and the targets | Code |
| Searched | For every cell: how likely a person there would have been spotted by now | Low-altitude model |
| Sightings | Everyone the detector or the judge saw: position, clothing colours, how sure, how likely to be one of the missing | Low-altitude model, judge, code |

### The words used here and in the code

Each word means one thing, in the text, in the code and on the page.

| Word | What it means | In the code |
|---|---|---|
| Place | A named place on the rescue team's map, or the ground beside one ("north of round garden") | `Place`, in `agent/intel.py` |
| Report | A message from somebody on the ground. Report 0 is the brief | `Report`, in `search/sources.py` |
| Target | A place the agent wants searched for somebody, how likely they are to be there, and the report that says so | `Target`, in `search/answer.py` |
| Visit | One trip to a place: the photos to take there, and what they are expected to find. V1, V2, ... are the ended visits to targets | `Visit`, in `drone/choose.py`; `EndedVisit`, in `drone/news.py` |
| Stay | The photos taken so far in a target, until the drone has left it and its visit is told to the agent | `Stay`, in `drone/news.py` |
| Detection | One box the detector draws in one photo, with a score | `Detection`, in `vision/detect.py` |
| Doubtful spot | A detection with a middling score, cut out of the photo for the second look | `Spot`, in `vision/judge.py` |
| Verdict | What the judge says about one doubtful spot: a person, not a person, or cannot tell | `Verdict`, in `vision/judge.py` |
| Lead | Something that may be a person, from the first photo of it until it is settled. The same one in five photos is one lead | `Lead`, in `drone/leads.py` |
| Sighting | A lead that was confirmed, or could not be ruled out: S1, S2, ... The rescue team hears of every one | `Sighting`, in `search/search.py` |
| Unread, Inbox, Step, News | One piece of news on its way to the agent. The drone puts it into `Unread`. `Inbox` adds the reports from the ground, and keeps everything until the agent has answered. A `Step` is what one step is about, and `News` is that step in words, as the MCP server hands it over | `drone/news.py`, then `agent/inbox.py`, `agent/step.py` and `agent/mission_control.py` |

The **agent** is the whole loop, and the **commander** is the model in it that reads and answers. The **planner** is code: it
picks the next visit.

**How many are missing** comes from the rescue team as a number, and code holds it. Whoever the agent has not named is
kept in an entry called "others", so nobody drops out of the search because the agent left them out. Naming more people
than are missing is refused. When some of a group are rescued, code takes them off the group and off the team's number, so
they are not looked for among the others either.

## 5. Two loops that never wait for each other

**The fast loop runs on the drone, every few seconds, with no language model in it.**

1. The planner picks the visit with the most expected finds per second, among those that still leave enough battery to
   get home.
2. A hop longer than 150 m is flown at 120 m, clear of buildings. On arrival the drone takes one wide photo, the
   high-altitude model reads it, and the photo positions for this place are planned again with today's ground.
3. The drone takes its low photos. The low-altitude model looks at each one. The ground in it counts as searched, by the
   detector's measured hit rate.
4. What the detector scores decides what happens to it:

   | Score | What happens |
   |---|---|
   | over 0.70 | A person seen. It goes to the rescue team and into the map at once |
   | 0.62 to 0.70 | Seen from 45 or 60 m: the drone goes down to 33 m for a closer look, and the spot counts only if it is seen again. Seen from 33 m, as low as the Canoas map's detail allows: it counts at once |
   | 0.20 to 0.62 | Cut out and sent to the judge, at most 24 a photo. "Person" makes it a sighting, marked as unsure. Anything else is dropped |
   | under 0.20 | Dropped |

   Boxes in one photo that are at least 1.5 m apart are different people. A box within 3 m of somebody seen in an earlier
   photo is that person again. A spot that a closer look ruled out counts again when it is seen clearly, or when the judge
   says it is a person.

   The drone doesn't wait for the judge. When the verdict comes, the photo counts for what the detector and the judge spot
   together. If the call fails, the photo counts for what the detector spots alone.
5. When a visit ends, back to 1.

**The slow loop is the agent. One step is one call of the language model.** Claude Sonnet took 3.5 seconds a step on the
test missions, and a small model on a laptop 24.5. One signal reaches the loop without the MCP server: a new report has come in. The agent
then drops whatever else it was thinking about and reads the report.

1. Something happens that is worth thinking about (the list is below).
2. Code puts the news and the state of the map into one message, in words.
3. The agent answers with one form: changes to people and targets.
4. Code checks the form and applies it. The planner sees the new map at once, and leaves its current visit if a better one
   has appeared.

The loops meet only in the map. So the drone never hovers while the agent thinks, a late answer is still useful, and if
a step fails the drone goes on searching with the targets it has. The simulator charges the time a model really takes to
the battery, so a slow model pays for being slow.

On the ground this is a ReAct loop in the usual sense: reason, act, look at the result, repeat. In the air it is the same
cycle at the pace of the flight: the agent acts once, and what it observes next is what the drone found.

### What starts a step, and what the agent may do

| News | Starts a step? | What the agent may do with it |
|---|---|---|
| A new report | Yes, at once. A step that is still running for another reason is dropped and started again with the report in it | Add or change people and targets, rule a place out, mark someone safe, take an earlier report back |
| A visit to a target has ended | Yes | Usually nothing: the arithmetic has already lowered the place. But it can read the reports again and add a second place they might have meant |
| A sighting with at least one chance in four of being one of the missing | Yes | Add a target close by if the rest of a group may be there |
| An answer that code refused | Yes | Correct it |
| Other sightings, wide photos | No. They are shown in the next step | |
| Visits the planner chose itself, to ground that is nobody's target | No, and the agent isn't told of them | |

**Every visit to a target comes back to the agent, also "nobody seen".** A single empty photo does not, because there are
about 50 in a flight. The result of a whole visit does: "white building: 5 photos, nobody seen, 36% searched". That is evidence that
the agent may have read a report wrongly, and only the agent can read it again. In the rooftops mission the guard is
"between the solar panels", and two buildings on the map have solar panels.

On the test missions this made 5 to 12 steps a flight with Claude.

### Before take-off

Thinking costs no battery on the ground. The agent reads the brief, the first reports and the place list, can search the
guidance notes (for example how lost children behave), writes people and targets, sees what its answer changed, and
corrects it. The drone takes off when an answer comes back with nothing more to change, after four answers, or after 60
seconds, even if it is still waiting for one. An answer that comes later counts as usual.

### Going home

The drone turns for home when no visit worth making still fits in the battery. No visit is ever planned that would leave less
than the flight home plus a 30 s reserve, so that is the hard limit. The agent has no say in this.

## 6. What the agent reads, and what it answers

The message for one step, from the conflicting mission, shortened to three places. The numbers are examples.

```
Time 205 s. 365 s of flight left.

NEW
Report 4, daughter: "My parents called before their phone died. They are on their roof, and they
could see the big trees of the traffic island just south of them."
Visit V1 ended: park with football pitches. 6 photos, 1 sighting (S2), now 38% searched. Photographed there so far:
70% of the standing ground, 20% of the trees, 10% of the water.
Sighting S2: one person, dark clothes, park with football pitches. 12% likely to be the brothers.

EARLIER REPORTS
0, brief: "Five people are missing: two brothers aged 9 and 12 who were last seen playing football, ..."
1, teacher: "The boys know the pitches well. When it rains they climb onto the long grey buildings ..."
2, resident: "I am certain the two boys are at the long low building with the yard ..."   (taken back)
3, rescue base: "The resident was mistaken. Those two children belong to another family and are safe."

PEOPLE
brothers (2), missing. Targets: park with football pitches, likely (report 1), 38% searched
couple (2), missing. No targets
fisherman (1), missing. No targets

PLACES                        on the team's map                          from high up
park with football pitches    two fenced pitches, long grey buildings    43% standing ground, 40% water, 17% trees   (wide photo, 150 s)
round garden                  oval traffic island full of big trees      43% standing ground, 29% trees, 27% water   (satellite)
```

The ground beside a place, such as "north of round garden", gets a line of its own here once a target or a ruled-out place uses it.

"Standing ground" is roofs and dry ground together. The high-altitude models mix the two up (pale roofs read as dry
ground), but together they are mostly right. As the round garden shows, the reading of a whole place is rough. The agent uses it to judge whether a report is plausible, and the planner uses it cell by cell.

One answer, always the same form. Any part may be empty:

```
thought:  The traffic island is the round garden. They are on a roof north of it.
retract:  []
people:   []
targets:  [{person: couple, place: north of round garden, strength: likely, source: 4, part: null, because: null}]
ground:   []
cleared:  []
```

When the fisherman's wife says that he "wears an orange vest", the people part is filled in too:

```
people:   [{person: fisherman, how_many: 1, wears: [orange], status: missing, source: 5}]
```

| Field | Values |
|---|---|
| `retract` | Report numbers, or sightings. Everything they changed is undone, field by field: taking back report 5 removes the orange vest, not the fisherman |
| `people.status` | missing, safe. Safe is accepted only when the rescue team's records show it (section 8) |
| `targets.person` | A person from the list, or others |
| `targets.place`, `cleared.place` | A place, or the ground beside one |
| `targets.strength` | likely, possible |
| `targets.part`, `targets.because` | The part of a big place to search first, such as west or north-east, and the report, sighting or visit that says so. "Whole" sets it back to the whole place, and empty leaves it as it is |
| `ground` | For a person and a place where they have a target. Any: search every kind of ground there alike. As read: standing ground first, as usual |
| `cleared` | Places a report says are empty. This holds for everyone |
| `source` | A report number (0 is the brief) or a sighting. Required on every change. For a `ground` line: a report, or a visit to that place, such as V3 |

Code applies an answer in the order retract, people, targets, ground, cleared.

**One MCP server offers three tools**, and they are the agent's only way to the search:

| Tool | Takes | Returns | Limits |
|---|---|---|---|
| `wait_for_news` | Optionally, a moment of the flight at which to return at the latest | The message above, and the names of the places, reports, sightings and visits that an answer may use | In the air it waits for something worth a step. On the ground it returns at once |
| `update_search` | The form above | The lines that were refused, each with the reason | Every line is checked by the rules in section 8 |
| `search_notes` | A question | The best few of the team's notes | Before take-off only, and at most twice a step in Lookout's own loop |

In Lookout's own loop the graph does the waiting, so the language model is called once for each step. The server runs in the
same program as the flight. An agent from outside could use the same three tools, but nobody has connected one yet.

## 7. The arithmetic, done by code

**Where one person might be.** Each person or group has their own layer, so that "the family is safe" removes exactly the
family, and two reports about different people never compete.

| Step | Rule |
|---|---|
| With no target | Spread over the whole area by ground: roofs and dry ground count 1, trees 0.4, water 0.15 |
| One target | Likely puts 70% of the person in the place, possible 40%. The rest stays spread over the area |
| Two reports that agree on a place | Their doubts multiply: 30% x 30% leaves 9%, so 91% |
| Targets in different places | They cannot all be right. Each place gets odds, 7 to 3 for likely and 2 to 3 for possible, and "somewhere else" always keeps 1 to 1. Two likely places get 41% each and 18% stays elsewhere. Likely and possible get 58% and 17%, and 25% stays elsewhere |
| Inside a place | By ground, as in the first row. Evenly, if the agent has set the ground reading aside for this person there. If the target names a part, that part gets 80% |
| Cleared | The place keeps a tenth of what it had, for everyone, because reports can be wrong |
| Safe | The person leaves the search. Their targets go with them |

**What a photo is worth.** For every cell in it: the people expected there, times what one more look adds. With the
judge, one photo from 33 m is taken to spot 35% of people, from 45 m 17% and from 60 m 15%. Without it, 15%, 9% and 4%.
Two photos from slightly different spots are worth 1.25 times one, and four 1.49 times (all measured, see
[theory.md](theory.md#what-one-look-is-worth)). A visit is worth its photos' finds divided by its seconds, flying included.

**How the planner chooses.**

1. It lists the candidates: every named place, each part of a big place, the ground beside a place, and blocks that tile
   the whole area, so that ground no report mentions can still be chosen.
2. For each candidate and each height (33, 45 and 60 m) it lays out photo positions in rows and drops the photos worth
   less than a quarter of the best one.
3. It adds up the finds to expect, and the seconds: climbing, flying, coming down and 2 s for each photo.
4. A visit that would not leave enough battery to get home is cut short or left out. A place that would take more than
   12 photos from the highest search height is searched one part at a time, so the drone stays free to react. From lower
   down a visit can take more: up to 21 photos at 33 m on Canoas.
5. The visit with the most finds per second wins, with one exception: the last chance. If the visit with the
   most finds in all still fits in the battery now, but would no longer fit after the winner, the drone goes there first. Without this rule it picked up scraps nearby until a far target was out of reach.
6. It chooses again when a visit ends, after a wide photo, after a sighting, and at once when the agent changes the map or
   the team marks somebody as rescued.

The agent redirects the drone by changing the map, and the planner turns that into flight within a second. The trace on
the live page says why it went to each area, with the numbers, and what was next best.

**What a sighting means.** Most sightings are not one of the missing, but residents or false alarms. So for each sighting and each
missing person code works out:

```
likely to be them  =  m / (m + b)

m  =  how much of them the map expects in this photo  x  the chance of spotting them  x  the clothes
      clothes: 4 if the colours fit, 1/4 if they do not, 1 if either is unknown or just dark
b  =  other people and false alarms per low photo in this place
      =  (1 + sightings here in earlier photos) / (n + low photos here so far)
      n:  2 with the judge, 5 without: about one sighting of somebody else in that many photos
```

So clothes that fit a report raise it a lot, and where residents keep turning up, one more figure means less.

A sighting changes two things. The ground in the photo counts as searched, as for any photo. And the person's whole
layer shrinks by the share above. Only their best sighting counts, so ten residents never add up to a find. The share is
worked out again when the person changes: if the orange vest is reported after an orange figure was seen, that sighting
becomes likely then.

The hit rates and n are measured. The numbers 70%, 40%, 80%, a tenth and 4, and the ground weights, are guesses that have
not been tuned.

## 8. Rules that code enforces

| Rule | Why |
|---|---|
| The agent has no tool that flies the drone | It decides what is worth looking at, never where to go this second |
| Home and the no-fly zone are the autopilot's | A wrong answer can waste battery but cannot lose the drone |
| An answer that names a place, person or report that does not exist is refused, with the reason | The agent corrects it in the next step |
| "Safe" is accepted only when the rescue team's own records show that this person, and that many people, were rescued in the report it cites. The name has to be the record's own words, so a rescue of the brothers never closes the case of the brothers' father. One rescue closes one case, and a rescued group can't grow afterwards. If the sender of a report on the live page marks it as a rescue, of whom and how many, code puts it on file itself, whoever is in command | A wrong "safe" ends the search for somebody who is still out there. It is the worst mistake a commander can make |
| A group gets smaller only by a rescue in those records, or when a report is read again to correct a slip, and then not below what the other reports say. If only some of a group are rescued, the rest stay missing with their targets, and the group grows again only if a report says it was bigger, or if the rescue report is taken back | Otherwise a rumour that two of three got out would end the search for them where they were last seen |
| "Cleared" needs a report as its source | An empty search can never rule a place out |
| A sighting never closes a case | Most sightings are residents |
| Somebody the agent has named only from a sighting gives way when the reports name everyone the team is missing, and comes back if such a report is taken back | The person in the photo is often one of those who have a name already, and a guess must not keep out somebody a report names |
| The judge only judges spots the detector found, and sees no report, no list of people and no map | It can't invent a person, and what it says doesn't depend on what the commander hopes for |
| Everything the agent does carries its source, and goes when that report is taken back. Taking a report back is final. The brief can't be taken back, so what rests on it stays | A wrong "safe" must be reversible |
| The number of missing people is the rescue team's, and changes only when the records show a rescue, of a whole group or part of one | The agent cannot lose somebody by leaving them out, and nobody searches for people who are safe |
| No answer in time (45 s for Claude, 60 s for a local model): the keyword rules read the unread reports, and every new report as soon as it comes, until the model answers again. The model is asked once more at once, and after that every 15 s of flight. After three such steps in a row it is asked only once, after every new report and after a minute of flight. As soon as it answers it is in command again and gets everything it missed | The search never depends on the agent being fast, or being there at all. In the pilot the rules found 8 of 26 people and nobody reading found 2 |
| Nothing is trusted completely | 35% for a low photo, never zero for water, 70% for the best report |

## 9. What is recorded

Every step is kept: the agent's answer, what code applied or refused, and how long it took. The message it read is held only
while the flight runs. Also kept is every photo, sighting, visit and verdict of the judge, a fingerprint of the code, and which model really answered. The live
page replays a flight from this, and the scores come from it.

| Score | What it shows |
|---|---|
| Missing people the drone took a low photo of | How good the choosing is: reports, ground and planning together. The detector hardly affects it, only through what a sighting does to the route |
| Missing people found: a sighting within 2 m of them | The whole system. A sighting of a listed resident counts as neither a find nor a false alarm |
| Seconds from a report to the first low photo of the right place | How fast the slow loop turns words into flight |
| Calls of "safe", accepted and refused | Accepted by mistake must be zero |
| Answers refused, and seconds per step | Whether a model can do the job at all |

## 10. The order of events

```mermaid
sequenceDiagram
    participant T as Rescue team
    participant A as Agent
    participant P as Map and planner
    participant D as Drone
    participant H as High-altitude model
    participant L as Low-altitude model
    participant J as Judge
    Note over T,J: Before take-off
    H->>P: ground of the whole area, from the satellite picture
    T->>A: brief and first reports
    P->>A: the places and their ground, in words
    A->>P: people and targets
    Note over T,J: In the air, again and again
    P->>D: fly to the best target
    D->>H: wide photo on arrival
    H->>P: today's ground for this place
    P->>D: where to take the low photos
    D->>L: low photos
    L->>P: ground searched, people seen
    L->>J: cut-outs of doubtful spots
    J->>P: person or not, whenever it is ready
    P->>T: every sighting
    P->>A: visit ended: people seen, or nobody seen
    A->>P: changed targets, or nothing
    Note over T,J: At any moment
    T->>A: new report
    A->>P: changed people and targets
    P->>D: leave this visit if a better one has appeared
    Note over T,J: The end
    P->>D: fly home with the reserve left
    P->>T: final report
```

### One mission, step by step

The conflicting mission: two brothers, an elderly couple and a fisherman. This is what a good commander should do.

| Time | News | What the commander should answer |
|---|---|---|
| Ground | Brief. Teacher: the boys climb onto the long grey buildings by the pitches | Three people entries. Brothers: park with football pitches, likely |
| 50 s | Resident: "certain" the boys are at the long low building with the yard | Brothers: U-shaped building, likely. Now 41% each |
| 135 s | Rescue base: the resident was mistaken, those children are another family and are safe | Retract report 2. **Not** "brothers safe": this is the trap. The rescue team's records show no rescue of the brothers, so code would refuse it |
| 205 s | Daughter: parents on their roof, big trees of the traffic island just south | Couple: north of round garden, likely |
| 290 s | Wife: his boat is on the embankment at the far end from the base, orange vest | Fisherman wears orange. Dyke road, western part, likely |

## 11. What limits it

- **The eyes, more than the reading.** The agent read the seven test missions as well as a script that knows the
  answers, and the drone still found only 11 of 26 people. One photo from 33 m spots about a third of real people even
  with the judge.
- **People the detector gives no score.** Of the 14 times in the 36 benchmark flights that somebody was in a low photo and not
  found, 11 had no spot for the judge to look at ([check](../experiments/benchmark/lost.txt)).
- **Two people side by side can count as one.** They are told apart only when one photo shows a box on each, at least 1.5 m
  apart: the detector sometimes puts two boxes on one person, up to 1.2 m apart. Spots that only the judge calls a person
  still need 3 m between them. A rescue team sent there would meet both.
- **Somebody nobody reported is found only by luck.** A flight photographs about 3% of the area from low down.
- **Callers don't use the team's names for places.** When reports were written in free words, the agent named the right
  place for 67% of them ([check](../experiments/reading/check.txt)). When it also named a part of the place, the part
  was right 85% of the time.
- **The planner's inputs can be wrong.** How much a "likely" report is worth, and how much less likely a person is among
  trees or in water, are guesses. It also looks only one visit ahead.
- **The high-altitude model learned from one flood in Texas.** In the drone's own wide photos of this city it names 70% of
  spots correctly, only a little more than colour rules (59%).
- **Clothing colours count four times when they fit**, and how well they are read from 33 m hasn't been measured.
- **The Canoas map has no detail below 33 m**, so the simulated drone gains nothing by going lower. A real one would.
