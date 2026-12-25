# What is in each file

The [README](../README.md#the-code) says what each folder is for, and in which order to read the main files.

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
    page/             the page itself: story.js tells the parts apart and writes the log, map.js draws the map, app.js runs it
evals/                37 written situations with fixed answers, for testing a commander
experiments/          the scripts and records behind the results above
docs/                 how it works inside, the theory, how it was built, and the design log
tests/
```
