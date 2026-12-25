# Where the numbers come from

The results in the project's README are printed by the scripts here, from records kept beside them. The exceptions are the
numbers it marks with †, which come from working files that were not kept here, and the plain sweep, which
[the theory page](../docs/theory.md#3-the-sweep-and-its-limit) shows how to run. The scoring steps need no pictures, no
model and no key:

```bash
pip install -e ".[agent,dev]" -c constraints.txt
python -m experiments.benchmark.score
```

| Number | Script | Record | Printed result |
|---|---|---|---|
| Fifty whole missions: Claude, an answer key, keyword rules | `benchmark/score_fifty.py` | `fifty.jsonl`, 150 flights | [score_fifty.txt](benchmark/score_fifty.txt) |
| The first seven of them, also with a small local model and nobody | `benchmark/score.py` | `flights.jsonl`, 36 flights | [score.txt](benchmark/score.txt) |
| What wrong, partial and exact intel is worth | `intel/score.py` | `flights.jsonl`, 80 flights | [score.txt](intel/score.txt) |
| Three of the flights with whole missions, to watch in a browser | `benchmark/replay.py` (needs the flights' photos and the Canoas map, not kept here) | | |
| Why people in a low photo were still not found | `benchmark/lost.py score` | `lost.json` | [lost.txt](benchmark/lost.txt) |
| The detector before and after fine-tuning | `detector/compare.py` (its record is boxes on dataset photos, not kept here) | | [compare.txt](detector/compare.txt) |
| How many test photos show ground from training photos | `detector/shared_ground.py score` | `shared-ground.json` | |
| Real people spotted in one photo, four versions of the detector | `residents/detectors.py score` | `counts.json`, `boxes/`, `checks/` | [detectors.txt](residents/detectors.txt) |
| The same with Claude's second look | `residents/second_look.py score` | `band/`, `checks-band/` | [second_look.txt](residents/second_look.txt) |
| How often the second look is wrong | `judge/key.py score` | `map.jsonl`, `fable-answers.json` | [key.txt](judge/key.txt) |
| Drawn people spotted in one photo | `drawn/measure.py score` | `spotted.json` | [measure.txt](drawn/measure.txt) |
| Can the drawn people be told from real ones? | `drawn/pairs.py score` | `pairs/` | [pairs.txt](drawn/pairs.txt) |
| What a bigger camera, or photos without stopping, would gain | `coverage/score.py` | `flights.jsonl`, 640 flights without a detector | [score.txt](coverage/score.txt) |
| Does the commander name the right place? | `reading/check.py score` | `answers.jsonl` | [check.txt](reading/check.txt) |

Run them as modules from the project's root, as above. Each script's first lines say how its record was made, what that
needs and what it costs. Making a record again needs the Canoas map, the two photo datasets or the trained weights, which
are too big for this repository (the README says how to get or make them), and for some a sign-in to Claude.

**What to keep in mind**

- The answer keys for real people were made by Claude Fable 5.2, not by a person. It never saw what the detector or
  Claude Sonnet had said.
- The scripts were tidied up after the measurements. Each one was checked to print the same numbers from the same record
  as the script that made it.
- `benchmark/flights.jsonl` was flown on commit `f8425e3`. The rule for closing a case was tightened after that; it judges
  all 13 closing calls in these flights the same way. The drone's handling of people side by side and of spots it had ruled
  out was corrected later still ([section 21](../docs/design-log.md)), so flying these missions again would give other numbers.
- `benchmark/fifty.jsonl` was flown on today's code. Its first seven missions had one fix on top, which was dropped later and
  changed none of their decisions ([section 31](../docs/design-log.md)). That is why the script says that two versions flew.
- The column "wrong safe" in `score_fifty.txt` counts what the code refused. All 10 were real rescues, of three people, under a
  slightly different name than the record's.
