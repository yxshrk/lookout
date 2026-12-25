import pytest
from empty_answer import nothing
from pydantic import ValidationError

from lookout.agent import step
from lookout.search.answer import OTHERS, Answer, Cleared, GroundReading, PersonChange, Target
from lookout.search.casefile import Casefile, answer_for, source_key
from lookout.search.places import place_names

PLACES = place_names(["round garden", "white building", "dyke road, western part"])


def case(headcount: int = 5) -> Casefile:
    c = Casefile(headcount, PLACES)
    c.sources.add_report(0, "brief", "Five people are missing.")
    c.sources.add_report(1, "Teacher", "The boys are at the white building.")
    c.sources.add_report(2, "Rescue base", "The boys are safe.")
    # the team's records show this rescue
    c.roster.confirms = lambda report, person, how_many: (report, person) == (2, "brothers")
    c.sources.add_sighting("S1")
    return c


def person(name, how_many=None, wears=(), status=None, source="0"):
    return PersonChange(person=name, how_many=how_many, wears=list(wears), status=status, source=source)


def answer(**parts) -> Answer:
    return nothing().model_copy(update=parts)


def test_place_names_forgive_small_slips_but_not_inventions():
    assert PLACES("Round Garden") == "round garden"
    assert PLACES("north of the round garden") == "north of round garden"
    assert PLACES("at the white building") == "white building"
    assert PLACES("traffic island") is None
    assert PLACES("north of north of round garden") is None


def test_sources_are_read_however_they_are_written():
    assert source_key(4) == source_key("report 4") == source_key(" 4 ") == "4"
    assert source_key("s2") == source_key("sighting S2") == "S2"
    assert source_key("v3") == source_key("visit V3") == "V3"


def test_people_targets_and_others():
    c = case()
    refused = c.apply(
        answer(
            people=[person("brothers", 2), person("fisherman")],
            targets=[Target(person="Brothers", place="the white building", strength="likely", source="1")],
        )
    )
    assert refused == []
    assert [(p.name, p.how_many, p.status) for p in c.people] == [
        ("brothers", 2, "missing"),
        ("fisherman", 1, "missing"),
    ]
    assert c.others == 2
    assert [(t.person, t.place) for t in c.targets] == [("brothers", "white building")]


def test_what_cannot_be_used_is_refused_with_the_reason():
    c = case()
    c.apply(answer(people=[person("brothers", 2)]))
    refused = c.apply(
        answer(
            retract=["9"],
            targets=[
                Target(person="brothers", place="traffic island", strength="likely", source="1"),
                Target(person="sisters", place="round garden", strength="likely", source="1"),
                Target(person="brothers", place="round garden", strength="likely", source="7"),
            ],
        )
    )
    assert len(refused) == 4 and c.targets == []
    assert "no place called" in refused[1] and "people list" in refused[2] and "no report" in refused[3]


def test_only_a_report_makes_somebody_safe_or_clears_a_place():
    c = case()
    c.apply(answer(people=[person("brothers", 2)]))
    refused = c.apply(
        answer(
            people=[person("brothers", status="safe", source="S1")],
            cleared=[Cleared(place="round garden", source="S1")],
        )
    )
    assert len(refused) == 2 and all("only a report" in r for r in refused)
    assert c.people[0].status == "missing" and c.cleared == []
    assert (
        c.apply(
            answer(
                people=[person("brothers", status="safe", source="2")],
                cleared=[Cleared(place="round garden", source="2")],
            )
        )
        == []
    )
    assert c.people[0].status == "safe" and [x.place for x in c.cleared] == ["round garden"]


def test_taking_a_report_back_undoes_exactly_what_it_did():
    c = case()
    c.apply(
        answer(
            people=[person("brothers", 2), person("fisherman")],
            targets=[Target(person="brothers", place="white building", strength="likely", source="1")],
        )
    )
    c.sources.add_report(3, "Wife", "He wears an orange vest.")
    c.apply(
        answer(
            people=[person("fisherman", wears=["orange"], source="3"), person("brothers", status="safe", source="2")]
        )
    )
    assert c.people[1].wears == ("orange",) and c.targets == []  # nobody looks for people who are safe
    assert c.apply(answer(retract=["2", "report 3"])) == []
    assert [(p.name, p.wears, p.status) for p in c.people] == [
        ("brothers", (), "missing"),
        ("fisherman", (), "missing"),
    ]
    assert len(c.targets) == 1 and c.sources.taken_back == {"2", "3"}
    assert (
        "taken back"
        in c.apply(answer(targets=[Target(person="brothers", place="round garden", strength="possible", source="2")]))[
            0
        ]
    )


def test_somebody_whose_first_mention_is_taken_back_joins_the_others_again():
    c = case()
    c.apply(
        answer(
            people=[person("caller's uncle", source="1")],
            targets=[Target(person="caller's uncle", place="round garden", strength="possible", source="1")],
        )
    )
    assert c.others == 4
    c.apply(answer(retract=["1"]))
    assert c.people == [] and c.others == 5 and c.targets == []


def test_the_number_of_missing_people_is_the_teams():
    c = case(headcount=3)
    assert c.apply(answer(people=[person("brothers", 2), person("fisherman")])) == []
    refused = c.apply(answer(people=[person("couple", 2)]))
    assert "missing 3 people" in refused[0] and c.others == 0
    assert (
        "has a name already"
        in c.apply(answer(targets=[Target(person=OTHERS, place="round garden", strength="possible", source="1")]))[0]
    )
    # one of the two is safe, not nameless
    assert c.apply(answer(people=[person("brothers", 1, source="2")])) == [] and c.others == 0
    assert "cannot be changed" in c.apply(answer(people=[person(OTHERS, 1)]))[0]
    assert "brief" in c.apply(answer(retract=["0"]))[0]


def test_a_second_report_about_the_same_place_stands_beside_the_first():
    c = case()
    c.apply(answer(people=[person("brothers", 2)]))
    for source, strength in (("1", "possible"), ("2", "likely"), ("2", "possible")):
        c.apply(answer(targets=[Target(person="brothers", place="white building", strength=strength, source=source)]))
    assert sorted((t.source, t.strength) for t in c.targets) == [("1", "possible"), ("2", "possible")]


def reading(who="brothers", place="white building", says="any", source="1"):
    return answer(ground=[GroundReading(person=who, place=place, reading=says, source=source)])


def searched_for_brothers() -> Casefile:
    c = case()
    c.apply(
        answer(
            people=[person("brothers", 2)],
            targets=[Target(person="brothers", place="white building", strength="likely", source="1")],
        )
    )
    c.sources.add_visit("white building")
    return c


def test_the_ground_reading_can_be_set_aside_for_one_person_and_place_and_the_latest_word_counts():
    c = searched_for_brothers()
    before = c.state()
    assert c.apply(reading(source="visit v1")) == [] and [(g.person, g.place, g.source) for g in c.any_ground] == [
        ("brothers", "white building", "V1")
    ]
    assert c.state() != before and len(c.targets) == 1  # it is no second target, so the place is no likelier
    assert c.apply(reading(says="as read")) == [] and c.any_ground == [] and c.state() == before


def test_a_ground_reading_goes_with_its_source_and_only_works_through_a_target():
    c = searched_for_brothers()
    c.apply(reading(source="2"))
    c.apply(answer(retract=["2"]))
    assert c.any_ground == [] and len(c.targets) == 1  # nothing else changed
    c.apply(reading(source="V1"))
    c.apply(answer(retract=["1"]))
    assert c.targets == [] and c.any_ground == []  # nothing puts them there any more, so there is nothing to search


def test_a_ground_reading_needs_a_target_there_and_a_report_or_that_places_visit():
    c = searched_for_brothers()
    c.sources.add_visit("round garden")
    for line, reason in (
        (reading(place="round garden"), "no target there"),
        (reading(who="postman"), "nobody called"),
        (reading(source="V2"), "was to round garden"),
        (reading(source="S1"), "only a report"),
        (reading(source="V9"), "there is no report"),
        (reading(place="castle"), "no place called"),
    ):
        [refused] = c.apply(line)
        assert reason in refused and c.any_ground == []
    assert "cannot be taken back" in c.apply(answer(retract=["V1"]))[0]
    by_visit = Target(person="brothers", place="round garden", strength="possible", source="V1")
    assert "only be the source of a ground reading" in c.apply(answer(targets=[by_visit]))[0]
    both = reading(place="round garden").model_copy(update={"targets": [by_visit.model_copy(update={"source": "1"})]})
    assert c.apply(both) == [] and len(c.any_ground) == 1  # a target and its ground fit in one answer


def test_the_form_for_a_step_offers_only_what_exists():
    c = case()
    c.apply(answer(retract=["2"]))
    c.sources.add_visit("north of white building")
    form = answer_for(c, ["round garden", "white building"])
    ok = {
        "thought": "",
        "retract": [],
        "ground": [{"person": "boys", "place": "north of white building", "reading": "any", "source": "V1"}],
        "cleared": [{"place": "round garden", "source": "1"}],
        "people": [{"person": "boys", "how_many": 2, "wears": [], "status": None, "source": "0"}],
        "targets": [{"person": "boys", "place": "north of white building", "strength": "likely", "source": "S1"}],
    }
    assert c.apply(form.model_validate(ok)) == []
    assert form.model_validate(ok | {"retract": ["1", "S1"]})
    for part, line in (
        ("retract", "0"),
        ("retract", "2"),
        ("people", ok["people"][0] | {"wears": ["orange life vest"]}),
        ("targets", ok["targets"][0] | {"source": ""}),
        ("targets", ok["targets"][0] | {"place": "traffic island"}),
        ("targets", ok["targets"][0] | {"source": "2"}),
        ("ground", ok["ground"][0] | {"source": "S1"}),
        ("ground", ok["ground"][0] | {"source": "V2"}),
        ("targets", ok["targets"][0] | {"source": "V1"}),
        ("cleared", ok["cleared"][0] | {"source": "S1"}),
    ):
        with pytest.raises(ValidationError):
            form.model_validate(ok | {part: [line]})


# ----------------------------------------------------------- a part of a place (docs/design-log.md, section 15)

ROAD = "dyke road, western part"


def parted(headcount: int = 5) -> Casefile:
    c = Casefile(headcount, PLACES, lambda place: ("west", "middle", "east") if place == ROAD else ())
    c.sources.add_report(0, "brief", "Five people are missing.")
    c.sources.add_report(1, "Wife", "He fishes at the far end of the road.")
    c.sources.add_report(2, "Neighbour", "He was by the road earlier.")
    c.apply(answer(people=[person("fisherman")]))
    return c


def aim(part=None, because=None, source="1", place=ROAD, strength="likely"):
    return Target(person="fisherman", place=place, strength=strength, source=source, part=part, because=because)


def test_a_target_can_name_a_part_of_its_place_and_the_report_is_its_reason():
    c = parted()
    assert c.apply(answer(targets=[aim("west")])) == []
    [t] = c.targets
    assert (t.place, t.part, t.because) == (ROAD, "west", "1")


def test_a_part_the_place_does_not_have_is_refused_with_the_ones_it_has():
    c = parted()
    [problem] = c.apply(answer(targets=[aim("north-west")]))
    assert "has no part 'north-west'" in problem and "west, middle, east" in problem
    [problem] = c.apply(answer(targets=[aim("east", place="round garden")]))
    assert "small enough to be searched whole" in problem
    assert c.targets == []


def test_saying_a_target_again_without_a_part_keeps_its_part():
    c = parted()
    c.apply(answer(targets=[aim("west")]))
    assert c.apply(answer(targets=[aim(strength="possible")])) == []
    [t] = c.targets
    assert (t.part, t.strength) == ("west", "possible")


def test_moving_the_search_inside_a_place_changes_the_target_and_adds_none():
    c = parted()
    c.apply(answer(targets=[aim("west")]))
    c.sources.add_visit(ROAD)
    c.sources.add_visit("round garden")
    assert "needs a reason" in c.apply(answer(targets=[aim("middle")]))[0]
    assert "was to round garden" in c.apply(answer(targets=[aim("middle", "V2")]))[0]
    assert c.apply(answer(targets=[aim("middle", "V1")])) == []
    assert [(t.part, t.because) for t in c.targets] == [("middle", "V1")]
    assert "already chosen the part" in c.apply(answer(targets=[aim("east", "V1")]))[0]
    c.sources.add_visit(ROAD)
    assert c.apply(answer(targets=[aim("whole", "V3")])) == []
    assert [(t.part, len(c.targets)) for t in c.targets] == [(None, 1)]


def test_one_report_gives_a_person_one_spot_in_a_place_and_the_ground_beside_it():
    c = parted()
    assert c.apply(answer(targets=[aim()])) == []
    [problem] = c.apply(answer(targets=[aim(place=f"north of {ROAD}")]))
    assert "report 1 already puts fisherman at dyke road, western part" in problem
    assert c.apply(answer(targets=[aim(place=f"north of {ROAD}", source="2")])) == []  # another report may
    assert c.apply(answer(targets=[aim(place="round garden")])) == []  # and so may another place
    assert len(c.targets) == 3


def test_taking_back_the_reason_for_a_part_leaves_the_whole_place_and_the_source_takes_all():
    c = parted()
    c.apply(answer(targets=[aim("west")]))
    assert c.apply(answer(targets=[aim("east", "2")])) == []
    c.apply(answer(retract=["2"]))
    assert [(t.place, t.part) for t in c.targets] == [(ROAD, None)]
    c.apply(answer(retract=["1"]))
    assert c.targets == []


def test_the_form_offers_parts_and_visits_as_reasons():
    c = parted()
    c.sources.add_visit(ROAD)
    form = answer_for(c, ["round garden", ROAD])
    line = {"person": "fisherman", "place": ROAD, "strength": "likely", "source": "1"}
    ok = {"thought": "", "retract": [], "people": [], "ground": [], "cleared": []}
    assert form.model_validate(ok | {"targets": [line]}).targets[0].part is None  # both may be left out
    assert c.apply(form.model_validate(ok | {"targets": [line | {"part": "east", "because": "V1"}]})) == []
    for wrong in ({"part": "upstream"}, {"part": "east", "because": "V9"}):
        with pytest.raises(ValidationError):
            form.model_validate(ok | {"targets": [line | wrong]})


def test_only_the_ground_team_closes_a_case_and_every_call_is_kept():
    c = case()
    c.sources.add_report(3, "Neighbour", "Some other children over there are safe.")
    assert c.apply(answer(people=[person("brothers", 2)])) == []
    refused = c.apply(answer(people=[person("brothers", status="safe", source="3")]))
    assert "stays missing" in refused[0] and c.people[0].status == "missing"  # the search goes on
    assert (
        c.apply(answer(people=[person("brothers", status="safe", source="2")])) == [] and c.people[0].status == "safe"
    )
    assert c.roster.safe_calls == [("brothers", "3", False), ("brothers", "2", True)]


def test_a_closed_case_keeps_the_size_that_was_confirmed():
    c = case(headcount=5)
    c.roster.confirms = lambda report, person, how_many: how_many <= 2
    c.sources.add_report(3, "Neighbour", "Only two of them were there.")
    c.apply(answer(people=[person("brothers", 4)]))
    c.apply(answer(people=[person("brothers", 2, source="3")]))
    # two rescued by each report
    assert c.apply(answer(people=[person("brothers", status="safe", source="2")])) == [] and c.others == 1
    c.apply(answer(retract=["3"]))
    assert c.others == 3 and c.people[0].how_many == 2  # taking report 3 back does not make four people safe


def test_a_rescued_group_does_not_grow_when_a_report_between_is_taken_back():
    c = case(headcount=5)
    c.roster.confirms = lambda report, person, how_many: how_many <= 2
    c.sources.add_report(3, "Neighbour", "One of the brothers is still out there, so it is not over.")
    c.apply(answer(people=[person("brothers", 2)]))
    assert c.apply(answer(people=[person("brothers", status="safe", source="2")])) == []
    c.apply(answer(people=[person("brothers", status="missing", source="3")]))
    c.apply(answer(people=[person("brothers", 4, source="0")]))
    c.apply(answer(retract=["3"]))  # nothing reopened the case now, so the four were never confirmed
    assert c.people[0].status == "safe" and c.people[0].how_many == 2 and c.others == 3


@pytest.mark.parametrize("source", ["²", "２"])
def test_a_source_in_unusual_digits_is_refused_like_any_unknown_one(source):
    c = case()
    refused = c.apply(answer(people=[person("brothers", 2, source=source)]))
    assert len(refused) == 1 and "no report or sighting" in refused[0] and c.people == []


def seen_in_a_photo(c, name="person in yellow", how_many=1):
    """Name somebody from sighting S1, with a target."""
    target = Target(person=name, place="round garden", strength="likely", source="S1")
    return c.apply(answer(people=[person(name, how_many, source="S1")], targets=[target]))


def test_somebody_known_only_from_a_photo_gives_way_to_a_person_a_report_names():
    c = case(headcount=3)
    c.apply(answer(people=[person("brothers", 2)]))
    assert seen_in_a_photo(c) == [] and c.others == 0
    target = Target(person="driver", place="white building", strength="likely", source="1")
    assert c.apply(answer(people=[person("driver", source="1")], targets=[target])) == []
    assert [p.name for p in c.people] == ["brothers", "driver"] and c.others == 0
    assert [t.person for t in c.targets] == ["driver"]
    c.apply(answer(retract=["1"]))  # the driver was a mistake
    assert [p.name for p in c.people] == ["brothers", "person in yellow"]
    assert [t.person for t in c.targets] == ["person in yellow"]


def test_a_photo_takes_nobodys_place():
    c = case(headcount=3)
    c.apply(answer(people=[person("brothers", 2), person("driver", source="1")]))
    assert "that would make 4" in seen_in_a_photo(c)[0]
    assert [p.name for p in c.people] == ["brothers", "driver"]


def test_whoever_a_report_speaks_of_keeps_their_place():
    c = case(headcount=3)
    c.apply(answer(people=[person("brothers", 2)]))
    seen_in_a_photo(c)
    c.apply(answer(people=[person("person in yellow", wears=["yellow"], source="1")]))
    assert "that would make 4" in c.apply(answer(people=[person("driver", source="2")]))[0]
    assert [p.name for p in c.people] == ["brothers", "person in yellow"]


def test_only_as_many_give_way_as_have_to_and_never_more_get_a_name_than_are_missing():
    c = case(headcount=4)
    c.sources.add_sighting("S2")
    seen_in_a_photo(c, "pair", 2)
    c.apply(answer(people=[person("person in red", source="S2")]))
    assert c.apply(answer(people=[person("brothers", 2, source="1")])) == []
    assert [(p.name, p.how_many) for p in c.people] == [("pair", 2), ("brothers", 2)]
    assert c.apply(answer(people=[person("driver", source="1")])) == []  # now the pair has to go too
    assert [p.name for p in c.people] == ["person in red", "brothers", "driver"]
    assert c.apply(answer(people=[person("pair", source="1")])) == []  # a report speaks of the pair, but not of two
    assert sum(p.how_many for p in c.people) + c.others == 4


def test_a_report_number_with_a_leading_zero_is_the_same_report():
    c = case()
    assert c.apply(answer(people=[person("brothers", 2, source="02")])) == [] and len(c.people) == 1
    c.apply(answer(retract=["2"]))
    assert c.people == []


def test_a_rescue_closes_only_the_case_of_the_people_it_is_about():
    c = case(headcount=7)
    c.roster.confirms = lambda report, person, how_many: report == 2 and "family" in person.lower() and how_many <= 3
    assert (
        c.apply(answer(people=[person("family from the flats", 3), person("couple", 2), person("other family", 1)]))
        == []
    )
    refused = c.apply(answer(people=[person("couple", status="safe", source="2")]))
    assert "'couple' stays missing" in refused[0]  # a real rescue, but of somebody else
    assert "all 4 rescued" in c.apply(answer(people=[person("family from the flats", 4, status="safe", source="2")]))[0]
    assert c.apply(answer(people=[person("family from the flats", 3, status="safe", source="2")])) == []
    assert len(c.apply(answer(people=[person("other family", status="safe", source="2")]))) == 1  # already used
    # the same people again
    assert c.apply(answer(people=[person("Family from the flats", status="safe", source="2")])) == []
    # nobody is added after
    assert "3 of them were rescued" in c.apply(answer(people=[person("family from the flats", 4)]))[0]
    assert {p.name: p.status for p in c.people} == {
        "family from the flats": "safe",
        "couple": "missing",
        "other family": "missing",
    }


def test_somebody_taken_back_can_be_named_again_by_the_report_that_corrects_it():
    c = case()
    c.apply(
        answer(
            people=[person("nurse", source="1")],
            targets=[Target(person="nurse", place="round garden", strength="likely", source="1")],
        )
    )
    right = Target(person="nurse", place="white building", strength="likely", source="2")
    assert c.apply(answer(retract=["1"], people=[person("nurse", source="2")], targets=[right])) == []
    assert [(p.name, p.status) for p in c.people] == [("nurse", "missing")] and [t.place for t in c.targets] == [
        "white building"
    ]


def test_a_refused_safe_call_does_not_make_the_group_smaller():
    c = case(headcount=5)
    c.roster.confirms = lambda report, person, how_many: False
    c.apply(
        answer(
            people=[person("family", 3)],
            targets=[Target(person="family", place="white building", strength="likely", source="1")],
        )
    )
    [refused] = c.apply(answer(people=[person("family", 2, wears=["red"], status="safe", source="2")]))
    assert (
        "stays missing" in refused
        and [(p.how_many, p.wears, p.status) for p in c.people] == [(3, ("red",), "missing")]
        and c.others == 2
    )


def test_a_group_gets_smaller_only_by_a_rescue_the_ground_team_knows_of():
    c = case(headcount=5)
    # one of them was picked up
    c.roster.confirms = lambda report, person, how_many: (report, person) == (2, "family") and how_many <= 1
    c.sources.add_report(3, "Neighbour", "I heard two of them got out.")
    c.apply(answer(people=[person("family", 3)]))
    [refused] = c.apply(answer(people=[person("family", 1, source="3")]))
    assert "'family' stays 3" in refused and "2 of them rescued in report 3" in refused and c.people[0].how_many == 3
    assert c.apply(answer(people=[person("family", 2, source="2")])) == [] and c.people[0].how_many == 2
    # the same rescue does not count twice
    assert "stays 2" in c.apply(answer(people=[person("family", 1, source="2")]))[0]
    # nor close the case of the rest
    assert "stays missing" in c.apply(answer(people=[person("family", status="safe", source="2")]))[0]
    assert [(p.how_many, p.status) for p in c.people] == [(2, "missing")]


def test_a_slip_in_a_groups_size_can_be_corrected_from_the_report_that_gave_it():
    c = case(headcount=5)
    c.roster.confirms = lambda report, person, how_many: False
    c.apply(answer(people=[person("family", 4, source="1")]))
    assert c.apply(answer(people=[person("family", 3, source="1")])) == [] and c.people[0].how_many == 3


def test_reading_a_report_again_never_takes_a_group_below_what_the_other_reports_say():
    c = case(headcount=5)
    c.roster.confirms = lambda report, person, how_many: False
    c.sources.add_report(3, "Neighbour", "I heard one of them got out.")
    c.apply(answer(people=[person("brothers", 2)]))
    # the rumour repeats the number, which does not make it its own
    c.apply(answer(people=[person("brothers", 2, source="3")]))
    assert "stays 2" in c.apply(answer(people=[person("brothers", 1, source="3")]))[0] and c.people[0].how_many == 2
    c.apply(answer(people=[person("brothers", 4, source="3")]))
    assert "stays 4" in c.apply(answer(people=[person("brothers", 1, source="3")]))[0] and c.people[0].how_many == 4
    # back to where it was
    assert c.apply(answer(people=[person("brothers", 2, source="3")])) == [] and c.people[0].how_many == 2


def test_a_rescue_of_part_of_a_group_leaves_the_rest_missing_with_their_targets():
    c = case(headcount=5)
    c.roster.confirms = lambda report, person, how_many: (report, person) == (2, "family") and how_many <= 2
    c.apply(
        answer(
            people=[person("family", 3)],
            targets=[Target(person="family", place="white building", strength="likely", source="1")],
        )
    )
    for _ in range(2):  # saying it again changes nothing: the same two people
        c.apply(answer(people=[person("family", 2, status="safe", source="2")]))
        assert [(p.how_many, p.status) for p in c.people] == [(1, "missing")] and len(c.targets) == 1
    assert c.roster.safe_calls[0] == ("family", "2", True)


def test_a_rescue_of_the_whole_group_closes_the_case_whatever_number_the_line_gives():
    c = case(headcount=5)
    c.roster.confirms = lambda report, person, how_many: how_many <= 3
    c.apply(answer(people=[person("family", 3)]))
    assert c.apply(answer(people=[person("family", 1, status="safe", source="2")])) == []
    assert [(p.how_many, p.status) for p in c.people] == [(3, "safe")] and c.others == 2


def partly_rescued(headcount=5) -> Casefile:
    """A family of three. The records show two of them rescued in report 2."""
    c = case(headcount)
    c.sources.add_report(3, "Neighbour", "There were four of them, not three.")
    c.sources.add_report(4, "Boat crew", "We have the last one of the family.")
    c.roster.confirms = lambda report, person, how_many: person == "family" and how_many <= {2: 2, 4: 1}.get(report, 0)
    c.apply(answer(people=[person("family", 3, source="1")]))
    assert c.apply(answer(people=[person("family", 2, status="safe", source="2")])) == []
    return c


def numbers(c: Casefile):
    return [(p.how_many, p.status) for p in c.people], c.others


def test_people_rescued_from_a_group_are_not_looked_for_among_the_others():
    c = partly_rescued()
    assert numbers(c) == ([(1, "missing")], 2)  # five were missing, two are safe
    c.apply(answer(retract=["2"]))
    assert numbers(c) == ([(3, "missing")], 2)  # the report was wrong: all five are missing again
    by_what_is_left = case()
    by_what_is_left.roster.confirms = lambda report, person, how_many: (
        (report, person) == (2, "family") and how_many <= 2
    )
    by_what_is_left.apply(answer(people=[person("family", 3, source="1")]))
    by_what_is_left.apply(answer(people=[person("family", 1, source="2")]))
    assert numbers(by_what_is_left) == ([(1, "missing")], 2)


def test_a_corrected_slip_is_no_rescue_so_the_team_still_misses_as_many():
    c = case()
    c.apply(answer(people=[person("family", 4, source="1")]))
    assert c.others == 1 and c.apply(answer(people=[person("family", 3, source="1")])) == []
    assert numbers(c) == ([(3, "missing")], 2)


def test_a_partly_rescued_group_grows_only_if_a_report_says_it_was_bigger():
    c = partly_rescued()
    assert c.apply(answer(people=[person("family", 3, source="1")])) == [] and numbers(c) == ([(1, "missing")], 2)
    assert c.apply(answer(people=[person("family", 1, wears=["red"], source="3")])) == [] and numbers(c) == (
        [(1, "missing")],
        2,
    )
    [refused] = c.apply(answer(people=[person("family", 2, source="3")]))
    assert "stays 1: they were 3 in all, and 2 of them were rescued" in refused and numbers(c) == ([(1, "missing")], 2)
    assert c.apply(answer(people=[person("family", 4, source="3")])) == [] and numbers(c) == ([(2, "missing")], 1)
    c.apply(answer(retract=["2"]))
    assert numbers(c) == ([(4, "missing")], 1)


def test_the_last_of_a_partly_rescued_group_can_be_made_safe_however_the_line_counts_them():
    for how_many in (None, 1, 3):
        c = partly_rescued()
        assert c.apply(answer(people=[person("family", how_many, status="safe", source="4")])) == []
        assert numbers(c) == ([(1, "safe")], 2) and c.roster.safe_calls[-1] == ("family", "4", True)
        c.apply(answer(retract=["2"]))
        assert numbers(c) == ([(1, "safe")], 4)  # the two are missing again, the one is not
        assert (
            "stays missing"
            in partly_rescued().apply(answer(people=[person("family", how_many, status="safe", source="3")]))[0]
        )


def test_a_partly_rescued_group_whose_first_report_is_taken_back_still_has_somebody_missing():
    c = partly_rescued()
    c.apply(answer(retract=["1"]))
    assert numbers(c) == ([(1, "missing")], 2)


def test_names_can_only_be_given_to_people_who_are_still_missing():
    c = partly_rescued()
    assert c.apply(answer(people=[person("couple", 2)])) == [] and c.others == 0
    assert "is missing 3 people, and that would make 4" in c.apply(answer(people=[person("nurse")]))[0]
    assert "is missing 3 people, and that would make 4" in c.apply(answer(people=[person("family", 4, source="3")]))[0]


def marked(how_many: int) -> Casefile:
    """A family of three, and report 2, whose sender has marked so many of them as rescued."""
    c = case()
    c.roster.confirms = lambda report, person, n: (report, person) == (2, "family") and n <= how_many
    c.apply(
        answer(
            people=[person("family", 3)],
            targets=[Target(person="family", place="white building", strength="likely", source="1")],
        )
    )
    assert c.roster.rescue(2, "Family", how_many)
    return c


def test_a_rescue_its_sender_has_marked_needs_no_reading():
    whole, part = marked(3), marked(2)
    assert numbers(whole) == ([(3, "safe")], 2) and whole.targets == []
    assert numbers(part) == ([(1, "missing")], 2) and len(part.targets) == 1
    assert whole.roster.safe_calls == part.roster.safe_calls == []  # nobody in command has said so
    # safe already, and nobody by that name
    assert not whole.roster.rescue(2, "family", 3) and not whole.roster.rescue(2, "nurse", 1)
    for c in (whole, part):
        c.apply(answer(retract=["2"]))
        assert numbers(c) == ([(3, "missing")], 2)


@pytest.mark.parametrize(
    "how_many, said",
    [
        (3, dict(status="safe")),
        (3, dict(status="safe", how_many=3)),
        (3, dict(how_many=3)),
        (2, dict(status="safe", how_many=2)),
        (2, dict(how_many=1)),
    ],
)
def test_what_the_commander_says_of_a_marked_rescue_is_taken_quietly_and_counts_nobody_twice(how_many, said):
    c = marked(how_many)
    before = numbers(c)
    for _ in range(2):
        assert c.apply(answer(people=[person("family", source="2", **said)])) == [] and numbers(c) == before
    assert c.roster.safe_calls == ([("family", "2", True)] * 2 if "status" in said else [])  # its own words, both times


def test_a_commander_who_calls_the_whole_group_safe_after_a_rescue_of_some_is_still_wrong():
    c = marked(2)
    assert "stays missing" in c.apply(answer(people=[person("family", status="safe", source="2")]))[0]
    assert numbers(c) == ([(1, "missing")], 2) and c.roster.safe_calls == [("family", "2", False)]


def test_the_commander_reads_how_many_of_a_group_are_rescued_already():
    c = partly_rescued()
    text = step.message(c, step.Step(time=60, left=500, places=[]))
    assert (
        "\nfamily (1), missing, 2 more of them rescued. No targets.\n" in text
        and "\nothers (2), missing. No targets.\n" in text
    )
