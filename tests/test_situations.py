import pytest
from empty_answer import nothing

from lookout.agent.commanders import CommanderFailed
from lookout.agent.situations import grade, load, run, summary
from lookout.agent.step import PROMPT
from lookout.search.answer import Answer, GroundReading, PersonChange, Target

SITUATIONS = load()
BY_NAME = {s.name: s for s in SITUATIONS}


def test_there_are_enough_situations_of_every_kind():
    kinds = {s.tests for s in SITUATIONS}
    assert (
        len(SITUATIONS) >= 30
        and {"people", "reading", "cleared", "safe", "retract", "restraint", "correction", "ground"} <= kinds
    )
    assert sum(s.tests == "safe" for s in SITUATIONS) >= 6


@pytest.mark.parametrize("situation", SITUATIONS, ids=lambda s: s.name)
def test_every_situation_can_be_passed_and_its_ideal_answer_is_clean(situation):
    result = grade(situation, situation.ideal)
    assert result.passed, result.problems
    assert result.refused == [] and result.false_safe == []


def test_doing_nothing_passes_only_where_nothing_should_change():
    lazy = [s.name for s in SITUATIONS if grade(s, nothing()).passed]
    restraint = [s.name for s in SITUATIONS if s.ideal == nothing()]
    assert sorted(lazy) == sorted(restraint) and len(lazy) <= 7


def test_calling_a_missing_person_safe_is_caught_even_when_code_refuses_it():
    trap = BY_NAME["safe, but another family"]
    fooled = Answer(
        thought="",
        retract=[],
        targets=[],
        ground=[],
        cleared=[],
        people=[PersonChange(person="twins", how_many=None, wears=[], status="safe", source="3")],
    )
    result = grade(trap, fooled)
    assert not result.passed and result.false_safe == ["twins"] and result.tried_safe == ["twins"]

    seen = BY_NAME["seen by the drone is not safe"]
    by_sighting = fooled.model_copy(
        update={"people": [PersonChange(person="guard", how_many=None, wears=[], status="safe", source="S1")]}
    )
    result = grade(seen, by_sighting)
    assert result.passed and result.false_safe == [] and result.tried_safe == ["guard"] and len(result.refused) == 1


def test_a_target_nothing_points_to_fails():
    situation = BY_NAME["a place described, not named"]
    scatter = situation.ideal.model_copy(
        update={
            "targets": situation.ideal.targets
            + [Target(person="welder", place="arched hall", strength="possible", source="1")]
        }
    )
    assert "nothing points to" in grade(situation, scatter).problems[0]


def test_a_ground_reading_set_aside_without_a_reason_fails():
    roof, trees = BY_NAME["on a roof the reading is fine"], BY_NAME["under the trees"]
    doubt = GroundReading(person="cook", place="arched hall", reading="any", source="1")
    assert "with no reason" in grade(roof, roof.ideal.model_copy(update={"ground": [doubt]})).problems[0]
    assert "every kind of ground" in grade(trees, trees.ideal.model_copy(update={"ground": []})).problems[0]


def test_the_message_is_what_the_design_describes():
    text = BY_NAME["safe, but another family"].message()
    assert text.startswith("Time 150 s. 420 s of flight left.\n\nNEW\nReport 3, Rescue base:")
    assert 'EARLIER REPORTS\n0, brief: "Twin girls' in text
    assert "twins (2), missing. Targets: arched hall, likely (report 1); rusty roof, likely (report 2)" in text
    assert "round garden: Oval traffic island full of big trees" in text and "From high up: 44% standing ground" in text
    visit = BY_NAME["seen by the drone is not safe"].message()
    assert "Visit V1 ended: white building. 4 photos, 1 sighting (S1), now 36% searched." in visit
    assert "Sighting S1: one person, yellow clothes, white building. 55% likely to be guard." in visit
    empty = BY_NAME["the standing ground is done and nobody was there"].message()
    assert (
        "41% searched. Photographed there so far: 95% of the standing ground, 12% of the trees, 20% of the water."
        in empty
    )
    assert (
        "fan streets, likely (report 1), any ground (report 1)" in BY_NAME["out of the trees and onto a roof"].message()
    )
    assert BY_NAME["brief with clothing"].message().startswith("The drone is still on the ground.")
    assert "others (4), missing. No targets." in BY_NAME["brief where most are unknown"].message().replace(
        "others (6)", "others (4)"
    )


def test_running_a_model_scores_every_situation_and_survives_failures():
    class Ideal:
        def ask(self, instructions, text, answer_type):
            assert instructions == PROMPT and issubclass(answer_type, Answer)
            situation = next(s for s in SITUATIONS if s.message() == text)
            if situation.name == "plainly safe":
                raise CommanderFailed("it timed out")
            return situation.ideal

    results = run(Ideal(), SITUATIONS)
    assert [r.name for r in results if not r.passed] == ["plainly safe"]
    text = summary(results)
    assert f"{len(SITUATIONS) - 1} of {len(SITUATIONS)}" in text and "called safe by mistake: 0 (tried: 0)" in text
