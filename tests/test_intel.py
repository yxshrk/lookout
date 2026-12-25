from lookout.agent.intel import Document, FieldReport, Intel, Place


def intel():
    return Intel(
        "Two hikers are missing.",
        [Place("gully", 1, 2, 3, 4, "Dry stream bed.")],
        [
            Document(
                "Lost people",
                "# Behaviour\n\nYoung children: they often hide under bushes.\n\nHikers: they follow tracks downhill.",
            )
        ],
        [FieldReport(1, 0, "Police", "Car is empty."), FieldReport(2, 90, "Farmer", "Two walkers by the stream.")],
    )


def test_reports_arrive_when_they_are_due_and_only_once():
    i = intel()
    assert [r.id for r in i.deliver(0)] == [1]
    assert i.deliver(89) == []
    assert [r.id for r in i.deliver(200)] == [2] and i.deliver(300) == []
    assert i.add(310, "You", "Nothing here").id == 3


def test_search_finds_the_right_note_in_other_word_forms():
    best = intel().search("where would a child hide?")[0]
    assert best.title == "Lost people" and "under bushes" in best.text


def test_a_report_still_to_come_cannot_be_found():
    i = intel()
    i.deliver(0)
    assert not any("walkers" in h.text for h in i.search("walkers stream farmer"))
    i.deliver(90)
    assert "walkers" in i.search("walkers stream farmer")[0].text


def test_a_search_with_nothing_to_match_returns_nothing():
    assert intel().search("") == [] and intel().search("the of and") == [] and intel().search("helicopter") == []
