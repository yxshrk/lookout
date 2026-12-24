from types import SimpleNamespace

import numpy as np

from lookout.vision.judge import MOST, TILE, ClaudeJudge, Spot, Verdict, Verdicts, sheet


def test_the_sheet_numbers_the_highest_scores_first_and_stops_at_the_cap():
    image = np.zeros((480, 640, 3), np.uint8)
    spots = [Spot(10 + 20 * i, 100, 0.2 + i / 100) for i in range(30)]
    picture, chosen = sheet(image, 0.05, spots)
    assert len(chosen) == MOST
    assert [s.score for s in chosen] == sorted((s.score for s in spots), reverse=True)[:MOST]
    assert picture.size == (6 * (TILE + 10), 4 * (TILE + 32))


def test_each_cut_out_is_four_metres_with_the_spot_at_its_centre():
    image = np.zeros((400, 400, 3), np.uint8)
    image[200, 300] = 255  # one white pixel, the spot
    picture, _ = sheet(image, 0.1, [Spot(300, 200, 0.5)])  # 4 m at 0.1 m a pixel is 40 pixels across
    tile = np.asarray(picture)[26:26 + TILE, 5:5 + TILE].sum(axis=2)
    y, x = np.unravel_index(tile.argmax(), tile.shape)
    assert abs(x - TILE / 2) <= TILE / 40 + 1 and abs(y - TILE / 2) <= TILE / 40 + 1


def test_a_spot_at_the_photo_edge_is_still_cut_out():
    picture, chosen = sheet(np.full((100, 100, 3), 90, np.uint8), 0.05, [Spot(0, 99, 0.3)])
    assert len(chosen) == 1 and np.asarray(picture)[26 + TILE // 2, 5 + TILE // 2].tolist() == [90, 90, 90]


def test_a_number_the_judge_leaves_out_counts_as_cannot_tell():
    answer = Verdicts(verdicts=[Verdict(number=1, answer="person"), Verdict(number=3, answer="not a person")])
    response = SimpleNamespace(stop_reason="end_turn", parsed_output=answer, usage=None)
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=lambda **_: response)))
    picture, _ = sheet(np.zeros((100, 100, 3), np.uint8), 0.05, [Spot(50, 50, 0.3)] * 3)
    answers, _ = ClaudeJudge(client=client).judge(picture, 3)
    assert answers == ["person", "cannot tell", "not a person"]
