from cards_game.cards import sorted_deck


def test_sorted_deck():
    assert len(list(sorted_deck())) == 52

