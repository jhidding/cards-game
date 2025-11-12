"""
A Silly Card Game
=================

Implements a silly game, counting how many cards we need to draw before
reaching a Black Jack score of 42, counting aces as one point.

This example uses principles from functional programming to solve this
problem. Often introductions to functional programming emphasise the
concept of immutability but not that of expressibility.

This code demonstrates several principles (not all isolated to functional
programming!):

- **No illegal data.** Choose a type to represent your data that makes it
  illegal to express illegal states. In this case we go the extra mile to
  implement a `Card` data type composed of a `Suit` and `Kind` enum.
- **Use dataclasses.** we define types to combine data meaningfully.
  Preferably, a dataclass should be `frozen` to enforce immutability.
- **Small functions that are (mostly) pure.** every function has a single
  responsibility.
- **Use iterators/generators to compute sequences lazily.** This is part of a
  general tendency in functional programming to blur the boundary between
  data and code. Generators are data masquerading as code. Python's
  generator syntax makes this sort of programming particularly pretty.
- **Encapsulated mutability.** In the `shuffled_deck` function, we use in-place
  mutability of a list of cards, but this mutability is encapsulated to
  that function.
- **Use generic elemental functions that combine into more complex behaviour.**
  Specifically, we use `accumulate`, `zip`, `map` and `enumerate` to
  manipulate iterators.

Higher order functions
----------------------

The `map`, `reduce` (better known as *fold*), `filter`, and similar functions are
collectively known as *higher order functions*. This means that they take 
smaller functions as their input to produce more complex behaviour.

The advantages of this approach are not as self-evident as some of the
others in this list. Often, writing code in terms of simple for-loops can be
more readable. In a sense this is a good thing. The designers of Python found
these patterns so important that they made syntax like list-comprehensions and
generators, just to make this easier. What is important is that, as a programmer,
you learn to think in terms of these abstract operations on sequences. Then,
when you need to handle data that is a bit larger, you can abstract over these
operations.

Advantages of `itertools` functions over hand-rolling a loop:

- **robustness**. You have a smaller chance of introducing subtle bugs.
- **scalability**. If you need to scale up, you can consider using libraries like
  Dask to handle the computation.
- **composability**. These routines form a kind of mini-language (also known as a
  domain-specific language or DSL) that allow for components to be reused and
  combined in new ways.

Gems
----

The `sorted_deck` function is a little **gem** of the Python language. In as few
words as it would take to describe what it does, we have an implementation that
is both readable and efficient. Seeing and writing functions like this should
release a small dose of dopamine in your brain. If we would write this function in
complete functional style, we'd get `sorted_deck2`, short, powerful, but arguably
less "Pythonic".

The `run_game` function is a one-liner. This is only possible because we carefully
designed the `keep_score` function to fit in the *foldable* design pattern.
The `keep_score` function takes a state and an update as input, and returns a new
state:

```
def update(s: State, ds: Delta) -> State:
    pass
```

When we can model the progress of a game in such a function, we gain access to a
plethora of *reducing* or *folding* functions:

```
def fold[S, D](update: Callable[[S, D], S], iter: Iterable[D], state: S) -> S:
    for item in iter:
        state = update(state, item)
    return state
```

In this case, we can use `itertools.accumulate` that yields intermediate
results as well.

Note on using `__repr__`
------------------------

The `Suit`, `Kind`, and `Card classes implement the `__repr__` method
to get a nice representation in a Python REPL. In production code it
is desirable that the `__repr__` method returns a representation of an
object that would evaluate back to the original object, so:

    assert eval(repr(obj)) == obj
    
should always hold. Here that principle is violated for convenience.

Conclusion
----------

Python is a very flexible language, and it allows us to write some beautiful
functional code. However, the language was clearly not designed for this,
and overuse of these techniques will negatively affect readability. The
conclusion should be: there are times when to use and times when not to use
this, and there is no golden rule that can tell you when that is.
"""

from collections.abc import Generator, Iterable
from functools import reduce
from dataclasses import dataclass
from enum import Enum, StrEnum
from itertools import accumulate, takewhile, repeat, starmap, product
from collections import defaultdict
import random


class Suit(StrEnum):
    SPADES = "spades"
    CLOVES = "cloves"
    HEARTS = "hearts"
    DIAMONDS = "diamonds"

    def __repr__(self) -> str:
        return self.name[0]


class Kind(Enum):
    ACE = 1
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13

    def __repr__(self) -> str:
        if self.value <= 10:
            return str(self.value)
        else:
            return self.name[0]


@dataclass(frozen = True)
class Card:
    suit: Suit
    kind: Kind

    def __repr__(self) -> str:
        return repr(self.suit) + repr(self.kind)


def sorted_deck() -> Generator[Card]:
    """Generate a sequence of cards, sorted on suit first,
    kind second."""
    for suit in Suit:
        for kind in Kind:
            yield Card(suit, kind)


def sorted_deck2() -> Iterable[Card]:
    return starmap(Card, product(Suit, Kind))


def shuffled_deck(seed: int | None = None) -> list[Card]:
    """Generate a randomly shuffled deck. When `seed` is given,
    that seed is used to generate the sequence."""
    if seed is not None:
        random.seed(seed)

    deck = list(sorted_deck())
    random.shuffle(deck)
    return deck


def black_jack_min_value(card: Card) -> int:
    """Returns the minimum value of a card in the game
    of Black Jack. Specifically, aces return 1."""
    if card.kind.value >= 10:
        return 10
    else:
        return card.kind.value

    
def keep_score(score: int, card: Card) -> int:
    return score + black_jack_min_value(card)


def game_continues(score: int) -> bool:
    return score < 42


def run_game(deck: Iterable[Card]) -> Iterable[int]:
    return takewhile(game_continues, accumulate(deck, keep_score, initial=0))

        
def length[T](iter: Iterable[T]) -> int:
    return sum(1 for _ in iter)

        
def trace_game(deck: Iterable[Card]) -> list[tuple[Card, int]]:
    return list(zip(deck, run_game(deck)))


def run_n_games(n: int) -> defaultdict[int, int]:
    result: defaultdict[int, int] = defaultdict(lambda: 0)
    for _ in range(n):
        result[length(run_game(shuffled_deck()))] += 1
    return result


def run_n_games2(n: int) -> defaultdict[int, int]:
    def trial() -> int:
        return length(run_game(shuffled_deck()))

    def tally[T](hist: defaultdict[T, int], item: T) -> defaultdict[T, int]:
        hist[item] += 1
        return hist

    experiment = starmap(trial, repeat((), n))
    return reduce(tally, experiment, defaultdict(lambda: 0))
   

