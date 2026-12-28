"""One conversation with the robot: look, remember, understand, act, answer."""

from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from .brain import Brain, Decision
from .memory import Memory, place
from .numbers import numbers


def announcement(decision: Decision) -> str:
    """What the model said before it lays snacks out, unless it promises something else than it chose."""
    pattern, count = decision.pattern, decision.count
    if f"{pattern}s" in decision.say.lower() or numbers(decision.say) - {str(count)}:
        return f"One {pattern} with {count} snacks, coming right up!"
    return decision.say


def recalled(say: str, count: int) -> str:
    """What the model said before it repeats a pattern of `count` snacks, unless it names another number."""
    return "I remember that one. Here it comes!" if numbers(say) - {str(count)} else say


class Desk(Protocol):
    """What the helper needs from the robot, simulated or physical."""

    def look(self) -> list[tuple[str, float, float]]:
        """Objects in plain sight: (name, x, y)."""

    def fetch(self, thing: str, remembered: tuple[float, float] | None) -> tuple[bool, str]:
        """Bring an object. Returns whether it arrived and what to tell the user."""


class Helper:
    def __init__(
        self,
        brain: Brain,
        memory: Memory,
        desk: Desk,
        say: Callable[[str], None] = print,
        clock: Callable[[], datetime] = datetime.now,
        tell: Callable[[str], None] | None = None,
    ):
        """`say` speaks exactly these words; `tell` may put a plain fact differently."""
        self.tell = tell or say
        self.brain, self.memory, self.desk, self.say, self.clock = brain, memory, desk, say, clock
        self.shown = None  # the pattern that the user showed last

    def look(self) -> list[tuple[str, float, float]]:
        seen = self.desk.look()
        self.memory.observe(self.clock(), seen)
        return seen

    def hear(self, request: str) -> Decision:
        seen = self.look()
        decision = self.brain.decide(
            request, [(n, place(x, y)) for n, x, y in seen if n in self.brain.things]
        )
        said = decision.say
        if decision.action == "arrange":
            said = announcement(decision)
        if decision.action == "repeat":
            said = recalled(said, len(self.memory.shape(decision.number)))
        self.say(said)
        if decision.action == "remember":
            self.remember(request, decision.fact)
        if decision.action == "fetch":
            self.fetch(decision.thing)
        if decision.action == "arrange":
            self.arrange(decision.pattern, decision.count)
        if decision.action == "copy":
            self.copy()
        if decision.action == "repeat":
            self.repeat(decision.number)
        if decision.action == "look":
            self.brain.result = seen_now = self.desk.count()
            self.say(seen_now)
        return decision

    def fetch(self, thing: str) -> bool:
        last = self.memory.last_seen(thing)
        arrived, message = self.desk.fetch(thing, (last.x, last.y) if last else None)
        outcome = (
            f"I brought the {thing} to the user." if arrived else f"I failed to bring the {thing}: {message}."
        )
        self.memory.did(self.clock(), outcome, thing)
        self.brain.result = outcome
        self.say(message)
        self.look()
        return arrived

    def arrange(self, pattern: str, count: int) -> bool:
        done, message = self.desk.arrange(pattern, count)
        outcome = message if done else f"I failed to lay out the {pattern}: {message}"
        self.memory.did(self.clock(), outcome, pattern)
        self.brain.result = outcome
        self.tell(message)
        return done

    def remember(self, request: str, fact: str) -> None:
        """Keep a fact, and with it the pattern that the user showed last if the fact is about that."""
        is_pattern = self.shown is not None and self.brain.is_about_pattern(request)
        self.memory.told(self.clock(), fact, self.shown if is_pattern else None)

    def copy(self) -> bool:
        """Lay the same as the user, while they lay it."""
        done, message, spots = self.desk.copy()
        if len(spots):
            self.shown = spots
        self._came_of_it(message)
        return done

    def repeat(self, number: int) -> bool:
        """Lay a pattern again that the user once showed."""
        done, message = self.desk.repeat(self.memory.shape(number))
        self._came_of_it(message)
        return done

    def _came_of_it(self, message: str) -> None:
        self.memory.did(self.clock(), message)
        self.brain.result = message
        self.tell(message)
