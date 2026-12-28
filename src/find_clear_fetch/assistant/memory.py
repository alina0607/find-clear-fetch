"""What the robot saw, did and was told, in a small searchable database.

A robot that looks at the same desk all day sees the same thing thousands of times. Only changes are stored:
an object appears, moves, or disappears. Each sighting covers the whole time it stayed true, so "where was the
remote last night" has one matching row instead of hundreds.

What it did and was told is looked up in two ways at once: by the words (BM25), which is best for names, and
by the meaning (vectors), which also finds what was said in other words.
"""

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np

MOVED = 0.05  # metres; smaller changes are measurement noise
ALIKE = 0.35  # cosine from which an entry counts as having to do with a request
BEHIND = 0.10  # what is that much less alike than the best entry only distracts the language model
SAME = 0.60  # cosine from which a later fact may correct an earlier one; two on the same person reach it too
LATER = 3  # such facts that are added at most; the language model sees which of them changes something
FUSE = 60  # how little the first places count more than the next ones when two rankings are put together
STOPWORDS = set(
    "a an and are at be been by can could did do does for from get give has have he i in is it its last me "
    "my of on or our please robot saw see seen she that the their them they thing things this to was we were "
    "what when where which who with you your".split()
)


@dataclass(frozen=True)
class Entry:
    id: int
    kind: str  # "seen", "did" or "told"
    thing: str  # object name, empty for general facts
    text: str
    start: datetime
    end: datetime
    x: float | None = None
    y: float | None = None

    def __str__(self) -> str:
        if self.kind == "seen":
            return f"[{when(self.start)} until {when(self.end)}] {self.text}"
        return f"[{when(self.start)}] {self.text}"


def when(t: datetime) -> str:
    return t.strftime("%A %Y-%m-%d %H:%M")


def place(x: float, y: float) -> str:
    """Describe a spot as somebody sees it who sits opposite the robot, next to the camera."""
    side = "right side" if y > 0.05 else "left side" if y < -0.05 else "middle"
    return f"{side} of the desk, {'close to the robot' if x < 0.21 else 'close to the user'}"


class Meaning(Protocol):
    """Turns a sentence into a vector of length 1, see `meaning.Meaning`."""

    name: str

    def __call__(self, text: str, asked: bool = False) -> np.ndarray: ...


class Memory:
    def __init__(
        self,
        path: Path | str = ":memory:",
        meaning: Meaning | None = None,
        words: bool = True,
        later: bool = True,
    ):
        """`meaning` also finds what was said in other words. Without it only the words count.

        `words=False` leaves the words out, and `later=False` what was said later about a fact, to compare."""
        self.meaning, self.by_words, self.adds_later = meaning, words, later
        self.db = sqlite3.connect(path)
        self.db.executescript(
            """
            create table if not exists entry(
                id integer primary key, kind text, thing text, text text,
                start text, end text, x real, y real, open integer default 0);
            create virtual table if not exists words using fts5(text, tokenize='porter unicode61');
            create table if not exists meaning(id integer primary key, model text, vector blob);
            create table if not exists shape(id integer primary key, spots text);
            """
        )
        self._catch_up()

    def _catch_up(self) -> None:
        """Work out the meaning of what was stored without it, or with another model."""
        if self.meaning is None:
            return
        missing = self.db.execute(
            "select e.id, e.text from entry e left join meaning m on m.id = e.id and m.model = ? "
            "where e.kind != 'seen' and m.id is null",
            (self.meaning.name,),
        ).fetchall()
        for number, text in missing:
            self._store_meaning(number, text)
        self.db.commit()

    def _store_meaning(self, number: int, text: str) -> None:
        vector = np.asarray(self.meaning(text), np.float32).tobytes()
        self.db.execute(
            "insert or replace into meaning(id, model, vector) values (?, ?, ?)",
            (number, self.meaning.name, vector),
        )

    def _add(self, kind, thing, text, start, end, x=None, y=None, is_open=0) -> int:
        cursor = self.db.execute(
            "insert into entry(kind, thing, text, start, end, x, y, open) values (?,?,?,?,?,?,?,?)",
            (kind, thing, text, start.isoformat(), end.isoformat(), x, y, is_open),
        )
        self.db.execute("insert into words(rowid, text) values (?, ?)", (cursor.lastrowid, text))
        if self.meaning is not None and kind != "seen":  # where things lay is looked up by object and time
            self._store_meaning(cursor.lastrowid, text)
        self.db.commit()
        return cursor.lastrowid

    def observe(self, now: datetime, objects: list[tuple[str, float, float]]) -> None:
        """Compare one look at the desk with the last one and store what changed."""
        before = self.db.execute("select id, thing, x, y from entry where open = 1").fetchall()
        remaining = list(objects)
        for row, thing, x, y in before:
            near = [o for o in remaining if o[0] == thing and (o[1] - x) ** 2 + (o[2] - y) ** 2 < MOVED**2]
            if near:
                remaining.remove(near[0])
                self.db.execute("update entry set end = ? where id = ?", (now.isoformat(), row))
            else:
                self.db.execute("update entry set open = 0 where id = ?", (row,))
        for thing, x, y in remaining:
            self._add("seen", thing, f"The {thing} was on the {place(x, y)}.", now, now, x, y, 1)
        self.db.commit()

    def did(self, now: datetime, text: str, thing: str = "") -> None:
        self._add("did", thing, text, now, now)

    def told(self, now: datetime, fact: str, spots: np.ndarray | None = None) -> int:
        """`spots`: where the snacks of a pattern lie that the user showed and that `fact` is about."""
        number = self._add("told", "", f"The user said: {fact}", now, now)
        if spots is not None:
            self.db.execute(
                "insert into shape values (?, ?)", (number, json.dumps(np.asarray(spots).tolist()))
            )
            self.db.commit()
        return number

    def shape(self, number: int) -> np.ndarray | None:
        """The pattern that was shown with this fact, if there was one."""
        row = self.db.execute("select spots from shape where id = ?", (number,)).fetchone()
        return np.array(json.loads(row[0])).reshape(-1, 2) if row else None

    def last_seen(self, thing: str) -> Entry | None:
        found = self.search(thing=thing, kind="seen", limit=1)
        return found[-1] if found else None

    def facts(self, request: str, limit: int = 4) -> list[Entry]:
        """What the user once told us that has to do with `request`, oldest first."""
        return sorted((e for told in self.told_about(request, limit) for e in told), key=lambda e: e.start)

    def told_about(self, request: str, limit: int = 4) -> list[list[Entry]]:
        """The facts that have to do with `request`, each followed by what was said later about the same.

        Up to LATER facts are added for that, because they may correct an earlier one: "Noah changed his mind"
        has little to do with "my boy", but much with "my son Noah likes squares"."""
        rows = self._best(request, "e.kind = 'told'", [], limit)
        if not self.meaning or not self.adds_later:
            return [[e] for e in sorted(map(_entry, rows), key=lambda e: e.start)]
        vectors = self._vectors_of_facts()
        rows += self._said_later(rows, vectors)
        groups: list[list[Entry]] = []
        for entry in sorted(map(_entry, rows), key=lambda e: e.start):
            alike = [max(_alike(vectors, e.id, entry.id) for e in group) for group in groups]
            if alike and max(alike) >= SAME:
                groups[int(np.argmax(alike))].append(entry)
            else:
                groups.append([entry])
        return groups

    def _best(self, query: str, condition: str, values: list, limit: int) -> list[tuple]:
        """The entries that fit `query` best, by their words and by their meaning, the best first."""
        by_words = self._with_words(query, condition, values, limit) if self.by_words else []
        by_meaning = self._with_meaning(query, condition, values, limit) if self.meaning else []
        # Reciprocal rank fusion: only the places count, because the two kinds of scores cannot be compared.
        rows, score = {}, {}
        for ranking in (by_words, by_meaning):
            for place, row in enumerate(ranking):
                rows[row[0]] = row
                score[row[0]] = score.get(row[0], 0.0) + 1 / (FUSE + place)
        return [rows[number] for number in sorted(rows, key=lambda n: -score[n])[:limit]]

    def _vectors_of_facts(self) -> dict[int, np.ndarray]:
        found = self.db.execute(
            "select m.id, m.vector from meaning m join entry e on e.id = m.id "
            "where m.model = ? and e.kind = 'told'",
            (self.meaning.name,),
        )
        return {number: np.frombuffer(vector, np.float32) for number, vector in found}

    def _said_later(self, rows: list[tuple], vectors: dict[int, np.ndarray]) -> list[tuple]:
        """Facts told after one of `rows` that are much like it, the most alike first."""
        known, alike = {row[0]: row[4] for row in rows}, {}
        for row in self.db.execute(f"{_SELECT} where e.kind = 'told'").fetchall():
            earlier = [_alike(vectors, k, row[0]) for k, start in known.items() if start < row[4]]
            if row[0] not in known and earlier and max(earlier) >= SAME:
                alike[row] = max(earlier)
        return sorted(alike, key=lambda row: -alike[row])[:LATER]

    def _with_words(self, query: str, condition: str, values: list, limit: int) -> list[tuple]:
        match = _match(query)
        if not match:
            return []
        return self.db.execute(
            f"{_SELECT} join words on words.rowid = e.id where words match ? and {condition} "
            "order by bm25(words), e.end desc limit ?",
            (match, *values, limit),
        ).fetchall()

    def _with_meaning(self, query: str, condition: str, values: list, limit: int) -> list[tuple]:
        if not query.strip():
            return []
        found = self.db.execute(
            f"{_SELECT_MEANING} join meaning m on m.id = e.id where m.model = ? and {condition}",
            (self.meaning.name, *values),
        ).fetchall()
        if not found:
            return []
        vectors = np.array([np.frombuffer(row[-1], np.float32) for row in found])
        alike = vectors @ np.asarray(self.meaning(query, asked=True), np.float32)
        least = max(ALIKE, alike.max() - BEHIND)
        return [found[i][:-1] for i in np.argsort(-alike, kind="stable")[:limit] if alike[i] >= least]

    def recent(self, limit: int) -> list[Entry]:
        rows = self.db.execute(f"{_SELECT} order by e.end desc, e.id desc limit ?", (limit,)).fetchall()
        return [_entry(r) for r in rows]

    def search(
        self,
        query: str = "",
        thing: str = "",
        kind: str = "",
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 8,
    ) -> list[Entry]:
        """The best matches for `query` and the latest entries that fit, oldest first.

        `thing` narrows the result to one object, and facts count if they mention it. `since` and `until` keep
        everything that was true at some point in between.
        """
        where, values = [], []
        if thing:
            where.append("(e.thing = ? or (e.kind = 'told' and instr(lower(e.text), ?) > 0))")
            values += [thing, thing]
        if kind:
            where.append("e.kind = ?")
            values.append(kind)
        if since:
            where.append("(e.end >= ? or e.kind = 'told')")  # a fact holds from when it was told
            values.append(since.isoformat())
        if until:
            where.append("e.start <= ?")
            values.append(until.isoformat())
        condition = " and ".join(where) or "1"
        latest = f"{_SELECT} where {condition} order by e.end desc, e.id desc limit ?"
        best = self._best(query, condition, values, limit)
        if not best:
            rows = self.db.execute(latest, (*values, limit)).fetchall()
            return sorted((_entry(r) for r in rows), key=lambda e: e.end)
        # Half of the answer goes to the best matches and half to the latest, so that neither an old but exact
        # fact nor the current state of things gets lost.
        picked = {r[0]: r for r in best[: limit // 2]}
        if self.meaning:  # which facts matter is known then, and the latest ones would only distract
            latest = (
                f"{_SELECT} where {condition} and e.kind != 'told' order by e.end desc, e.id desc limit ?"
            )
        for r in [*self.db.execute(latest, (*values, limit)), *best[limit // 2 :]]:
            if len(picked) < limit:
                picked.setdefault(r[0], r)
        return sorted((_entry(r) for r in picked.values()), key=lambda e: e.end)


_COLUMNS = "e.id, e.kind, e.thing, e.text, e.start, e.end, e.x, e.y"
_SELECT = f"select {_COLUMNS} from entry e"
_SELECT_MEANING = f"select {_COLUMNS}, m.vector from entry e"


def _match(text: str) -> str:
    """A full-text query for any of the telling words in `text`."""
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    return " OR ".join(f'"{w}"' for w in words)


def _alike(vectors: dict[int, np.ndarray], a: int, b: int) -> float:
    return float(vectors[a] @ vectors[b])


def _entry(row) -> Entry:
    number, kind, thing, text, start, end, x, y = row
    return Entry(number, kind, thing, text, datetime.fromisoformat(start), datetime.fromisoformat(end), x, y)
