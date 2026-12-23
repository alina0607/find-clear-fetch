"""What the robot saw, did and was told, in a small searchable database.

A robot that looks at the same desk all day sees the same thing thousands of times. Only changes are stored:
an object appears, moves, or disappears. Each sighting covers the whole time it stayed true, so "where was the
remote last night" has one matching row instead of hundreds.
"""

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

MOVED = 0.05  # metres; smaller changes are measurement noise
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


class Memory:
    def __init__(self, path: Path | str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.executescript(
            """
            create table if not exists entry(
                id integer primary key, kind text, thing text, text text,
                start text, end text, x real, y real, open integer default 0);
            create virtual table if not exists words using fts5(text, tokenize='porter unicode61');
            """
        )

    def _add(self, kind, thing, text, start, end, x=None, y=None, is_open=0) -> None:
        cursor = self.db.execute(
            "insert into entry(kind, thing, text, start, end, x, y, open) values (?,?,?,?,?,?,?,?)",
            (kind, thing, text, start.isoformat(), end.isoformat(), x, y, is_open),
        )
        self.db.execute("insert into words(rowid, text) values (?, ?)", (cursor.lastrowid, text))
        self.db.commit()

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

    def told(self, now: datetime, fact: str) -> None:
        self._add("told", "", f"The user said: {fact}", now, now)

    def last_seen(self, thing: str) -> Entry | None:
        found = self.search(thing=thing, kind="seen", limit=1)
        return found[-1] if found else None

    def facts(self, request: str, limit: int = 4) -> list[Entry]:
        """What the user once told us that shares words with `request`, oldest first."""
        match = _match(request)
        if not match:
            return []
        rows = self.db.execute(
            f"{_SELECT} join words on words.rowid = e.id where words match ? and e.kind = 'told' "
            "order by bm25(words) limit ?",
            (match, limit),
        ).fetchall()
        return sorted((_entry(r) for r in rows), key=lambda e: e.start)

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
        """The best word matches (BM25) and the latest entries that fit, oldest first.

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
            where.append("e.end >= ?")
            values.append(since.isoformat())
        if until:
            where.append("e.start <= ?")
            values.append(until.isoformat())
        condition = " and ".join(where) or "1"
        latest = f"{_SELECT} where {condition} order by e.end desc, e.id desc limit ?"
        match = _match(query)
        if not match:
            rows = self.db.execute(latest, (*values, limit)).fetchall()
            return sorted((_entry(r) for r in rows), key=lambda e: e.end)
        # Half of the answer goes to the best matches and half to the latest, so that neither an old but exact
        # fact nor the current state of things gets lost.
        best = self.db.execute(
            f"{_SELECT} join words on words.rowid = e.id where words match ? and {condition} "
            "order by bm25(words), e.end desc limit ?",
            (match, *values, limit),
        ).fetchall()
        picked = {r[0]: r for r in best[: limit // 2]}
        for r in [*self.db.execute(latest, (*values, limit)), *best[limit // 2 :]]:
            if len(picked) < limit:
                picked.setdefault(r[0], r)
        return sorted((_entry(r) for r in picked.values()), key=lambda e: e.end)


_SELECT = "select e.id, e.kind, e.thing, e.text, e.start, e.end, e.x, e.y from entry e"


def _match(text: str) -> str:
    """A full-text query for any of the telling words in `text`."""
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    return " OR ".join(f'"{w}"' for w in words)


def _entry(row) -> Entry:
    number, kind, thing, text, start, end, x, y = row
    return Entry(number, kind, thing, text, datetime.fromisoformat(start), datetime.fromisoformat(end), x, y)
