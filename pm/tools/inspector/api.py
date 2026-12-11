"""The JSON endpoints that the inspector page calls.

Each endpoint reads a prepared index. None of them runs cognition, calls a
model, or saves the store, so a page refresh is always safe on a character's
own checkpoint.

``InspectorApi.get`` returns a ``(status, payload)`` pair. The server turns
that pair into a response. Errors carry a short message that names what the
reader can do next. The full traceback stays in the terminal and in
:attr:`InspectorApi.errors`, because the traceback is for the person who
started the command, not for the page.
"""
from __future__ import annotations

import traceback
from contextlib import closing
import json
import sqlite3
from operator import attrgetter

from pm.llm.prompt_images import restore_prompt_images
from pm.records.media import metadata_media

from pm.tools.inspector.model import ClusterPage, MemoryIndex
from pm.tools.inspector.rendering import StoryPrompts, StoryRenderer

#: The most rows one page returns. The page asks for less, never more.
MAX_PAGE = 500
QueryParameters = dict[str, list[str]]  # pm-lint: allow PM004 -- urllib.parse.parse_qs request parameters


def query_integer(query: QueryParameters, name: str, default: int) -> int:
    """Return one integer query value. Raises ``ValueError`` when it is not a number."""
    values = query.get(name)
    if not values or values[0] == "":
        return default
    return int(values[0])


def query_text(query: QueryParameters, name: str, default: str = "") -> str:
    """Return one optional text query value."""
    values = query.get(name)
    return values[0] if values else default


def _page(query: QueryParameters, default_limit: int) -> tuple[int, int]:
    """Return the ``(offset, limit)`` of one list request, with the limit capped."""
    return query_integer(query, "offset", 0), min(query_integer(query, "limit", default_limit), MAX_PAGE)


class InspectorApi:
    """Answer inspector requests from one loaded checkpoint.

    The index and the renderer are built once, before the server starts. Every
    later request reads those objects. That keeps a page load cheap on a
    checkpoint of thousands of records, and it keeps the store read-only.
    """

    def __init__(self, index: MemoryIndex, renderer: StoryRenderer | None = None) -> None:
        self.index = index
        self.prompts = StoryPrompts()
        self.renderer = renderer or StoryRenderer(index, self.prompts)
        self.errors: list[dict] = []

    def get(self, path: str, query: QueryParameters) -> tuple[int, object]:
        """Return the ``(status, payload)`` for one API path.

        ``path`` is the part after ``/api``. ``query`` is the parsed query
        string. A bad number or an unknown view gives ``400``, an unknown id
        gives ``404``, and a failing render gives ``500`` with its message.
        """
        parts = [part for part in path.split("/") if part]
        try:
            return self._route(parts, query)
        except (KeyError, ValueError, IndexError) as error:
            status = 404 if isinstance(error, KeyError) else 400
            return status, {"error": f"{type(error).__name__}: {error}"}
        except Exception as error:
            self.errors.append({"path": path, "error": f"{type(error).__name__}: {error}",
                                "trace": traceback.format_exc()})
            return 500, {"error": f"{type(error).__name__}: {error}"}

    def _route(self, parts: list[str], query: QueryParameters) -> tuple[int, object]:
        """Send one path to its reader."""
        if not parts:
            return 400, {"error": "no endpoint given"}
        name, rest = parts[0], parts[1:]
        if name == "summary" and not rest:
            return 200, self.index.summary()
        if name == "counts" and not rest:
            kinds, pairs = self.index.counts()
            return 200, {"kinds": [row.model_dump() for row in kinds],
                         "subtypes": [row.model_dump() for row in pairs]}
        if name == "tree" and not rest:
            return 200, {"tree": self.index.tree()}
        if name == "census" and not rest:
            return 200, {"edges": [row.model_dump() for row in self.index.relation_census()]}
        if name == "requests":
            database = self.index.store.checkpoint
            if database is None:
                return 200, []
            with closing(sqlite3.connect(database.resolve().as_uri()+"?mode=ro", uri=True)) as db:
                if not rest:
                    return 200, [row[0] for row in db.execute("select hash from prompts order by rowid desc")]
                row = db.execute("select request,completion from prompts where hash=?", (rest[0],)).fetchone()
                if row is None:
                    raise KeyError(rest[0])
                return 200, {"request": restore_prompt_images(db, json.loads(row[0])),
                             "completion": json.loads(row[1]) if row[1] else None}
        if name == "prompts" and not rest:
            return 200, self.prompts.describe()
        if name == "errors" and not rest:
            return 200, {"errors": self.errors[-20:]}
        if name == "records" and not rest:
            return 200, self._records(query)
        if name == "clusters" and not rest:
            offset, limit = _page(query, 300)
            page = ClusterPage.select(self.index.clusters(), query_text(query, "text"), query_text(query, "sort", "level"),
                                      query_text(query, "dir", "desc") == "desc", offset, limit)
            return 200, page.model_dump()  # pm-lint: allow PM007 -- cluster list HTTP response
        if name == "cluster" and rest:
            key = int(rest[0])
            rows = self.index.clusters()
            cluster = next((row for row in rows if row.record_id == key), None)
            if cluster is None:
                raise KeyError(f"No cluster {key}")
            return 200, {"cluster": cluster.model_dump(),  # pm-lint: allow PM007 -- cluster membership HTTP response
                         "parents": [parent.model_dump() for parent in rows if key in parent.clusters]}
        if name == "timeline" and not rest:
            offset, limit = _page(query, 120)
            rows = self.index.timeline(slot=query_text(query, "slot"), limit=limit, offset=offset)
            return 200, {"total": len(self.index.tick_ids()), "offset": offset,
                         "items": [row.model_dump() for row in rows]}
        if name == "record" and rest:
            return self._record(int(rest[0]), rest[1:])
        if name == "ticks" and rest:
            return self._tick(int(rest[0]), rest[1:])
        return 400, {"error": f"unknown endpoint: /{'/'.join(parts)}"}

    def _records(self, query: dict) -> dict:
        """Return one page of the record list, filtered by text, kind, and subtype."""
        offset, limit = _page(query, 100)
        ids = self.index.matching(text=query_text(query, "text"), kind=query_text(query, "kind"),
                                  subtype=query_text(query, "subtype"))
        sort = query_text(query, "sort", "record_id")
        if sort not in {"record_id", "kind", "subtype", "tick_id", "timestamp", "preview", "content_chars"}:
            raise ValueError(f"Unknown record sort column {sort}")
        descending = query_text(query, "dir", "desc") == "desc"
        if sort == "record_id":
            if not descending:
                ids.reverse()
        else:
            rows = self.index.labels(ids)
            if sort == "timestamp":
                rows.sort(key=lambda row: row.timestamp.isoformat() if row.timestamp else "", reverse=descending)
            else:
                rows.sort(key=attrgetter(sort), reverse=descending)
            ids = [row.record_id for row in rows]
        return {"total": len(ids), "offset": offset,
                "items": [row.model_dump() for row in self.index.labels(ids[offset:offset + limit])]}

    def _record(self, record_id: int, rest: list[str]) -> tuple[int, object]:
        """Return one record: its fields, its render, or its shard history."""
        if not rest:
            return 200, self.index.detail(record_id).model_dump()
        if rest[0] == "images":
            media = metadata_media(self.index.records[record_id].metadata)
            return 200, [{"src": image.data_url(), "alt": image.alt_text} for image in media.images]
        if rest[0] == "render":
            return 200, self.renderer.record(record_id).model_dump()
        if rest[0] == "shards":
            return 200, {"hits": [hit.model_dump() for hit in self.index.shard_hits(record_id)[:MAX_PAGE]]}
        return 400, {"error": f"unknown record view: {rest[0]}"}

    def _tick(self, tick_id: int, rest: list[str]) -> tuple[int, object]:
        """Return one cycle: the full render, its GWT turn, its trace, or its story."""
        if not rest:
            return 200, self.renderer.tick(tick_id).model_dump()
        if rest[0] == "turn":
            return 200, self.index.turns[tick_id].model_dump(mode="json")
        if rest[0] == "trace":
            turn = self.index.turns.get(tick_id)
            trace = turn.trace if turn is not None else None
            return 200, trace.model_dump(mode="json") if trace is not None else {"trace": None}
        if rest[0] == "story":
            return 200, self.renderer.story(tick_id).model_dump()
        return 400, {"error": f"unknown cycle view: {rest[0]}"}


__all__ = ["MAX_PAGE", "InspectorApi"]
