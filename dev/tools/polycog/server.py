"""Read-only browser experiment. Only temporary synthetic Spamuel snapshots are exposed."""
import argparse
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from pydantic import BaseModel

from dev.tools.polycog.contracts import Evidence, Scenario, SearchRequest
from dev.tools.polycog.ghost import match_facts, observations, write_demo
from dev.tools.polycog.search import Problem
from pm.records.base import RecordScope

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[2]
DIST = HERE / "web/dist"
SHARED = ROOT / "pm/tools/inspector/static"


class Source(BaseModel):
    """A synthetic record and its links within the displayed projection."""

    record_id: int
    kind: str
    content: str
    subtype: str = "NoSubtype"
    feature_subtype: str = ""
    links: list[int] = []


class Catalogue(BaseModel):
    """The same accepted facts ground every search in this scenario."""

    scenario: Scenario
    observed: dict[str, list[Evidence]]  # pm-lint: allow PM004 -- fact ID index
    items: list[Source]


def catalogue(name: str) -> Catalogue:
    """Project the demo once and release its temporary checkpoint."""
    scenario = Scenario.model_validate_json((HERE / f"{name}.json").read_bytes())
    with TemporaryDirectory() as folder:
        database = Path(folder) / "ghost.db"
        write_demo(database, scenario)
        projection = observations(database, RecordScope(), datetime.now(UTC).replace(tzinfo=None),
                                  include_memories=True)
    records: dict[int, Source] = {}  # pm-lint: allow PM004 -- knoxel ID index
    for key, memory in projection.memories.items():
        records[key] = Source(record_id=key, kind="Feature", feature_subtype="WorldEvent",
                              content=memory.description)
    for claim in projection.claims:
        for node in (claim.source, claim.target):
            records.setdefault(node.id, Source(record_id=node.id, kind="GraphNode", content=node.name))
        edge = claim.edge
        records[edge.id] = Source(record_id=edge.id, kind="GraphEdge", content=edge.fact_text,
                                  links=[edge.source_id, edge.target_id, edge.source_memory_id])
    return Catalogue(scenario=scenario, observed=match_facts(scenario, projection.claims),
                     items=list(records.values()))


def search_input(data: Catalogue, query: str) -> SearchRequest:
    """Validate all browser edits before constructing the planning problem."""
    params = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=100)
    if params.keys() - {"goal", "omit", "assume", "disable"}:
        raise ValueError("Unexpected search parameter")
    scenario = data.scenario.model_copy()
    scenario.goals = frozenset(params["goal"]) if "goal" in params else scenario.goals
    omitted = frozenset(params.get("omit", []))
    assumed = frozenset(params.get("assume", []))
    disabled = frozenset(params.get("disable", []))
    scenario.check_names(assumed | scenario.goals)
    scenario.check_state(scenario.goals)
    if not omitted.issubset(data.observed) or assumed.intersection(data.observed):
        raise ValueError("Only observed facts can be omitted. Only unobserved facts can be assumed.")
    if disabled.difference(action.name for action in scenario.actions):
        raise ValueError("Unknown action")
    observed = {key: sources for key, sources in data.observed.items() if key not in omitted}
    scenario.check_state(assumed.union(observed.keys()))
    return SearchRequest(scenario=scenario, observed=observed, interpreted={}, assumed=assumed,  # pm-lint: allow PM005 -- fact ID indexes
                         disabled=disabled, limit=10000, trace=False, compare=True)


class Explorer(ThreadingHTTPServer):
    """Share the synthetic catalogues. Each request owns its own PolyCog search."""

    def __init__(self, port: int) -> None:
        self.examples = {name: catalogue(name) for name in ("door", "cottage")}
        super().__init__(("0.0.0.0", port), Handler)


class Handler(BaseHTTPRequestHandler):
    """Expose only bundled assets, shared inspector resources and synthetic results."""

    def send_bytes(self, content: bytes, mime: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def asset(self, path: Path) -> None:
        self.send_bytes(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    def do_GET(self) -> None:
        if not isinstance(self.server, Explorer):
            raise TypeError("Handler requires the PolyCog explorer")
        url = urlsplit(self.path)
        folder, _, resource = url.path.removeprefix("/").partition("/")
        if url.path == "/":
            self.send_response(302)
            self.send_header("Location", "/door/")
            self.end_headers()
        elif folder == "dist" and resource in {file.name for file in DIST.iterdir() if file.is_file()}:
            self.asset(DIST / resource)
        elif folder == "shared" and resource in {
            "knoxel-inspector.js", "record-links.js", "investigation-ui.js", "theme.css", "knoxel-inspector.css"
        }:
            self.asset(SHARED / resource)
        elif folder not in self.server.examples:
            self.send_error(404)
        elif resource == "":
            self.asset(HERE / "web/index.html")
        elif resource in ("api/config", "api/knoxel-types"):
            data = self.server.examples[folder]
            self.send_bytes(data.model_dump_json().encode(), "application/json")  # pm-lint: allow PM007 -- HTTP
        elif resource == "api/plan":
            try:
                request = search_input(self.server.examples[folder], url.query)
            except ValueError as error:
                self.send_bytes(str(error).encode(), "text/plain", 400)
                return
            problem = Problem(request)
            report = problem.report()
            self.send_bytes(report.model_dump_json().encode(), "application/json")  # pm-lint: allow PM007 -- HTTP
        else:
            self.send_error(404)


def main() -> None:
    """Start the interactive explorer in the current Python interpreter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8796)
    args = parser.parse_args()
    (DIST / "app.js").resolve(strict=True)
    with Explorer(args.port) as server:
        print(f"Plan explorer http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
