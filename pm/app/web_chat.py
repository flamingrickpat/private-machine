"""A network web chat for one running companion.

The server runs in its own thread beside the application. It reads public
dialogue from the live ``MemoryStore`` and hands new messages to a submit
callable. It owns no memory: every message that the page shows is an
accepted record, so a restart shows the same history.

The page is one static HTML file with a script and a style sheet under
``pm/app/static/web_chat/``. It needs no framework and no build step.

API:

- ``GET /api/session`` returns :class:`ChatSession`.
- ``GET /api/messages?after=<id>`` returns :class:`MessagePage`.
- ``POST /api/messages`` with :class:`PostMessage` JSON calls the submit
  callable and returns :class:`PostResult`. A message can carry images as
  base64 (:class:`PostImage`); they are stored in the dialogue record.
- ``GET /api/media/<record_id>/<image_id>`` returns the bytes of one image
  of one public dialogue record, with its MIME type. History never holds base64.

The server binds to ``0.0.0.0`` and has no authentication. The login name
only selects the speaker. Anyone who can open the URL can speak as any name.
"""
from __future__ import annotations

import threading
import json
from collections.abc import Callable
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from pm.host.application import Application
from pm.constants import (WEB_CHAT_HOST, WEB_CHAT_MAX_BODY_BYTES, WEB_CHAT_MAX_IMAGE_BODY_BYTES, WEB_CHAT_MAX_IMAGE_BYTES,
                          WEB_CHAT_MAX_IMAGES, WEB_CHAT_MAX_NAME_CHARS, WEB_CHAT_POLL_MS)
from pm.memory.store import MemoryStore
from pm.records.enums import FeatureType, InterlocusType
from pm.records.media import IMAGE_TAG, MediaProvenance, RecordImage, image_from_base64, image_ids, record_media
from pm.records.memory_records import Feature

STATIC_ROOT = Path(__file__).resolve().parent / "static" / "web_chat"

#: URL path -> (file name, content type) of the static page files.
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}

#: The script and the style come only from this server. Message text never
#: becomes markup, and this policy blocks inline script as a second barrier.
CONTENT_SECURITY_POLICY = ("default-src 'self'; style-src 'self'; script-src 'self'; "
                           "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")

#: Submit callable: ``submit(text, speaker=name, images=[RecordImage, ...])``
#: commits one message and returns its exchange correlation ID.
Submit = Callable[..., str]


class ChatMessage(BaseModel):
    """One public dialogue line, as the page shows it.

    ``timestamp`` is the world time of the record in UTC. ``exchange_status``
    is ``pending`` or ``resolved`` on a human message that waits for or got a
    reply, and empty on other messages. ``images`` holds the image ids of the
    record, in tag order; ``text`` is the content without the image tags.
    The page loads each image from ``/api/media/<id>/<image id>``.
    """

    id: int
    speaker: str
    text: str
    timestamp: datetime
    from_companion: bool
    exchange_status: str = ""
    images: list[str] = Field(default_factory=list)


class MessagePage(BaseModel):
    """The answer of ``GET /api/messages``.

    ``messages`` holds the lines with an ID above ``after``, in time order.
    ``last_id`` is the highest message ID that the store holds; the page
    sends it as the next ``after``. ``thinking`` is true while a human
    message after the newest companion line still waits for its reply.
    """

    messages: list[ChatMessage]
    last_id: int
    thinking: bool


class ChatSession(BaseModel):
    """The names, poll interval, and shutdown control available to the page."""

    companion_name: str
    user_name: str
    poll_ms: int
    can_shutdown: bool


class PostImage(BaseModel):
    """One image of a posted message: its MIME type and its bytes as base64.

    The server checks the bytes (:func:`pm.records.media.image_from_bytes`):
    the magic bytes must match ``media_type``, and the decoded size must be
    at most :data:`pm.constants.WEB_CHAT_MAX_IMAGE_BYTES`.
    """

    model_config = ConfigDict(extra="forbid")

    media_type: str = Field(min_length=1)
    data_b64: str = Field(min_length=1, repr=False)
    name: str = ""


class PostMessage(BaseModel):
    """The body of ``POST /api/messages``. Names and text are stripped.

    A message needs text, images, or both. It holds at most
    :data:`pm.constants.WEB_CHAT_MAX_IMAGES` images. The text cannot hold
    an image tag, so a user cannot point at another record's image.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=WEB_CHAT_MAX_NAME_CHARS)
    text: str = Field(default="", max_length=WEB_CHAT_MAX_BODY_BYTES)
    images: list[PostImage] = Field(default_factory=list, max_length=WEB_CHAT_MAX_IMAGES)

    @model_validator(mode="after")
    def _not_empty(self) -> "PostMessage":
        if not self.text and not self.images:
            raise ValueError("A message needs text or an image.")
        if IMAGE_TAG.search(self.text):
            raise ValueError("The text must not contain an image tag. Attach the image instead.")
        return self


class PostResult(BaseModel):
    """The answer of ``POST /api/messages``."""

    correlation_id: str


class ErrorResult(BaseModel):
    """The answer of a rejected request."""

    error: str


class _DialogueMetadata(BaseModel):
    """The metadata key of a dialogue record that the page reads. Other keys are ignored."""

    model_config = ConfigDict(extra="ignore")

    exchange_status: str = ""


def _utc(value: datetime) -> datetime:
    """Return ``value`` as an aware UTC time. Records store naive UTC times."""
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def read_messages(store: MemoryStore, after: int = 0) -> MessagePage:
    """Read the public dialogue of ``store`` after the message ID ``after``.

    The read holds the store lock. A commit holds the same lock while it
    validates, writes the checkpoint, and installs the new records, so this
    read sees the state before or after a commit, never a part of one. The
    read only copies field values; it changes no record.

    Imported history counts like live dialogue. The order is world time,
    then ID. New messages always get a higher ID and a later time, so a page
    that appends the lines after its last ID keeps the time order.
    """
    import logging
    import time
    started = time.monotonic()
    companion = store.get_companion_name()
    with store.lock:
        lines = []
        scanned = 0
        for feature in store.all_features:
            scanned += 1
            if feature.feature_type != FeatureType.Dialogue or feature.interlocus != InterlocusType.Public:
                continue
            speaker = feature.source
            lines.append(ChatMessage(
                id=feature.id, speaker=speaker, text=IMAGE_TAG.sub("", feature.content).strip(),
                images=image_ids(feature.content),
                timestamp=_utc(feature.timestamp_world_begin),
                from_companion=speaker == companion,
                exchange_status=_DialogueMetadata.model_validate(feature.metadata).exchange_status,
            ))
    logging.getLogger(__name__).info("Chat read after=%s scanned=%s lines=%s seconds=%.3f",
                                     after, scanned, len(lines), time.monotonic() - started)
    lines.sort(key=lambda line: (line.timestamp, line.id))
    last_companion = max((index for index, line in enumerate(lines) if line.from_companion), default=-1)
    thinking = any(line.exchange_status == "pending" for line in lines[last_companion + 1:])
    return MessagePage(
        messages=[line for line in lines if line.id > after],
        last_id=max([after, *(line.id for line in lines)]),
        thinking=thinking,
    )


class WebChatServer:
    """Serve the chat page and its API on all IPv4 interfaces in one background thread.

    ``submit`` must commit the message before it returns, so the next poll
    shows it. ``port`` 0 takes a free port; ``url`` names the real one.
    The constructor binds the socket and raises ``OSError`` when the port
    is in use. ``stop`` lets the browser receive its final shutdown response,
    then closes the socket and joins the server thread.

    An exception inside a request is a bug in the runtime, not a bad
    request. The handler passes it to ``on_error`` (the application's crash
    path) and answers 500, so the app stops instead of hiding the error.
    """

    def __init__(self, store: MemoryStore | None, submit: Submit, *, port: int,
                 on_error: Callable[[BaseException], None], host: str = WEB_CHAT_HOST,
                 control: Callable[[str, dict], dict] | None = None,
                 shutdown_application: Application | None = None) -> None:
        self.store = store
        self.submit = submit
        self.on_error = on_error
        self.control = control
        self.stopping = threading.Event()
        self.shutdown_application = shutdown_application
        self.shutdown_responses = threading.Condition()
        self.pending_shutdown_responses = 0
        # Only wait for the browser's final shutdown response. Other HTTP
        # clients can hold a connection open without taking part in shutdown.
        self._httpd = ThreadingHTTPServer((host, port), _handler(self))
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="web_chat", daemon=True)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        # Windows cannot connect to an unspecified bind address.
        if host == "0.0.0.0":
            host = "127.0.0.1"
        return f"http://{host}:{port}/"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Stop serving. New messages cannot arrive after this returns."""
        self.stopping.set()
        with self.shutdown_responses:
            while self.pending_shutdown_responses:
                self.shutdown_responses.wait()
        if self._thread.is_alive():
            self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread.ident is not None:
            self._thread.join()

    def session(self) -> ChatSession:
        return ChatSession(companion_name=self.store.get_companion_name(),
                           user_name=self.store.get_user_name(), poll_ms=WEB_CHAT_POLL_MS,
                           can_shutdown=self.shutdown_application is not None)

    def names_the_companion(self, name: str) -> bool:
        """Return True when ``name`` is the companion's name or an alias of its entity.

        Such a login would make a human line read as the companion's speech.
        """
        with self.store.lock:
            companion = self.store.get_companion_name()
            companion_id = self.store.get_entity_id(companion)
            return name == companion or (companion_id is not None and self.store.get_entity_id(name) == companion_id)

    def post(self, message: PostMessage) -> PostResult:
        """Check the images of one message and hand it to the submit callable.

        Invalid image data raises ValueError; the handler answers 400 then.
        """
        images = [self.image(item) for item in message.images]
        return PostResult(correlation_id=self.submit(message.text, speaker=message.name, images=images))

    @staticmethod
    def image(item: PostImage) -> RecordImage:
        """Return the validated record image of one upload. Bad data raises ValueError."""
        image = image_from_base64(item.data_b64, item.media_type,
                                  provenance=MediaProvenance(source="user_upload", artifact_path=item.name))
        if image.size_bytes > WEB_CHAT_MAX_IMAGE_BYTES:
            raise ValueError(f"The image has {image.size_bytes} bytes; the limit is {WEB_CHAT_MAX_IMAGE_BYTES}.")
        return image

    def media(self, record_id: int, image_id: str) -> RecordImage | None:
        """Return one image of one public dialogue record, or None when the pair does not exist."""
        record = self.store.get_knoxel_by_id(record_id)
        if (not isinstance(record, Feature) or record.feature_type != FeatureType.Dialogue
                or record.interlocus != InterlocusType.Public):
            return None
        return next((image for image in record_media(record).images if image.id == image_id), None)


def _handler(chat: WebChatServer) -> type[BaseHTTPRequestHandler]:
    """Build the request handler class that serves ``chat``."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, model: BaseModel, status: int = 200) -> None:
            self._send(status, model.model_dump_json().encode("utf-8"), "application/json; charset=utf-8")

        def _json_error(self, error: str, status: int) -> None:
            self._json(ErrorResult(error=error), status)

        def _control(self, path: str, body: dict) -> None:
            if chat.control is None:
                return self._json_error("Runtime control is unavailable.", 503)
            try:
                result = chat.control(path, body)
            except (ValueError, KeyError) as error:
                return self._json_error(str(error), 400)
            self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _same_origin(self) -> bool:
            # A page of another site can send a POST to loopback. The browser
            # names that site in Origin, so only this server's own origin passes.
            host = self.headers["Host"]
            origin = self.headers["Origin"]
            return origin is None or origin == f"http://{host}"

        def do_GET(self) -> None:
            self._guarded(self._get)

        def do_POST(self) -> None:
            self._guarded(self._post)

        def _guarded(self, handle: Callable[[], None]) -> None:
            try:
                handle()
            except ConnectionError:
                # The browser closed the connection, for example when the tab
                # closes during a poll. This is not a runtime error.
                pass
            except BaseException as exc:  # a runtime bug must reach the application
                chat.on_error(exc)
                self._json(ErrorResult(error=f"Internal error: {type(exc).__name__}."), 500)

        def _get(self) -> None:
            path = urlparse(self.path)
            if path.path == "/v1/events":
                from pm.app.transport import serve_events
                return serve_events(self, chat)
            if path.path in {"/control/shutdown", "/control/stop"}:
                return self._json_error("Use POST to shut down PM.", 405)
            if path.path.startswith("/control/"):
                return self._control(path.path, {key: values[0] for key, values in parse_qs(path.query).items()})
            if chat.store is None and path.path.startswith("/api/"):
                return self._json_error("The participant has not started.", 503)
            if path.path == "/api/session":
                return self._json(chat.session())
            if path.path == "/api/messages":
                query = parse_qs(path.query)
                after = query["after"][0] if "after" in query else "0"
                if not after.isdigit():
                    return self._json(ErrorResult(error="after must be a non-negative integer."), 400)
                return self._json(read_messages(chat.store, int(after)))
            if path.path.startswith("/api/media/"):
                parts = path.path.removeprefix("/api/media/").split("/")
                image = chat.media(int(parts[0]), parts[1]) if len(parts) == 2 and parts[0].isdigit() else None
                if image is None:
                    return self._json(ErrorResult(error="Unknown image."), 404)
                return self._send(200, image.data(), image.media_type)
            if path.path in STATIC_FILES:
                name, content_type = STATIC_FILES[path.path]
                return self._send(200, (STATIC_ROOT / name).read_bytes(), content_type)
            return self._json(ErrorResult(error="Unknown path."), 404)

        def _post(self) -> None:
            path = urlparse(self.path).path
            if path in {"/v1/completions", "/v1/chat/completions", "/v1/completion"} or path.startswith("/control/"):
                return self._stimulus_or_control(path)
            if path != "/api/messages":
                return self._json(ErrorResult(error="Unknown path."), 404)
            if not self._same_origin():
                return self._json(ErrorResult(error="Cross-origin requests are rejected."), 403)
            length = self.headers["Content-Length"]
            # Images arrive as base64 inside the JSON body, so the body limit
            # covers several images. PostMessage limits the text separately.
            if length is None or not length.isdigit() or not 0 < int(length) <= WEB_CHAT_MAX_IMAGE_BODY_BYTES:
                return self._json(ErrorResult(error=f"The body must have 1 to {WEB_CHAT_MAX_IMAGE_BODY_BYTES} bytes."), 413)
            try:
                message = PostMessage.model_validate_json(self.rfile.read(int(length)))
            except ValidationError as exc:
                return self._json(ErrorResult(error=str(exc)), 400)
            if chat.names_the_companion(message.name):
                return self._json(ErrorResult(error="This name belongs to the companion. Choose another name."), 400)
            try:
                images = [chat.image(item) for item in message.images]
            except ValueError as exc:
                return self._json(ErrorResult(error=f"Invalid image: {exc}"), 400)
            from pm.app.control import IntakeClosed

            try:
                correlation_id = chat.submit(message.text, speaker=message.name, images=images)
            except IntakeClosed as error:
                return self._json_error(str(error), 503)
            return self._json(PostResult(correlation_id=correlation_id))

        def _stimulus_or_control(self, path: str) -> None:
            from pm.app.transport import CompletionStimulus, StimulusAccepted
            if not self._same_origin():
                return self._json_error("Cross-origin requests are rejected.", 403)
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or int(length) < 1:
                return self._json_error("A JSON body is required.", 400)
            try:
                body = json.loads(self.rfile.read(int(length)))
                if not isinstance(body, dict):
                    raise ValueError("The request must be a JSON object.")
                if path in {"/control/shutdown", "/control/stop"}:
                    after = parse_qs(urlparse(self.path).query).get("after")
                    if after is not None:
                        if not after[0].isdigit():
                            raise ValueError("after must be a non-negative integer.")
                        return self._shutdown_with_messages(int(after[0]))
                if path.startswith("/control/"):
                    return self._control(path, body)
                if chat.store is None:
                    return self._json_error("The participant has not started.", 503)
                request = CompletionStimulus.model_validate(body)
                speaker = request.user or chat.store.get_user_name()
                if chat.names_the_companion(speaker):
                    raise ValueError("The speaker name belongs to the companion.")
                options = {"speaker": speaker}
                if request.delivery_id:
                    options["delivery_id"] = request.delivery_id
                if request.entity_ref:
                    options["entity_ref"] = request.entity_ref
                stimulus_id = chat.submit(request.messages[-1]["content"], **options)
            except (ValueError, ValidationError) as error:
                return self._json_error(str(error), 400)
            except RuntimeError as error:
                return self._json_error(str(error), 503)
            return self._json(StimulusAccepted(stimulus_id=stimulus_id), 202)

        def _shutdown_with_messages(self, after: int) -> None:
            """Return final committed messages to the tab that requested shutdown."""
            app = chat.shutdown_application
            store = chat.store
            with chat.shutdown_responses:
                if chat.stopping.is_set() or app is None or store is None:
                    return self._json_error("Runtime control is unavailable.", 503)
                chat.pending_shutdown_responses += 1
            try:
                app.request_shutdown()
                app.shutdown_event.wait()
                # Bound delivery time if the requesting tab stops reading.
                self.connection.settimeout(5)
                if app.error is not None or not app.drained.is_set():
                    return self._json_error("PM shutdown did not complete. See its terminal output.", 500)
                return self._json(read_messages(store, after=after))
            except (ConnectionError, TimeoutError):
                return
            finally:
                with chat.shutdown_responses:
                    chat.pending_shutdown_responses -= 1
                    chat.shutdown_responses.notify_all()

    return Handler
