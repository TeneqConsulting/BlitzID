"""Bounded in-memory multipart parsing for API uploads.

FastAPI parses declared ``File``/``Form`` parameters before dependencies
run and Starlette spools file parts above 1 MiB to temporary files. The
upload routes instead depend on :func:`parse_upload_form`, which runs
after the auth dependency, streams every part into memory with hard
per-part caps, and never writes upload bytes to disk.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

from fastapi import HTTPException, Request
from python_multipart.exceptions import FormParserError
from python_multipart.multipart import MultipartParser, parse_options_header

from blitzid.api._errors import api_error
from blitzid.api._routes import file_count_for_path

_DEFAULT_MAX_FIELD_BYTES = 64 * 1024
_DEFAULT_MAX_FIELDS = 16
_MAX_PART_HEADER_BYTES = 64 * 1024
_ALLOWED_CHARSETS: Mapping[str, str] = MappingProxyType(
    {
        "utf-8": "utf-8",
        "utf8": "utf-8",
        "latin-1": "latin-1",
        "latin1": "latin-1",
        "iso-8859-1": "latin-1",
    }
)


@dataclass(frozen=True)
class UploadedFilePart:
    """One uploaded multipart file part held in memory."""

    data: bytes


@dataclass
class ParsedUploadForm:
    """Parsed multipart upload: repeated text fields and file parts."""

    fields: dict[str, list[str]] = field(default_factory=dict)
    files: dict[str, list[UploadedFilePart]] = field(default_factory=dict)

    def field(self, name: str) -> str | None:
        """Return the last value of a text field, or None when absent.

        Args:
            name: Form field name.

        Returns:
            The last submitted value, or None when the field is absent.
        """
        values = self.fields.get(name)
        return values[-1] if values else None

    def field_list(self, name: str) -> list[str]:
        """Return every value of a repeated text field.

        Args:
            name: Form field name.

        Returns:
            Submitted values in order; an empty list when absent.
        """
        return list(self.fields.get(name, ()))

    def require_field(self, name: str) -> str:
        """Return a required text field, raising FastAPI-style 422 if absent.

        Args:
            name: Form field name.

        Returns:
            The last submitted value.

        Raises:
            HTTPException: ``422`` when the field is absent.
        """
        value = self.field(name)
        if value is None:
            raise _missing(name)
        return value

    def require_file(self, name: str) -> UploadedFilePart:
        """Return the last uploaded part with this name or raise 422.

        Args:
            name: File part name.

        Returns:
            The last uploaded part with this name.

        Raises:
            HTTPException: ``422`` when no part with that name was uploaded.
        """
        parts = self.files.get(name)
        if not parts:
            raise _missing(name)
        return parts[-1]


def _missing(name: str) -> HTTPException:
    """Build a validation error for a missing form field."""
    return api_error(
        422,
        "validation_error",
        f"body.{name}: Field required",
        details={"field": name},
    )


def _invalid_multipart(detail: str = "invalid multipart form data") -> HTTPException:
    """Build the 400 for malformed multipart input."""
    return api_error(400, "invalid_upload", detail)


def _decode_form_text(src: bytes | bytearray, charset: str) -> str:
    """Decode multipart text strictly, failing closed with a 400."""
    try:
        return src.decode(charset)
    except UnicodeError as exc:
        raise _invalid_multipart(f"multipart data is not valid {charset}") from exc


def _parse_charset(params: Any) -> str:
    """Return an allowlisted multipart charset or reject it with 400."""
    raw = params.get(b"charset")
    if raw is None:
        return "utf-8"
    name = raw.decode("latin-1") if isinstance(raw, bytes) else str(raw)
    charset = _ALLOWED_CHARSETS.get(name.strip().lower())
    if charset is None:
        raise _invalid_multipart("unsupported multipart charset; use utf-8 or latin-1")
    return charset


class _BoundedMultiPartParser:
    """python-multipart callbacks that accumulate parts in memory."""

    def __init__(
        self,
        *,
        max_files: int,
        max_file_bytes: int,
        max_fields: int,
        max_field_bytes: int,
        charset: str,
    ) -> None:
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self.max_fields = max_fields
        self.max_field_bytes = max_field_bytes
        self.charset = charset
        self.fields: dict[str, list[str]] = {}
        self.files: dict[str, list[UploadedFilePart]] = {}
        self._file_count = 0
        self._field_count = 0
        self._header_name = bytearray()
        self._header_value = bytearray()
        self._content_disposition: bytes | None = None
        self._part_name = ""
        self._part_is_file = False
        self._part_size = 0
        self._chunks: list[memoryview] = []

    def on_part_begin(self) -> None:
        self._header_name = bytearray()
        self._header_value = bytearray()
        self._content_disposition = None
        self._part_name = ""
        self._part_is_file = False
        self._part_size = 0
        self._chunks = []

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_name += data[start:end]
        self._check_header_size()

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_value += data[start:end]
        self._check_header_size()

    def _check_header_size(self) -> None:
        if len(self._header_name) + len(self._header_value) > _MAX_PART_HEADER_BYTES:
            raise api_error(
                400,
                "invalid_upload",
                f"multipart part header exceeds the "
                f"{_MAX_PART_HEADER_BYTES // 1024} KB limit",
            )

    def on_header_end(self) -> None:
        if self._header_name.lower() == b"content-disposition":
            self._content_disposition = bytes(self._header_value)
        self._header_name = bytearray()
        self._header_value = bytearray()

    def on_headers_finished(self) -> None:
        disposition = self._content_disposition or b""
        _, options = parse_options_header(disposition)
        if b"name" not in options:
            raise _invalid_multipart("multipart part is missing a field name")
        self._part_name = _decode_form_text(options[b"name"], self.charset)
        if b"filename" in options:
            self._file_count += 1
            if self._file_count > self.max_files:
                raise _invalid_multipart(
                    f"too many uploaded files (maximum {self.max_files})"
                )
            self._part_is_file = True
        else:
            self._field_count += 1
            if self._field_count > self.max_fields:
                raise _invalid_multipart(
                    f"too many form fields (maximum {self.max_fields})"
                )

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        chunk_len = end - start
        if self._part_is_file:
            if self._part_size + chunk_len > self.max_file_bytes:
                mb = self.max_file_bytes // (1024 * 1024)
                raise api_error(
                    413, "payload_too_large", f"upload exceeds the {mb} MB limit"
                )
        elif self._part_size + chunk_len > self.max_field_bytes:
            raise api_error(
                413,
                "payload_too_large",
                f"form field exceeds the {self.max_field_bytes // 1024} KB limit",
            )
        self._part_size += chunk_len
        self._chunks.append(memoryview(data)[start:end])

    def on_part_end(self) -> None:
        data = b"".join(self._chunks)
        if self._part_is_file:
            part = UploadedFilePart(data=data)
            self.files.setdefault(self._part_name, []).append(part)
        else:
            self.fields.setdefault(self._part_name, []).append(
                _decode_form_text(data, self.charset)
            )
        self._chunks = []
        self._part_size = 0


def _parser_callbacks(parser: _BoundedMultiPartParser) -> Any:
    """Return the callback dict python-multipart expects."""
    return {
        "on_part_begin": parser.on_part_begin,
        "on_part_data": parser.on_part_data,
        "on_part_end": parser.on_part_end,
        "on_header_field": parser.on_header_field,
        "on_header_value": parser.on_header_value,
        "on_header_end": parser.on_header_end,
        "on_headers_finished": parser.on_headers_finished,
        "on_end": lambda: None,
    }


async def parse_upload_form(request: Request) -> AsyncIterator[ParsedUploadForm]:
    """FastAPI dependency: parse a bounded multipart upload in memory.

    The route's file budget (see ``_routes.file_count_for_path``) and
    ``ApiConfig.max_upload_bytes`` bound file parts; text fields are
    capped at 64 KiB. An admission semaphore bounded by
    ``max_ingest_concurrency`` is held through the route handler, so
    buffered forms and worker-pool waiters stay bounded, while a
    separate parse semaphore is released before handlers run so slow
    inference does not block parsing within that bound. Each body read
    must finish within ``body_timeout_seconds``. Malformed multipart
    data is a ``400``, an unsupported charset is a ``400``, text that
    fails to decode under the declared charset is a ``400``, and a
    non-multipart body is a ``422``.

    Args:
        request: Request carrying the multipart body; its app state
            supplies ``config``, ``upload_admission_semaphore``, and
            ``upload_parse_semaphore``.

    Yields:
        The parsed text fields and in-memory file parts.

    Raises:
        HTTPException: On parse errors, text decoding failures, timeouts,
            or limit violations.
    """
    raw_content_type = request.headers.get("content-type", "")
    media_type, params = parse_options_header(raw_content_type.encode("latin-1"))
    if media_type != b"multipart/form-data":
        raise api_error(
            422,
            "validation_error",
            "expected a multipart/form-data request body",
            details={"field": "content-type"},
        )
    boundary = params.get(b"boundary")
    if not boundary:
        raise _invalid_multipart(
            "multipart boundary is missing; set the boundary parameter in Content-Type"
        )
    charset = _parse_charset(params)

    config = request.app.state.config
    max_file_bytes = config.max_upload_bytes
    admission = request.app.state.upload_admission_semaphore
    parse_semaphore = request.app.state.upload_parse_semaphore
    await admission.acquire()
    try:
        await parse_semaphore.acquire()
        try:
            parser = _BoundedMultiPartParser(
                max_files=file_count_for_path(request.url.path),
                max_file_bytes=max_file_bytes,
                max_fields=_DEFAULT_MAX_FIELDS,
                max_field_bytes=_DEFAULT_MAX_FIELD_BYTES,
                charset=charset,
            )
            callbacks = _parser_callbacks(parser)
            stream_parser = MultipartParser(boundary, cast(Any, callbacks))
            try:
                async with asyncio.timeout(config.body_timeout_seconds):
                    try:
                        async for chunk in request.stream():
                            if chunk:
                                stream_parser.write(chunk)
                        stream_parser.finalize()
                    except FormParserError as exc:
                        raise _invalid_multipart() from exc
            except TimeoutError as exc:
                raise api_error(
                    408, "request_timeout", "request body timed out"
                ) from exc
        finally:
            parse_semaphore.release()
        yield ParsedUploadForm(fields=parser.fields, files=parser.files)
    finally:
        admission.release()
