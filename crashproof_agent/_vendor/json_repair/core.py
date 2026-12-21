"""Repair the broken JSON that language models often write, and say exactly what was changed.

The parser is tolerant: it reads the text the way a person would and writes valid JSON back out.
Every change is recorded as a Fix with its line and column, so nothing is repaired silently.
Strings are never decoded: valid escapes are copied through unchanged, so the output keeps the
exact text the model wrote. A repair is a guess about what was meant; see the README for limits.

The same logic is ported to JavaScript in docs/jsonrepair.js, and a test checks that both
versions give identical output and identical fix lists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

MAX_DEPTH = 200

_WS = " \t\r\n"
_ODD_WS = "\u00a0\ufeff"
_STRUCT_END = ",}]"
_HEX = "0123456789abcdefABCDEF"
_ESCAPES = '"\\/bfnrt'

_STRICT_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")
_LOOSE_NUMBER = re.compile(r"([+-]?)([0-9]*)(\.?)([0-9]*)((?:[eE][+-]?[0-9]+)?)\Z")
_RUN = re.compile(r"[^ \t\r\n\u00a0\ufeff,}\]]+")
_KEY_RUN = re.compile(r"[^ \t\r\n\u00a0\ufeff:,}\]]+")
_IDENT = re.compile(r"[A-Za-z_$][A-Za-z0-9_$-]*")
_FENCE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\r?\n?")
_KEY_AHEAD = re.compile(r'"[^"\n]*"[ \t\r\n]*:')


class Raw:
    """A finished JSON token: a string with its quotes, a number, true, false or null."""

    __slots__ = ("text",)

    def __init__(self, text: str):
        self.text = text


@dataclass(frozen=True)
class Fix:
    kind: str
    line: int
    col: int
    detail: str


@dataclass
class Result:
    text: str                      # the repaired JSON, or "" when it could not be repaired
    fixes: list = field(default_factory=list)
    ok: bool = True
    error: Optional[str] = None

    @property
    def changed(self) -> bool:
        return bool(self.fixes)


class _Fail(Exception):
    def __init__(self, message: str, pos: int):
        super().__init__(message)
        self.message = message
        self.pos = pos


def _strip(text: str) -> str:
    return text.strip(_WS)


def _strip_odd(text: str) -> str:
    return text.strip(_WS + _ODD_WS)


def _short(text: str) -> str:
    return text if len(text) <= 30 else text[:30] + "..."


def _esc_body(text: str) -> str:
    out = []
    for c in text:
        if c == "\\":
            out.append("\\\\")
        elif c == '"':
            out.append('\\"')
        elif ord(c) < 0x20:
            out.append(_escape_char(c))
        else:
            out.append(c)
    return "".join(out)


def _escape_char(c: str) -> str:
    table = {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f"}
    return table.get(c) or "\\u%04x" % ord(c)


class _Parser:
    def __init__(self, text: str):
        self.s = text
        self.n = len(text)
        self.i = 0
        self.fixes: list = []

    # -- helpers ------------------------------------------------------------

    def fix(self, kind: str, pos: int, detail: str) -> None:
        line = self.s.count("\n", 0, pos) + 1
        col = pos - (self.s.rfind("\n", 0, pos) + 1) + 1
        self.fixes.append(Fix(kind, line, col, detail))

    def peek(self) -> Optional[str]:
        return self.s[self.i] if self.i < self.n else None

    def skip(self) -> None:
        s, n = self.s, self.n
        while self.i < n:
            c = s[self.i]
            if c in _WS:
                self.i += 1
            elif c in _ODD_WS:
                self.fix("odd_whitespace", self.i, "removed a non-JSON space character")
                self.i += 1
            elif c == "/" and s.startswith("//", self.i):
                start = self.i
                end = s.find("\n", self.i)
                self.i = n if end < 0 else end
                self.fix("comment", start, "removed a // comment")
            elif c == "/" and s.startswith("/*", self.i):
                start = self.i
                end = s.find("*/", self.i + 2)
                self.i = n if end < 0 else end + 2
                self.fix("comment", start, "removed a /* */ comment")
            else:
                break

    # -- values -------------------------------------------------------------

    def value(self, depth: int):
        if depth > MAX_DEPTH:
            raise _Fail("nesting is deeper than %d levels" % MAX_DEPTH, self.i)
        self.skip()
        c = self.peek()
        if c is None:
            self.fix("truncated", self.i, "the text ended where a value was expected; used null")
            return Raw("null")
        if c == "{":
            return self.obj(depth)
        if c == "[":
            return self.arr(depth)
        if c in "\"'\u201c\u2018":
            return Raw('"' + self.string() + '"')
        if c in _STRUCT_END:
            self.fix("missing_value", self.i, "a value was missing; used null")
            return Raw("null")
        return self.word()

    def word(self) -> Raw:
        start = self.i
        m = _RUN.match(self.s, self.i)
        run = m.group(0)
        self.i = m.end()
        if run in ("true", "false", "null"):
            return Raw(run)
        if run in ("True", "False", "None"):
            out = {"True": "true", "False": "false", "None": "null"}[run]
            self.fix("python_literal", start, "%s -> %s" % (run, out))
            return Raw(out)
        if run in ("NaN", "Infinity", "-Infinity", "+Infinity", "undefined"):
            self.fix("non_finite", start, "%s is not valid JSON; used null" % run)
            return Raw("null")
        if _STRICT_NUMBER.match(run):
            return Raw(run)
        m = _LOOSE_NUMBER.match(run)
        if m and (m.group(2) or m.group(4)):
            sign, whole, dot, frac, exp = m.groups()
            out = ("-" if sign == "-" else "") + (whole.lstrip("0") or "0")
            if frac:
                out += "." + frac
            out += exp
            self.fix("number_fixed", start, "%s -> %s" % (_short(run), out))
            return Raw(out)
        body = _esc_body(run)
        self.fix("bare_word", start, "put quotes around %s" % _short(run))
        return Raw('"' + body + '"')

    def string(self, is_key: bool = False) -> str:
        s, n = self.s, self.n
        start = self.i
        opener = s[self.i]
        self.i += 1
        if opener == "'":
            self.fix("single_quotes", start, "single-quoted string")
        elif opener in "\u201c\u2018":
            self.fix("smart_quotes", start, "curly-quoted string")
        parts: list = []
        while True:
            if self.i >= n:
                self.fix("truncated", self.i, "the text ended inside a string; closed it")
                break
            c = s[self.i]
            if c == "\\":
                if self.i + 1 >= n:
                    self.fix("truncated", self.i, "the text ended inside a string; closed it")
                    self.i = n
                    break
                nxt = s[self.i + 1]
                if nxt in _ESCAPES:
                    parts.append("\\" + nxt)
                    self.i += 2
                elif nxt == "u":
                    hex4 = s[self.i + 2:self.i + 6]
                    if len(hex4) == 4 and all(h in _HEX for h in hex4):
                        parts.append("\\u" + hex4)
                        self.i += 6
                    else:
                        self.fix("invalid_escape", self.i, "removed the backslash before u")
                        parts.append("u")
                        self.i += 2
                elif nxt == "'":
                    parts.append("'")
                    self.i += 2
                else:
                    self.fix("invalid_escape", self.i, "removed an invalid backslash")
                    self.i += 1
                continue
            if opener == '"':
                closes = c == '"'
            elif opener == "'":
                closes = c == "'"
            elif opener == "\u201c":
                closes = c in ("\u201d", '"')
            else:
                closes = c in ("\u2019", "'")
            if closes and opener in "\u201c\u2018":
                self.i += 1
                break
            if closes:
                if is_key or self.real_close(self.i + 1):
                    self.i += 1
                    break
                self.fix("unescaped_quote", self.i, "escaped a quote inside a string")
                parts.append('\\"' if c == '"' else c)
                self.i += 1
                continue
            if ord(c) < 0x20:
                self.fix("unescaped_control_char", self.i, "escaped a raw control character")
                parts.append(_escape_char(c))
            elif c == '"':
                parts.append('\\"')
            else:
                parts.append(c)
            self.i += 1
        return "".join(parts)

    def real_close(self, j: int) -> bool:
        s, n = self.s, self.n
        while j < n and s[j] in _WS:
            j += 1
        if j >= n:
            return True
        nxt = s[j]
        if nxt in ",:}]{[":
            return True
        if nxt == "/" and (s.startswith("//", j) or s.startswith("/*", j)):
            return True
        if nxt == '"' and _KEY_AHEAD.match(s, j):
            return True
        return False

    # -- containers ---------------------------------------------------------

    def key(self) -> str:
        c = self.peek()
        if c is not None and c in "\"'\u201c\u2018":
            return self.string(True)
        if c is not None and (c in "{[:"):
            raise _Fail("expected a key but found %s" % c, self.i)
        start = self.i
        m = _IDENT.match(self.s, self.i)
        if m and (m.end() >= self.n or self.s[m.end()] in " \t\r\n\u00a0\ufeff:,}]/"):
            run = m.group(0)
            self.i = m.end()
        else:
            m = _KEY_RUN.match(self.s, self.i)
            run = m.group(0)
            self.i = m.end()
        self.fix("unquoted_key", start, "put quotes around the key %s" % _short(run))
        return _esc_body(run)

    def obj(self, depth: int) -> dict:
        self.i += 1
        result: dict = {}
        while True:
            self.skip()
            c = self.peek()
            if c is None:
                self.fix("truncated", self.i, "the text ended inside an object; closed it")
                break
            if c == "}":
                self.i += 1
                break
            if c == "]":
                self.fix("mismatched_bracket", self.i, "found ] inside an object; closed the object first")
                break
            if c == ",":
                self.fix("extra_comma", self.i, "removed an extra comma")
                self.i += 1
                continue
            key = self.key()
            self.skip()
            c = self.peek()
            if c == ":":
                self.i += 1
            elif c is None or c in _STRUCT_END:
                pass
            else:
                self.fix("missing_colon", self.i, "added a missing colon")
            val = self.value(depth + 1)
            if key in result:
                self.fix("duplicate_key", self.i, "the key \"%s\" appears twice; the last value is kept" % _short(key))
            result[key] = val
            self.skip()
            c = self.peek()
            if c == ",":
                comma = self.i
                self.i += 1
                self.skip()
                if self.peek() == "}":
                    self.fix("trailing_comma", comma, "removed a trailing comma")
            elif c == "}":
                self.i += 1
                break
            elif c == "]":
                self.fix("mismatched_bracket", self.i, "found ] inside an object; closed the object first")
                break
            elif c is None:
                self.fix("truncated", self.i, "the text ended inside an object; closed it")
                break
            else:
                self.fix("missing_comma", self.i, "added a missing comma")
        return result

    def arr(self, depth: int) -> list:
        self.i += 1
        result: list = []
        while True:
            self.skip()
            c = self.peek()
            if c is None:
                self.fix("truncated", self.i, "the text ended inside an array; closed it")
                break
            if c == "]":
                self.i += 1
                break
            if c == "}":
                self.fix("mismatched_bracket", self.i, "found } inside an array; closed the array first")
                break
            if c == ",":
                self.fix("extra_comma", self.i, "removed an extra comma")
                self.i += 1
                continue
            result.append(self.value(depth + 1))
            self.skip()
            c = self.peek()
            if c == ",":
                comma = self.i
                self.i += 1
                self.skip()
                if self.peek() == "]":
                    self.fix("trailing_comma", comma, "removed a trailing comma")
            elif c == "]":
                self.i += 1
                break
            elif c == "}":
                self.fix("mismatched_bracket", self.i, "found } inside an array; closed the array first")
                break
            elif c is None:
                self.fix("truncated", self.i, "the text ended inside an array; closed it")
                break
            else:
                self.fix("missing_comma", self.i, "added a missing comma")
        return result


def _dump(value, indent: Optional[int], level: int = 0) -> str:
    if isinstance(value, Raw):
        return value.text
    if isinstance(value, dict):
        if not value:
            return "{}"
        if indent is None:
            return "{" + ",".join('"%s":%s' % (k, _dump(v, None)) for k, v in value.items()) + "}"
        pad = " " * (indent * (level + 1))
        end = " " * (indent * level)
        body = (",\n").join('%s"%s": %s' % (pad, k, _dump(v, indent, level + 1)) for k, v in value.items())
        return "{\n" + body + "\n" + end + "}"
    if not value:
        return "[]"
    if indent is None:
        return "[" + ",".join(_dump(v, None) for v in value) + "]"
    pad = " " * (indent * (level + 1))
    end = " " * (indent * level)
    body = (",\n").join(pad + _dump(v, indent, level + 1) for v in value)
    return "[\n" + body + "\n" + end + "]"


def repair(text: str, indent: Optional[int] = None) -> Result:
    """Repair `text` and return a Result. `indent` pretty-prints with that many spaces."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if indent is not None and (not isinstance(indent, int) or isinstance(indent, bool) or indent < 0):
        raise ValueError("indent must be a whole number, or None")
    p = _Parser(text)
    try:
        if not _strip(text):
            raise _Fail("the input is empty", 0)
        start, container = _find_start(p)
        p.i = start
        value = p.value(0)
        if not container:
            p.skip()
            if p.fixes or _strip(text[p.i:]):
                raise _Fail("no JSON object or array found", start)
        p.skip()
        rest = text[p.i:]
        if _strip(rest):
            tail = _strip(rest)
            if tail != "```":
                p.fix("trailing_text", p.i, "dropped %d characters after the JSON" % len(tail))
        out = _dump(value, indent)
        return Result(out, p.fixes, True, None)
    except _Fail as exc:
        line = text.count("\n", 0, exc.pos) + 1
        col = exc.pos - (text.rfind("\n", 0, exc.pos) + 1) + 1
        return Result("", p.fixes, False, "%s at line %d, column %d" % (exc.message, line, col))


def _find_start(p: _Parser):
    s = p.s
    fence = _FENCE.search(s)
    if fence:
        for k in range(fence.end(), len(s)):
            if s[k] in "{[":
                before = _strip_odd(s[:fence.start()])
                if before:
                    p.fix("leading_text", 0, "dropped %d characters before the code fence" % len(before))
                p.fix("code_fence", fence.start(), "removed the markdown code fence")
                return k, True
    for k in range(len(s)):
        if s[k] in "{[":
            lead = _strip_odd(s[:k])
            if lead:
                p.fix("leading_text", 0, "dropped %d characters before the JSON" % len(lead))
            elif any(ch in _ODD_WS for ch in s[:k]):
                p.fix("odd_whitespace", 0, "removed a non-JSON space character")
            return k, True
    first = 0
    while first < len(s) and s[first] in _WS:
        first += 1
    return first, False


def loads(text: str):
    """Repair `text` and return the Python value, or raise ValueError if it cannot be repaired."""
    import json

    result = repair(text)
    if not result.ok:
        raise ValueError(result.error)
    return json.loads(result.text)
