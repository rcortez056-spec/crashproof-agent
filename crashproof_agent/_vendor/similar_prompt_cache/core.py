"""Reuse an answer when a new prompt is nearly the same as one already answered.

Similarity is plain text overlap (cosine over word and word-pair counts), not embeddings, so
"cancel my order" and "stop my purchase" do NOT match. What it does well is the opposite job:
refusing a near match that would be wrong. Numbers, quoted text and negations must be identical
or the cache says no, however similar the rest looks. The same goes for content words: filler such
as "please", "can you" or "how do I" may differ, but "France" versus "Spain" may not.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_NUMBER = re.compile(r"\d[\d.,:/-]*\d|\d")
_QUOTED = re.compile(r"\"([^\"]+)\"|`([^`]+)`")
_NEGATIONS = {"not", "no", "never", "without", "cannot", "dont", "doesnt", "isnt", "wont", "cant",
              "shouldnt", "wouldnt", "arent", "wasnt", "werent", "didnt", "nothing", "none"}


# Words that can be added or dropped without changing what is being asked. Everything else is a
# content word, and two prompts must use exactly the same content words to match.
_FILLER = set("""a an the this that these those it its is are was were be been am do does did can could would
will shall should may might please kindly just me my mine i you your yours we us our he she they them
how what whats when where which who whom why to of for on in at by with about so then also again""".split())


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def tokens(text: str) -> list[str]:
    return _WORD.findall(_norm(text).replace("\u2019", "'"))


def features(text: str) -> Counter:
    """Word and word-pair counts for a prompt."""
    words = tokens(text)
    feats: Counter = Counter(words)
    feats.update(a + " " + b for a, b in zip(words, words[1:]))
    return feats


def must_match(text: str) -> tuple:
    """What two prompts must share exactly: numbers, quoted text, negation words and content words."""
    low = _norm(text).replace("\u2019", "'")
    numbers = tuple(sorted(set(_NUMBER.findall(low))))
    quoted = tuple(sorted({(a or b).strip() for a, b in _QUOTED.findall(low)}))
    negs = tuple(sorted({w.replace("'", "") for w in _WORD.findall(low)
                         if w.replace("'", "") in _NEGATIONS or w.endswith("n't")}))
    content = tuple(sorted({w.replace("'", "") for w in _WORD.findall(_QUOTED.sub(" ", low))}
                           - _FILLER - _NEGATIONS))
    return numbers, quoted, negs, content


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(count * b.get(key, 0) for key, count in a.items())
    if not dot:
        return 0.0
    return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())))


def compare(a: str, b: str) -> tuple[float, bool]:
    """(similarity from 0 to 1, whether the must-match parts agree)."""
    if _norm(a) == _norm(b):
        return 1.0, True
    return round(cosine(features(a), features(b)), 6), must_match(a) == must_match(b)


@dataclass(frozen=True)
class Hit:
    response: Any
    score: float
    prompt: str  # the earlier prompt that matched
    exact: bool


@dataclass
class _Entry:
    prompt: str
    response: Any
    namespace: str
    created: float
    feats: Counter
    guard: tuple
    norm: str


class SimilarCache:
    """An in-memory cache, optionally saved to a JSONL file.

    threshold    lowest similarity that counts as a hit (0 to 1)
    ttl          seconds an entry stays valid, or None for forever
    max_entries  the least recently used entry is dropped past this
    path         JSONL file to load from and append to, or None
    namespace    pass one per model or system prompt: entries never match across namespaces

    A lookup compares against every entry in the namespace, so cost grows with max_entries.
    """

    def __init__(self, threshold: float = 0.7, ttl: Optional[float] = None, max_entries: int = 1000,
                 path=None, clock: Callable[[], float] = time.time):
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not 0 < threshold <= 1:
            raise ValueError("threshold must be a number above 0 and at most 1")
        if ttl is not None and (not isinstance(ttl, (int, float)) or isinstance(ttl, bool) or ttl <= 0):
            raise ValueError("ttl must be a positive number of seconds, or None")
        if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries < 1:
            raise ValueError("max_entries must be a whole number of at least 1")
        self.threshold = float(threshold)
        self.ttl = ttl
        self.max_entries = max_entries
        self.path = Path(path) if path is not None else None
        self._clock = clock
        self._entries: "OrderedDict[int, _Entry]" = OrderedDict()
        self._next_id = 0
        self._lock = threading.RLock()
        self.stats = {"hits": 0, "exact_hits": 0, "misses": 0, "guard_blocked": 0, "puts": 0, "evictions": 0}
        if self.path is not None and self.path.exists():
            self._load()

    # -- storage ------------------------------------------------------------

    def _load(self) -> None:
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                self._add(str(row["prompt"]), row["response"], str(row.get("namespace", "")), float(row["created"]))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{self.path}: line {number} is not a saved entry ({exc})") from None

    def _add(self, prompt: str, response: Any, namespace: str, created: float) -> None:
        for key, old in list(self._entries.items()):
            if old.namespace == namespace and old.norm == _norm(prompt):
                del self._entries[key]  # a newer answer to the same prompt replaces it
        self._entries[self._next_id] = _Entry(prompt, response, namespace, created,
                                              features(prompt), must_match(prompt), _norm(prompt))
        self._next_id += 1
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self.stats["evictions"] += 1

    def _expired(self, entry: _Entry, now: float) -> bool:
        return self.ttl is not None and now - entry.created > self.ttl

    def _purge(self, now: float) -> None:
        for key in [k for k, e in self._entries.items() if self._expired(e, now)]:
            del self._entries[key]

    # -- use ----------------------------------------------------------------

    def put(self, prompt: str, response: Any, namespace: str = "") -> None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty text")
        now = self._clock()
        with self._lock:
            self._add(prompt, response, namespace, now)
            self.stats["puts"] += 1
            if self.path is not None:
                row = {"prompt": prompt, "response": response, "namespace": namespace, "created": now}
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def get(self, prompt: str, namespace: str = "") -> Optional[Hit]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty text")
        now = self._clock()
        norm, feats, guard = _norm(prompt), features(prompt), must_match(prompt)
        with self._lock:
            self._purge(now)
            best_key, best_score, blocked = None, 0.0, False
            for key, entry in self._entries.items():
                if entry.namespace != namespace:
                    continue
                if entry.norm == norm:
                    best_key, best_score, blocked = key, 1.0, False
                    break
                score = cosine(feats, entry.feats)
                if score < self.threshold:
                    continue
                if entry.guard != guard:
                    blocked = True
                    continue
                if score > best_score:
                    best_key, best_score = key, score
            if best_key is None:
                self.stats["misses"] += 1
                if blocked:
                    self.stats["guard_blocked"] += 1
                return None
            entry = self._entries[best_key]
            self._entries.move_to_end(best_key)
            exact = entry.norm == norm
            self.stats["hits"] += 1
            self.stats["exact_hits"] += int(exact)
            return Hit(entry.response, round(best_score, 6), entry.prompt, exact)

    def get_or_call(self, prompt: str, call: Callable[[str], Any], namespace: str = ""):
        """Return (response, hit). hit is None when `call` had to run."""
        hit = self.get(prompt, namespace)
        if hit is not None:
            return hit.response, hit
        response = call(prompt)
        self.put(prompt, response, namespace)
        return response, None

    def wrap(self, call: Callable[[str], Any], namespace: str = "") -> Callable[[str], Any]:
        """Wrap a function that takes a prompt and returns an answer."""
        def cached(prompt: str):
            return self.get_or_call(prompt, call, namespace)[0]
        return cached

    def __len__(self) -> int:
        with self._lock:
            self._purge(self._clock())
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
