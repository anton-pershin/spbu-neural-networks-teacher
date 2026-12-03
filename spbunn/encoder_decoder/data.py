"""Packaged parallel corpus and fixed-alphabet BPE tokenization."""

import csv
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from io import StringIO
from pathlib import PurePosixPath
from typing import Literal, cast

from spbunn.sequence.bpe import (
    END_OF_WORD,
    BPETraining,
    WordFrequency,
    tokenize_word,
    train_bpe,
)

Split = Literal["train", "validation", "test"]
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
EXPECTED_COLUMNS = ("english", "russian", "attribution", "split")
PACKAGED_SPLIT_COUNTS = {"train": 40_000, "validation": 1_000, "test": 1_000}
ENGLISH_CHARACTERS = "abcdefghijklmnopqrstuvwxyz0123456789.,!?;:'\"()-"
RUSSIAN_CHARACTERS = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя0123456789.,!?;:'\"()-"
_ENGLISH_ALLOWED = re.compile(r"^[A-Za-z0-9.,!?;:'\"()\- ]+$")
_RUSSIAN_ALLOWED = re.compile(r"^[А-Яа-яЁё0-9.,!?;:'\"()\- ]+$")
_ENGLISH_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[^\w\s]")
_RUSSIAN_WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)*|\d+|[^\w\s]")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,!?;:])")


@dataclass(frozen=True)
class SentencePair:
    """One attributed raw parallel sentence and its normalized words."""

    english: str
    russian: str
    attribution: str
    split: Split
    source_words: tuple[str, ...]
    target_words: tuple[str, ...]


@dataclass(frozen=True)
class EncodedSentencePair:
    """One raw pair and its BPE token identifiers."""

    raw: SentencePair
    source_ids: tuple[int, ...]
    target_ids: tuple[int, ...]


@dataclass(frozen=True)
class CorpusLimits:
    """Selected row counts and BPE merge count per language."""

    training_pairs: int
    validation_pairs: int
    test_pairs: int
    bpe_merges: int


class BPETokenizer:
    """Apply trained M5 merges with a fixed, data-independent base alphabet."""

    def __init__(self, training: BPETraining, alphabet: str) -> None:
        self.training = training
        initial_count = len(training.initial_vocabulary)
        self.initial_vocabulary = tuple(
            sorted(
                set(training.initial_vocabulary).union(alphabet),
                key=lambda token: (token == END_OF_WORD, token),
            )
        )
        self.tokens = (
            SPECIAL_TOKENS
            + self.initial_vocabulary
            + training.final_vocabulary[initial_count:]
        )
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("The BPE model vocabulary contains duplicate tokens")
        self.ids = {token: index for index, token in enumerate(self.tokens)}
        self._cache: dict[str, tuple[str, ...]] = {}

    def encode_words(self, words: tuple[str, ...]) -> tuple[int, ...]:
        """Encode normalized words without whole-word unknown-token fallback."""
        result: list[int] = []
        for word in words:
            if word not in self._cache:
                self._cache[word] = tokenize_word(
                    word, self.initial_vocabulary, self.training.steps
                )
            result.extend(self.ids[token] for token in self._cache[word])
        return tuple(result)

    def decode_ids(self, identifiers: tuple[int, ...] | list[int]) -> str:
        """Reconstruct text and terminate at the first EOS identifier."""
        tokens = []
        for identifier in identifiers:
            if identifier == EOS:
                break
            if identifier in (PAD, BOS):
                continue
            if not 0 <= identifier < len(self.tokens):
                raise ValueError(f"Unknown model-token identifier: {identifier}")
            tokens.append(self.tokens[identifier])
        text = "".join(tokens).replace(END_OF_WORD, " ").strip()
        return display_text(text)


def display_text(text: str) -> str:
    """Remove BPE separator spaces around punctuation for human display."""
    return (
        _SPACE_BEFORE_PUNCTUATION.sub(r"\1", text).replace("( ", "(").replace(" )", ")")
    )


def english_words(text: str) -> tuple[str, ...]:
    """Tokenize the approved lowercase English word/punctuation contract."""
    return tuple(_ENGLISH_WORD.findall(text.lower()))


def russian_words(text: str) -> tuple[str, ...]:
    """Tokenize the approved lowercase Russian word/punctuation contract."""
    return tuple(_RUSSIAN_WORD.findall(text.lower()))


@dataclass(frozen=True)
class PreparedCorpus:
    """Selected encoded splits and their fitted tokenizers."""

    training: tuple[EncodedSentencePair, ...]
    validation: tuple[EncodedSentencePair, ...]
    test: tuple[EncodedSentencePair, ...]
    source_tokenizer: BPETokenizer
    target_tokenizer: BPETokenizer
    source_sha256: str


def load_packaged_corpus(
    resource: str, expected_sha256: str
) -> tuple[SentencePair, ...]:
    """Read, hash-check, and validate one packaged TSV without network access."""
    if not resource or PurePosixPath(resource).name != resource:
        raise ValueError("The corpus resource must be a file name without a path")
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("The corpus SHA-256 must contain 64 lowercase hex digits")
    corpus_bytes = files("spbunn.data").joinpath(resource).read_bytes()
    actual_sha256 = sha256(corpus_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Corpus hash mismatch for {resource!r}: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )
    return parse_corpus(
        corpus_bytes.decode("utf-8"), expected_counts=PACKAGED_SPLIT_COUNTS
    )


def parse_corpus(
    text: str, *, expected_counts: dict[str, int] | None = None
) -> tuple[SentencePair, ...]:
    """Parse and validate attributed sentence pairs from TSV content."""
    reader = csv.DictReader(StringIO(text, newline=""), delimiter="\t")
    if tuple(reader.fieldnames or ()) != EXPECTED_COLUMNS:
        raise ValueError(f"The corpus must have columns {EXPECTED_COLUMNS}")
    pairs: list[SentencePair] = []
    seen_sources: dict[tuple[str, ...], Split] = {}
    for line_number, row in enumerate(reader, start=2):
        if None in row or any(row[column] is None for column in EXPECTED_COLUMNS):
            raise ValueError(f"Incomplete corpus row {line_number}")
        split_value = row["split"]
        if split_value not in ("train", "validation", "test"):
            raise ValueError(
                f"Invalid corpus split at row {line_number}: {split_value!r}"
            )
        split = cast(Split, split_value)
        english = unicodedata.normalize("NFC", row["english"])
        russian = unicodedata.normalize("NFC", row["russian"])
        attribution = row["attribution"].strip()
        if not english or not russian or not attribution:
            raise ValueError(f"Empty text or attribution at corpus row {line_number}")
        if "CC-BY 2.0 (France)" not in attribution:
            raise ValueError(f"Missing CC-BY attribution at corpus row {line_number}")
        source_words = _validated_words(english, "English", line_number)
        target_words = _validated_words(russian, "Russian", line_number)
        if not 2 <= len(source_words) <= 5 or not 1 <= len(target_words) <= 6:
            raise ValueError(
                f"Sentence length outside the approved contract at row {line_number}"
            )
        if source_words in seen_sources:
            raise ValueError(
                f"Duplicate normalized English source at row {line_number}"
            )
        seen_sources[source_words] = split
        pairs.append(
            SentencePair(
                english=english,
                russian=russian,
                attribution=attribution,
                split=split,
                source_words=source_words,
                target_words=target_words,
            )
        )
    if not pairs:
        raise ValueError("The corpus must not be empty")
    if expected_counts is not None:
        actual = Counter(pair.split for pair in pairs)
        if dict(actual) != expected_counts:
            raise ValueError(
                f"Unexpected corpus split counts: expected {expected_counts}, "
                f"got {dict(actual)}"
            )
    _validate_split_sources(tuple(pairs))
    return tuple(pairs)


def prepare_corpus(
    pairs: tuple[SentencePair, ...],
    limits: CorpusLimits,
    *,
    source_sha256: str = "in-memory",
) -> PreparedCorpus:
    """Select rows and fit source/target BPE only on selected training text."""
    for name, value in (
        ("training", limits.training_pairs),
        ("validation", limits.validation_pairs),
        ("test", limits.test_pairs),
    ):
        if value <= 0:
            raise ValueError(f"The {name} pair count must be positive")
    if limits.bpe_merges < 0:
        raise ValueError("The BPE merge count must be non-negative")
    selected = {
        split: tuple(pair for pair in pairs if pair.split == split)[
            : _limit_for_split(limits, split)
        ]
        for split in ("train", "validation", "test")
    }
    for split, records in selected.items():
        expected = _limit_for_split(limits, cast(Split, split))
        if len(records) != expected:
            raise ValueError(f"The corpus has insufficient {split} rows")
    training = selected["train"]
    source_tokenizer = _fit_tokenizer(training, limits.bpe_merges, source=True)
    target_tokenizer = _fit_tokenizer(training, limits.bpe_merges, source=False)
    encoded = {
        split: tuple(
            _encode_pair(pair, source_tokenizer, target_tokenizer) for pair in records
        )
        for split, records in selected.items()
    }
    return PreparedCorpus(
        training=encoded["train"],
        validation=encoded["validation"],
        test=encoded["test"],
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
        source_sha256=source_sha256,
    )


def _fit_tokenizer(
    training: tuple[SentencePair, ...], merges: int, *, source: bool
) -> BPETokenizer:
    words = (pair.source_words if source else pair.target_words for pair in training)
    counts = Counter(word for sentence in words for word in sentence)
    word_frequencies = tuple(
        WordFrequency(word=word, frequency=counts[word]) for word in sorted(counts)
    )
    alphabet = ENGLISH_CHARACTERS if source else RUSSIAN_CHARACTERS
    return BPETokenizer(train_bpe(word_frequencies, merges), alphabet)


def _encode_pair(
    pair: SentencePair, source_tokenizer: BPETokenizer, target_tokenizer: BPETokenizer
) -> EncodedSentencePair:
    return EncodedSentencePair(
        raw=pair,
        source_ids=source_tokenizer.encode_words(pair.source_words),
        target_ids=target_tokenizer.encode_words(pair.target_words),
    )


def _validated_words(text: str, language: str, line_number: int) -> tuple[str, ...]:
    allowed = _ENGLISH_ALLOWED if language == "English" else _RUSSIAN_ALLOWED
    if allowed.fullmatch(text) is None:
        raise ValueError(
            f"Unsupported {language} character at corpus row {line_number}"
        )
    return english_words(text) if language == "English" else russian_words(text)


def _validate_split_sources(pairs: tuple[SentencePair, ...]) -> None:
    sources: dict[tuple[str, ...], Split] = {}
    for pair in pairs:
        previous = sources.setdefault(pair.source_words, pair.split)
        if previous != pair.split:
            raise ValueError("A normalized English source occurs in multiple splits")


def _limit_for_split(limits: CorpusLimits, split: Split) -> int:
    if split == "train":
        return limits.training_pairs
    if split == "validation":
        return limits.validation_pairs
    return limits.test_pairs
