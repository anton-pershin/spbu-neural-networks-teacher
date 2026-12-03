"""Corpus integrity and fixed-alphabet BPE checks."""

from hashlib import sha256
from importlib.resources import files

import pytest

from spbunn.encoder_decoder.data import (
    BOS,
    EOS,
    EXPECTED_COLUMNS,
    PAD,
    SPECIAL_TOKENS,
    UNK,
    BPETokenizer,
    CorpusLimits,
    english_words,
    load_packaged_corpus,
    parse_corpus,
    prepare_corpus,
    russian_words,
)
from spbunn.sequence.bpe import WordFrequency, train_bpe
from tests.encoder_decoder_helpers import tiny_sentence_pairs

RESOURCE = "encoder-decoder-en-ru.tsv"
SHA256 = "ae874fbf2d9b1ab133685571f42e560dca0f69df8a951e8bf66cdca06563deff"


def test_packaged_corpus_integrity_and_attribution() -> None:
    resource = files("spbunn.data").joinpath(RESOURCE)
    content = resource.read_bytes()

    assert len(content) == 6_014_185
    assert sha256(content).hexdigest() == SHA256
    pairs = load_packaged_corpus(RESOURCE, SHA256)
    assert len(pairs) == 42_000
    assert tuple(pair.split for pair in pairs[:3]) == ("train",) * 3
    assert pairs[0].english == "Where's the knife?"
    assert sum(pair.split == "train" for pair in pairs) == 40_000
    assert sum(pair.split == "validation" for pair in pairs) == 1_000
    assert sum(pair.split == "test" for pair in pairs) == 1_000
    assert all("CC-BY 2.0 (France)" in pair.attribution for pair in pairs)
    assert all("&" in pair.attribution for pair in pairs)
    sources = [pair.source_words for pair in pairs]
    assert len(set(sources)) == len(sources)
    for name in ("encoder-decoder-PROVENANCE.md", "encoder-decoder-source-about.txt"):
        notice = files("spbunn.data").joinpath(name).read_text(encoding="utf-8")
        assert "tatoeba" in notice.lower()
        assert "manythings" in notice.lower()


def test_fixed_alphabet_encodes_held_out_digit_and_reconstructs_words() -> None:
    tokenizer = BPETokenizer(
        train_bpe((WordFrequency(word="one", frequency=1),), 0),
        "abcdefghijklmnopqrstuvwxyz0123456789.,!?;:'\"()-",
    )

    identifiers = tokenizer.encode_words(("42", "one", "!"))

    assert tokenizer.decode_ids(list(identifiers)) == "42 one !".replace(" !", "!")
    assert tokenizer.decode_ids([BOS, *identifiers, EOS, identifiers[0]]) == "42 one!"
    assert tokenizer.decode_ids([PAD, UNK, EOS]) == "<unk>"
    assert SPECIAL_TOKENS[PAD] == "<pad>"
    assert SPECIAL_TOKENS[BOS] == "<bos>"
    assert SPECIAL_TOKENS[EOS] == "<eos>"
    assert SPECIAL_TOKENS[UNK] == "<unk>"
    with pytest.raises(ValueError, match="Unknown model-token"):
        tokenizer.decode_ids([len(tokenizer.tokens)])


def test_prepare_corpus_fits_merges_only_on_selected_training_words() -> None:
    prepared = prepare_corpus(
        tiny_sentence_pairs(), CorpusLimits(6, 3, 3, bpe_merges=10)
    )

    training_words = {
        word for pair in tiny_sentence_pairs()[:6] for word in pair.target_words
    }
    fitted_words = {
        item.word for item in prepared.target_tokenizer.training.initial_corpus
    }
    assert fitted_words == training_words
    assert "лысый" in training_words
    assert all(
        prepared.target_tokenizer.encode_words(pair.target_words)
        for pair in tiny_sentence_pairs()
    )
    assert all(record.source_ids for record in prepared.training)
    assert all(record.target_ids for record in prepared.validation)


def test_word_tokenization_contract() -> None:
    assert english_words("I didn't see Tom's 42nd file.") == (
        "i",
        "didn't",
        "see",
        "tom's",
        "42",
        "nd",
        "file",
        ".",
    )
    assert russian_words("Кто-то сказал: «нет»") == (
        "кто-то",
        "сказал",
        ":",
        "«",
        "нет",
        "»",
    )


def _valid_tsv() -> str:
    return _tsv(
        ("I am here.", "Я здесь.", "train"),
        ("You are kind.", "Ты добрый.", "validation"),
    )


def _tsv(*rows: tuple[str, str, str], attribution: str | None = None) -> str:
    credit = (
        attribution
        if attribution is not None
        else "CC-BY 2.0 (France) Attribution: tester & example"
    )
    lines = ["\t".join(EXPECTED_COLUMNS)]
    lines.extend(
        "\t".join((english, russian, credit, split)) for english, russian, split in rows
    )
    return "\n".join(lines) + "\n"


def test_parse_corpus_rejects_duplicate_sources_and_bad_counts() -> None:
    text = _tsv(
        ("Same text.", "Первый.", "train"),
        ("Same text.", "Второй.", "validation"),
    )
    with pytest.raises(ValueError, match="Duplicate normalized English source"):
        parse_corpus(text)
    with pytest.raises(ValueError, match="Unexpected corpus split counts"):
        parse_corpus(_valid_tsv(), expected_counts={"train": 2})


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("english\trussian\nA\tB\n", "must have columns"),
        (_tsv(("I am here.", "Я здесь.", "other")), "Invalid corpus split"),
        (
            _tsv(("I am here.", "Я здесь.", "train"), attribution=""),
            "Empty text or attribution",
        ),
        (
            _tsv(("I am here.", "Я здесь.", "train"), attribution="public"),
            "Missing CC-BY",
        ),
        (_tsv(("I am here 🌍.", "Я здесь.", "train")), "Unsupported English character"),
        (_tsv(("Hello", "Я здесь.", "train")), "length outside"),
    ],
)
def test_parse_corpus_rejects_invalid_rows(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_corpus(text)


def test_corpus_resource_and_hash_validation() -> None:
    with pytest.raises(ValueError, match="file name without a path"):
        load_packaged_corpus("../encoder-decoder-en-ru.tsv", SHA256)
    with pytest.raises(ValueError, match="64 lowercase hex"):
        load_packaged_corpus(RESOURCE, "bad")
    with pytest.raises(ValueError, match="Corpus hash mismatch"):
        load_packaged_corpus(RESOURCE, "0" * 64)
