# English–Russian encoder-decoder corpus provenance

## Vendored work

- Resource: `encoder-decoder-en-ru.tsv`
- Contents: 40,000 training, 1,000 validation, and 1,000 test English–Russian sentence pairs, plus one header row
- Columns: `english`, `russian`, `attribution`, `split`
- File size: 6,014,185 bytes
- SHA-256: `ae874fbf2d9b1ab133685571f42e560dca0f69df8a951e8bf66cdca06563deff`
- Selection seed: `20261201`

The corpus is restricted to 2–5 English and 1–6 Russian word/punctuation tokens. Records were normalized to NFC, filtered to the documented English and Russian character sets, and deduplicated by normalized English source before splitting. The first listed translation was retained for each source. The seeded shuffle and sequential split order are fixed in the vendored file. Model runs do not repeat source-corpus selection.

## Acquisition source

The records came from the ManyThings bilingual sentence-pair distribution, which derives them from Tatoeba:

- Index: `https://www.manythings.org/anki/`
- Archive: `https://www.manythings.org/anki/rus-eng.zip`
- Archive date in `_about.txt`: 2026-02-13
- Archive size: 17,447,329 bytes
- Archive SHA-256: `1534e267976f43ae97e966d2ac9dc1e9128fdd0efdf08eceee21cd88ff20682c`
- Retrieval date: 2026-12-01
- Original archive notice: `encoder-decoder-source-about.txt`

The live archive can change. The vendored TSV and its hash define this pipeline's data. Normal runs and CI never download the archive.

## License and attribution

The original records state `CC-BY 2.0 (France)` and include Tatoeba sentence IDs and contributor names. Every attribution field is preserved unchanged in the TSV. The license is:

- Creative Commons Attribution 2.0 France
- License page: `https://creativecommons.org/licenses/by/2.0/fr/`
- Legal code: `https://creativecommons.org/licenses/by/2.0/fr/legalcode`

The source notice requests attribution to `www.manythings.org/anki` and `tatoeba.org`. Reports and redistributed corpus resources must retain that attribution and the per-record contributor fields. The license and original source notices do not place the pipeline's source code under a new license.

## Data-quality limits

ManyThings and Tatoeba warn that the corpus can contain errors and ambiguous translations. This pipeline keeps one reference per source and does not claim professional review or complete translation coverage. An update requires a deliberate provenance revision, a new hash, new attribution review, and a new production run.
