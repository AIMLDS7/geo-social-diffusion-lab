# RumourEval stance and geo-social overlap audit

## Scope

This audit reads the official SemEval-2017 Task 8 training/development archive and the local PHEME veracity archive directly from their compressed files. It does not extract either archive. Tweet text, platform IDs, and coordinate values remain in memory and are not written to outputs.

## Archive coverage

- **8 events**, **297 source threads**, and **4,519 unique post JSON records** are present in the RumourEval training/development archive.
- **297 source posts** and **4,222 replies** were parsed.
- Text is present for **100.00%** of post records; timestamps parse for **100.00%**; reply-parent IDs are present for **93.43%**.
- Exact points occur on **155 posts (3.43%)**. Platform place fields occur on **221 (4.89%)**. Self-reported profile location text occurs on **3,326 (73.60%)** and is not treated as a geocode.

## Stance and veracity labels

Task A has **4,519 annotation IDs**; **4,519** match post JSON records in this archive and **0** do not. This distinction matters because a gold label file can refer to a post whose content is unavailable in the archive.

| Stance class | Annotation IDs | Share |
| --- | ---: | ---: |
| Comment | 2,907 | 64.3% |
| Deny | 344 | 7.6% |
| Query | 358 | 7.9% |
| Support | 910 | 20.1% |

Comments are the majority class. A stance prediction benchmark should report macro-F1 and per-class recall, not accuracy alone.

Task B provides **297 source-rumour veracity annotations**, of which **297** match a source post in the archive.

| Veracity class | Annotation IDs | Share |
| --- | ---: | ---: |
| False | 62 | 20.9% |
| True | 137 | 46.1% |
| Unverified | 98 | 33.0% |

## Event composition

| Event | Threads | Posts | Observed stance-labelled posts | Support / deny / query / comment |
| --- | ---: | ---: | ---: | --- |
| charliehebdo | 74 | 1,071 | 1,071 | 239 / 58 / 53 / 721 |
| ebola-essien | 2 | 34 | 34 | 6 / 6 / 1 / 21 |
| ferguson | 46 | 1,084 | 1,084 | 176 / 91 / 99 / 718 |
| germanwings-crash | 25 | 281 | 281 | 69 / 11 / 28 / 173 |
| ottawashooting | 58 | 777 | 777 | 161 / 76 / 63 / 477 |
| prince-toronto | 12 | 103 | 103 | 21 / 7 / 11 / 64 |
| putinmissing | 9 | 62 | 62 | 18 / 6 / 5 / 33 |
| sydneysiege | 71 | 1,107 | 1,107 | 220 / 89 / 98 / 700 |

## Measured relationship to the PHEME archive

The two archives share **4,519 post IDs** out of 4,519 RumourEval post records. Of the stance-labelled post IDs with a RumourEval JSON record, **4,519** also occur in the local PHEME archive. This is direct evidence that the stance data and the PHEME geo-social archive are overlapping material, not independent datasets. A future validation split must group by event and must not treat a cross-archive match as an independent test sample.

Among those 4,519 shared stance-labelled posts, the PHEME archive has exact coordinates on **155 (3.43%)**, platform place fields on **221 (4.89%)**, and profile-location text on **3,326 (73.60%)**. Profile text remains a separate, self-reported field. These rates describe archived metadata, not population location coverage.

## Interpretation

- RumourEval enables claim-related stance analysis; its labels are not political ideology, general agreement, or a full measure of polarisation.
- Sentiment and emotion labels are not supplied by these task files.
- Exact post coordinates are too sparse for a representative population map. Geography should be treated as an observed-data ablation with explicit missingness.
- This is a training/development audit. It does not use the test archive or claim generalisation to current platforms.
- Tweet contents, user handles, IDs, and coordinates are not exported. The archives remain under the ignored `data/raw/` directory.

Sources: [SemEval-2017 Task 8 data page](https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools); [PHEME archive record](https://doi.org/10.6084/m9.figshare.6392078.v1).
