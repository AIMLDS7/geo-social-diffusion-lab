# PHEME empirical audit and diffusion forecast

## Research question

Do source-post content proxies and the first 60 minutes of observed reply activity help forecast final conversation size in a breaking-news event that was not used for training? Does the small amount of exact post-geography add out-of-event predictive information?

## Dataset audit

- **9 events**, **104,582 archived posts**, and **6,425 threads with a usable source timestamp**.
- **32,925 posts** are in threads annotated as rumours; **71,657** are in non-rumour threads.
- Exact post coordinates occur on **2,495/104,582 posts (2.39%)**.
- Platform place labels occur on **4,433 posts (4.24%)**.
- Self-reported profile location text occurs on **74,292 posts (71.04%)**. This field is kept separate and is not geocoded.
- A reply-parent identifier is present on **97,912 posts (93.62%)**.

The coordinate rate is an observability ceiling for point-based spatial analysis, not a population coverage estimate. People who enable geotagging are a selected subset, and their locations do not stand in for all users or all diffusion.

## Event-held-out forecast

The target is `log(1 + final thread posts)`. Each outer fold holds out one whole event. Ridge regularisation is selected only among the remaining events. Root-text proxies, early reply dynamics, and observed geography are ablated on the same thread sample. The baseline predicts the training-sample median target across all training threads.

| Feature set | Macro mean MAE (log1p posts) | Macro mean RMSE | Macro mean Spearman |
| --- | ---: | ---: | ---: |
| Training-sample median | 0.975 | 1.109 | — |
| Root text proxies | 0.922 | 1.048 | 0.087 |
| Early reply dynamics | 0.372 | 0.475 | 0.770 |
| Dynamics + observed geography | 0.373 | 0.476 | 0.766 |

The lowest macro mean MAE in this run was **Early reply dynamics** (0.372). Adding observed geography shifted macro MAE by -0.00025 log-posts; the geography model had lower error in 2/9 held-out events. This is no meaningful average improvement. The result is consistent with the very sparse, selected geotag sample and does not show that geography causes diffusion or that performance transfers to current platforms.

## Per-event archive coverage

| Event | Posts | Threads | Exact coordinate | Place label |
| --- | ---: | ---: | ---: | ---: |
| charliehebdo | 38,268 | 2,079 | 2.39% | 4.84% |
| ebola-essien | 226 | 14 | 3.54% | 4.87% |
| ferguson | 23,403 | 1,143 | 2.63% | 3.47% |
| germanwings-crash | 4,489 | 469 | 2.81% | 5.81% |
| gurlitt | 179 | 138 | 0.56% | 1.12% |
| ottawashooting | 12,284 | 890 | 2.25% | 3.85% |
| prince-toronto | 902 | 233 | 2.44% | 3.10% |
| putinmissing | 835 | 238 | 1.92% | 4.19% |
| sydneysiege | 23,996 | 1,221 | 2.15% | 3.99% |

## Point observability by source-thread annotation

| Annotation group | Threads | Threads with at least one exact point |
| --- | ---: | ---: |
| Non-rumour | 4,023 | 24.29% |
| Rumour · false | 638 | 19.91% |
| Rumour · true | 1,067 | 26.24% |
| Rumour · unverified | 697 | 22.24% |

Point coverage is also selected by thread type. Read the event and annotation-group summaries together; they are descriptive coverage checks, not correction weights.

## Interpretation limits

- PHEME labels source threads as rumour or non-rumour and annotates veracity for rumours. These labels are not ideological stance, agreement, or polarisation labels.
- A reply cascade is an observed conversation tree, not a complete follower network and not proof that one person exposed another to a claim.
- Missing locations are not random. We report coordinate coverage and use point-derived features only where a point was actually observed. Profile location text is not treated as an address or coordinate.
- Tweet contents and identifiers are not written to the generated outputs. The original archive is local-only and remains excluded from version control. The dataset publisher states that annotations are CC-BY while Twitter retains rights to tweet content.
- This project is a transparent research prototype. It does not claim a causal effect, representative spatial distribution, or a measurement of polarisation.

## Reproducibility

See the repository README and `docs/research-design.md` for the data source, evaluation protocol, and citation. The figure and dashboard use event-level aggregates; the dashboard requires an internet connection to load Plotly.js.
