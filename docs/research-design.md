# Research design

## Scope

This portfolio study asks whether observable early conversation signals generalise across breaking-news events, whether sparse point geography adds measurable value, and how claim-level stance annotations overlap with observable geography. It is an empirical methods exercise on historical Twitter archives, not a claim about current-platform behaviour or a measurement of political polarisation.

## Questions and expectations

**RQ1.** How much spatial evidence is available in the PHEME archive, and does exact-coordinate availability vary across events and source-thread annotation groups?

**RQ2.** Can activity observed during the first hour forecast final conversation size in a fully held-out event?

**RQ3.** Does adding observed point-geography features improve out-of-event forecasts over root text proxies and early reply dynamics?

**RQ4.** What share of claim-related stance-labelled posts can be linked to exact coordinates, platform places, or self-reported profile location text in the overlapping PHEME archive?

The directional expectation is that first-hour reply activity will be more useful for predicting final thread size than shallow source-text counts. The geographic increment is an open question: low, uneven geotag coverage may leave little usable signal or may select a systematically different subset of conversations. Neither outcome is interpreted as a causal effect.

## Unit of analysis and labels

The main forecasting unit is one PHEME conversation thread: one source tweet and the replies archived under it. The archive identifies the thread's event and whether its source was annotated as a rumour or non-rumour. Rumour threads also have a thread-level veracity annotation: true, false, or unverified. Non-rumour is not treated as equivalent to verified true. The supplementary RumourEval audit works at post level and adds support/deny/query/comment labels toward a particular rumour.

The target is the final number of archived posts in a thread, transformed as `log(1 + post count)`. Final size describes the archived conversation, not total platform reach, views, exposure, or belief adoption.

## Signal windows and features

The forecast origin is 60 minutes after the source post timestamp.

- **Source text proxies:** character and word counts, URL/hashtag/mention counts, and question/exclamation counts. These are deliberately shallow, interpretable controls; no text is exported.
- **Early reply dynamics:** replies in the first 15 and 60 minutes, unique early authors, early author concentration, delay to the first reply (right-censored at 60 minutes), and reply-tree depth reconstructed only from posts available by the forecast origin.
- **Observed geography:** source-point presence, number of exact points in the first hour, point-bearing reply edges, and median parent-child haversine distance where both ends have exact coordinates. Place labels are counted in the audit but are not converted into centroids. Self-reported profile location text is not geocoded.

Threads missing a location point remain in all model comparisons. Geography features are zero-filled only alongside explicit point-presence/count fields, so the model can distinguish observed zero from unobserved evidence. Only features observed by the 60-minute forecast origin are used: no final-thread count, depth, coordinate, or distance is included. The same timestamp-usable thread sample is used across model families.

## Validation and metrics

Outer evaluation is leave-one-event-out. No thread from the held-out event is used to fit or tune that fold. Ridge regularisation is selected over a fixed grid by event-grouped folds within the outer training events. A training-sample median across training threads is the non-feature baseline. Feature ablations are:

1. training-sample median;
2. source-text proxies;
3. source text plus first-hour reply dynamics;
4. source text, first-hour reply dynamics, and observed geography.

Primary error is mean absolute error on log-transformed final thread size. RMSE and Spearman rank correlation are supplementary. Event-fold results are preserved so average performance does not hide event-to-event variation. With nine events, this remains a small number of independent test groups; the study reports fold variation rather than implying population-level certainty.

## Spatial observability and privacy

The audit reports three fields separately: an exact post point, a platform place label, and self-reported profile location text. These have different semantics and positional precision. The latter is not a geocode. Point coverage is treated as selected and incomplete; no location is imputed from profile text, and no individual coordinate is exported or drawn. The public figure visualises field coverage rather than a map of a sparse sample of people.

Thread-level derived features used for modelling remain in memory. Exported files contain event-level coverage, stance and veracity class counts, archive-overlap counts, and event-fold metrics. Tweet text, tweet IDs, author IDs, coordinates, and per-thread rows are not committed.

## Interpretation limits

- Rumour status and veracity do not measure stance, ideology, or polarisation. RumourEval adds claim-directed stance labels, but those labels do not measure political ideology or broad polarisation.
- All 4,519 stance-labelled RumourEval post IDs in the audited training/development archive occur in the local PHEME archive. These are overlapping records, not independent datasets; event-held-out evaluation is required to avoid leakage.
- Among those shared stance-labelled posts, exact coordinates occur on 155 (3.43%), platform place fields on 221 (4.89%), and profile-location text on 3,326 (73.60%). Profile text is not geocoded, and the sparse point subset cannot support a representative population map.
- Replies show observed conversation relationships, not the complete social graph, and cannot establish who saw or believed a post.
- Sparse exact geotags can be socially and geographically selective; the location ablation cannot represent the spatial diffusion of all posts.
- PHEME consists of nine historical events and Twitter data. A result here should not be presented as a general law or current-platform estimate.
- This design is predictive, not causal. It does not isolate a mechanism by which geography or network structure changes diffusion.

## Why this dataset is a defensible first empirical step

The [PHEME release](https://doi.org/10.6084/m9.figshare.6392078.v1) provides archived conversation trees, timestamps, source-thread rumour labels, and veracity annotations across nine events. The [SemEval RumourEval archive](https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools) supplies claim-related stance labels over overlapping posts. Directly measuring that overlap and its sparse exact-point coverage turns dataset suitability into an empirical result rather than an assumption. Keeping those facts visible demonstrates data auditing, temporal/network feature design, out-of-event validation, and restraint about what sparse geodata can support.

The research framing is informed by the IT:U [GeoSocial AI group](https://it-u.at/en/research/research-groups/geosocial-ai/detail/) and Resch et al.'s [multimodal disaster-management work](https://agile-giss.copernicus.org/articles/5/28/2024/agile-giss-5-28-2024.pdf), which motivates careful treatment of heterogeneous temporal, spatial, and semantic evidence.
