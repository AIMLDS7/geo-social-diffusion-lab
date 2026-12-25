# Dataset suitability for geo-social research

## Purpose

The role's research scope combines spatial, temporal, semantic, affective, and network evidence for social-media analysis. No corpus in this comparison documents all of those signals with equal coverage. This guide helps a researcher choose a dataset for a particular claim and identify the missing evidence before modeling. It is not a leaderboard: dataset size, annotation type, access route, and geography are not interchangeable quantities.

The position description emphasizes multimodal GeoAI, geospatial reasoning, agentic AI, mixed methods, and advanced geospatial/network visualization ([IT:U position](https://career.it-u.at/en/Job/109644)). The [GeoSocial AI group](https://it-u.at/en/research/research-groups/geosocial-ai/detail/) describes work on multimodal machine learning, information fusion, contextual enrichment, and generative AI. This comparison therefore treats each modality and its measurement limits separately.

## Evidence matrix

| Dataset | Best supported use | What is documented | Main suitability gap | Access / practical constraint |
| --- | --- | --- | --- | --- |
| **PHEME veracity archive** | Event-held-out conversation growth and a transparent audit of spatial missingness | This repository's audit: 104,582 posts, 6,425 threads, 9 events; 93.62% have a reply-parent field; 2.39% have exact coordinates. Rumour/non-rumour and rumour veracity annotations are available. | No post-level stance, ideology, or emotion annotation. The exact-coordinate subset is small and should not be read as a representative population map. | [Figshare record](https://doi.org/10.6084/m9.figshare.6392078.v1). The record says annotations are CC-BY; Twitter retains rights to tweet content. |
| **RumourEval 2017** | Stance toward a specific claim, with conversation structure | The task paper reports 297 source tweets and 7,100 discussion tweets across 8 news events. Replies are labeled support, deny, query, or comment; source rumours have true, false, or unverified labels. | The task download page does not establish geolocation coverage. Stance toward a rumour is not a person's ideology or general political position. | Official task archives are linked from the [SemEval data page](https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools). The dataset is small and historical. |
| **TBCOV** | Large-scale temporal, geographic, interaction, and sentiment analysis during COVID-19 | Project documentation lists tweet timestamps, reply/retweet/quote relationships, coordinates or place fields, and sentiment features; its paper reports more than 2 billion tweet records from 218 countries. | Coverage and selection need to be measured for the chosen subset. Sentiment polarity does not supply claim stance or discrete emotion. It covers one crisis domain. | [Project repository](https://github.com/CrisisComputing/TBCOV) and [data descriptor](https://arxiv.org/abs/2110.03664). The base release is largely dehydrated; text access depends on platform API hydration and current permissions. |
| **MuMiN** | Heterogeneous claim and misinformation graphs, including multilingual and optional multimodal extensions | The [dataset site](https://mumin-dataset.github.io/) reports 21.6M tweets, 26,048 threads, 12,914 fact-checked claims, and 41 languages. It represents claim, tweet, user, and relation information as a graph. | Its documented primary labels concern claim veracity/misinformation, not post-level stance or polarization. The overview does not establish useful geolocation coverage. | The [getting-started guide](https://mumin-dataset.github.io/gettingstarted/) describes compilation using a Twitter API bearer token; optional image and timeline data have extra requirements. Check current access before planning a study. |
| **SoSItalyT4** | Small event-level crisis information classification with spatial fields | The [CrisisLex collection page](https://www.crisislex.org/data-collections.html) describes about 5.6K Italian disaster tweets, time and geo-location fields, and damage / no-damage / not-relevant labels. | The collection summary does not document a reply network or stance/emotion labels. Coordinate precision and missingness need direct measurement. | Small, disaster-specific corpus; inspect its release terms and schema before use. |

The catalog generated at `outputs/dataset_suitability.csv` and `outputs/dataset_suitability.md` keeps these dimensions visible and records when a field is undocumented. It avoids a single weighted score because a high score could conceal an absent key modality or an incompatible label definition.

## Measured RumourEval and PHEME overlap

The official RumourEval training/development archive was audited alongside the local PHEME archive. It contains **4,519 post JSON records across eight events**, including 297 source posts and 4,222 replies. All 4,519 Task A stance annotation IDs match post records. Labels are imbalanced: comment 2,907 (64.3%), support 910 (20.1%), query 358 (7.9%), and deny 344 (7.6%). A future stance model should therefore report macro-F1 and per-class recall, not accuracy alone.

All 4,519 RumourEval post IDs occur in the local PHEME archive. This is measured overlap, so the two archives are not independent datasets. Among the shared stance-labelled posts, 155 (3.43%) have exact coordinates in PHEME, 221 (4.89%) have a platform place field, and 3,326 (73.60%) have self-reported profile-location text. Profile text is not a geocode. This gives a direct route to analyze observed stance and PHEME metadata together, while leaving a substantial location-missingness limitation.

These are counts from the training/development archive only. The test archive is not used in the project outputs. The audit writes aggregate event and label summaries, a figure, and an aggregate JSON summary; it does not export tweet text, user handles, IDs, or coordinate values. Reproduce it with the command in the repository README after obtaining the official archive from the [SemEval data page](https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools).

## What this project recommends

Keep PHEME as the reproducible baseline for conversation growth and the observed-geography ablation. Use the measured RumourEval labels as a claim-related stance layer over overlapping PHEME posts. Evaluate by held-out event and do not treat cross-archive matches as an independent test sample. Report the sparse exact-point subset separately from platform places and self-reported profile text.

For an emotion-aware study, none of these five candidates documents a complete, comparable emotion layer. Sentiment polarity is not a replacement for emotion, and a user profile location is not a geocoded post. A suitable extension needs a clearly defined emotion annotation source or a carefully validated model output, with uncertainty and domain shift reported.

## Reusable local CSV profile

The audit streams an existing CSV in chunks. This concrete example uses the repository's event summary; it has one row per event, not one row per post:

```powershell
.\.venv\Scripts\python.exe -m geo_social_lab.dataset_audit file .\outputs\event_audit.csv `
  --name "PHEME event summary" `
  --output .\outputs\event_audit_profile.md
```

The audit streams a CSV in chunks and performs all processing locally. It writes field coverage, valid explicit latitude/longitude-pair coverage, timestamp parseability, the number of event values, label-column category counts, and recommendations about missing core evidence. It does not write row samples, post text, IDs, label values, or coordinates. A combined coordinate column is counted as present but is not decoded: coordinate order and precision must be specified first.

For a different corpus, replace `outputs/event_audit.csv` with the path to a CSV that already exists. The schema file maps canonical field names to exact input column names. Edit it for the release at hand and omit unavailable fields. Automatic alias matching is a convenience, not proof that the detected field has the expected meaning. Review each mapping against the dataset codebook.

The profile is a schema and coverage audit, not a quality certificate. It cannot verify annotation validity, API permissions, sampling bias, or whether location and labels measure the constructs a research question needs. Read each source's documentation and terms before analysis or redistribution.

## References

- [IT:U position: Geo-social Network Analysis](https://career.it-u.at/en/Job/109644)
- [IT:U GeoSocial AI research group](https://it-u.at/en/research/research-groups/geosocial-ai/detail/)
- [PHEME archive record](https://doi.org/10.6084/m9.figshare.6392078.v1)
- [SemEval 2017 Task 8 data and tools](https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools)
- [RumourEval task paper](https://aclanthology.org/S19-2147/)
- [TBCOV project repository](https://github.com/CrisisComputing/TBCOV)
- [TBCOV data descriptor](https://arxiv.org/abs/2110.03664)
- [MuMiN dataset](https://mumin-dataset.github.io/) and [getting started](https://mumin-dataset.github.io/gettingstarted/)
- [CrisisLex data collections](https://www.crisislex.org/data-collections.html)
