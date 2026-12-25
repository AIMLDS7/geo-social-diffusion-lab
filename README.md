# Geo-social diffusion and stance: observability and forecasting

An empirical research prototype for studying the spread of breaking-news conversations across time and observed reply networks, while measuring how much spatial evidence is actually available.

![Project overview: event-held-out forecast error, field coverage, and RumourEval stance-class balance](outputs/project_overview.png)

## Research question

**Do source-post content proxies and the first 60 minutes of observed reply activity help forecast final conversation size in a breaking-news event held out from training? Does the small amount of exact post geography add predictive information?**

The main benchmark uses public PHEME rumour and non-rumour conversations from nine historical breaking-news events. A linked RumourEval training/development archive adds claim-related stance labels to overlapping posts. Together they support an event-held-out diffusion benchmark and a direct audit of what stance and location evidence are actually available.

The project does **not** measure broad political polarisation or ideology. PHEME labels rumour status and veracity; RumourEval labels replies as support, deny, query, or comment toward a particular claim. Claim-related stance and political ideology are different constructs.

## First empirical result

The audit processed **104,582 posts across 6,425 threads and nine events**. Only **2.39%** of posts had an exact point coordinate, while **93.62%** had a reply-parent identifier. In leave-one-event-out evaluation, macro MAE on `log(1 + final thread posts)` was **0.975** for the training-sample median, **0.922** for source-text proxies, **0.372** after adding first-hour reply dynamics, and **0.373** after adding observed geography.

First-hour reply dynamics sharply reduce held-out error in this benchmark. Adding observed geography does not improve the macro result and has lower error in only 2 of 9 event folds. That is a useful result for this archive: a selected 2.39% point sample provides no meaningful average increment under this design. The [generated report](outputs/research_report.md) includes per-event and annotation-group coverage.

The linked RumourEval training/development archive contains **4,519 labelled posts across eight events**. All 4,519 post IDs occur in the local PHEME archive, so this is overlapping material rather than an independent benchmark. Only **155 (3.43%)** of the shared stance-labelled posts have an exact point in PHEME. See the [stance and geo-social audit](outputs/rumoureval_audit.md) and its [summary figure](outputs/rumoureval_audit.png).

## What this study does

1. Reads the official PHEME archive directly without unpacking tweet JSON files.
2. Separates exact tweet coordinates, platform place labels, and self-reported profile location text. Profile text is never geocoded or treated as a point.
3. Reconstructs conversation threads from the source post and its replies, and derives first-15-minute and first-hour activity, author counts, reply depth, and observed parent-child distances.
4. Predicts final thread size using a training-sample median baseline, root-text proxies, early reply dynamics, and early observed-geography features.
5. Uses nested leave-one-event-out evaluation: each test event is held out completely, and ridge regularisation is selected only among the remaining events.
6. Audits RumourEval's stance-label balance and measures its post-ID overlap with PHEME, including observed location coverage on the shared labelled posts.
7. Exports aggregate evidence, model metrics, a publication-style figure, and an interactive dashboard. Tweet text, platform IDs, handles, and coordinates are not written to outputs.

## Data source and coverage

The analysis uses [PHEME dataset for Rumour Detection and Veracity Classification](https://doi.org/10.6084/m9.figshare.6392078.v1), distributed through Figshare. The release description says it contains rumours and non-rumours from nine events, with source tweets, replies, conversation structure, and rumour veracity annotations.

In the audited archive used for this project, exact coordinates are present on about **2.4%** of posts. That is a field-coverage rate, not a representative sample of where people were or where diffusion occurred. Place labels and profile location text appear more often but have different meanings and precision. This is why the project puts coverage and missingness next to model results and does not draw a misleading population map from a sparse, selected subset.

The PHEME release states that its annotations are CC-BY and that Twitter retains rights to tweet content. The downloaded archive is stored locally under `data/raw/`, which is ignored by Git. It is not redistributed by this repository. Follow the dataset terms and relevant platform rules when obtaining or using the archive.

The [SemEval-2017 Task 8 data page](https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools) provides the RumourEval training/development archive. This archive is also kept under ignored `data/raw/`; the test archive is not used. The PHEME and RumourEval records overlap by post ID, so evaluation must not count cross-archive matches as independent test data.

## Run on Windows

Open PowerShell in the cloned repository folder. Install and run from that folder; running the command from `C:\Windows\System32` cannot find this project.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m geo_social_lab.run --download
.\.venv\Scripts\python.exe -m geo_social_lab.run --archive .\data\raw\PHEME_veracity.tar.bz2 --output-dir outputs
```

The first run downloads the public archive (about 46 MB). If you already downloaded it, skip `--download` or pass its location with `--archive`. The archive is named `.tar.bz2` by its publisher; Python detects its actual compression format automatically.

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m geo_social_lab.run --download
python -m geo_social_lab.run --archive data/raw/PHEME_veracity.tar.bz2 --output-dir outputs
```

## Outputs

| File | Contents |
| --- | --- |
| `outputs/event_audit.csv` | Per-event post, thread, annotation, reply, and location-field coverage counts |
| `outputs/thread_distribution.csv` | Event and annotation-group cascade summaries; no thread identifiers |
| `outputs/model_fold_metrics.csv` | One row per feature family and held-out event |
| `outputs/model_summary.csv` | Macro-averaged event-held-out metrics |
| `outputs/research_overview.png` | Four-panel static research figure |
| `outputs/research_dashboard.html` | Interactive aggregate view of location coverage, event composition, and forecast errors |
| `outputs/research_report.md` | Generated results and interpretation limits |
| `outputs/project_overview.png` | Combined README figure for forecasting, geolocation coverage, and stance labels |
| `outputs/dataset_suitability.md` | Source-backed corpus comparison and research-fit recommendation |
| `outputs/dataset_suitability.csv` | Same comparison as a machine-readable table |
| `outputs/rumoureval_event_audit.csv` | Per-event aggregate stance, interaction, and location coverage |
| `outputs/rumoureval_audit.md` | Label balance, PHEME overlap, and interpretation limits |
| `outputs/rumoureval_audit.png` | Stance-class and matched-location coverage figure |
| `outputs/rumoureval_profile_summary.json` | Aggregate-only summary used to regenerate the dataset catalog |
| `outputs/event_audit_profile.md` | Example local profile of the existing nine-event summary |

The dashboard loads Plotly.js from a CDN and needs an internet connection. The PNG and CSV files work offline.

## Evaluation design

The target is `log(1 + final thread posts)`. Each outer fold withholds one complete event. Models see the source post and the first 60 minutes of replies; they do not see later replies from the held-out threads. Ridge regularisation is selected by event-grouped folds inside the outer training set. Models are compared on the same thread sample, and errors are reported as macro event averages so a large event cannot dominate the summary.

The spatial ablation uses only observed point coordinates and parent-child edges where both posts have points. A missing point is not silently replaced by a profile location. Given sparse geotags, the geography model is an incremental-signal test, not a complete spatial diffusion model.

## Dataset suitability and local audit

This repository includes a source-backed comparison of PHEME, RumourEval 2017, TBCOV, MuMiN, and SoSItalyT4. It compares documented time, geography, interaction structure, labels, and access constraints without collapsing unknown coverage into a misleading score. Read the [dataset suitability guide](docs/dataset-suitability.md) or generate the current catalog from the repository's PHEME event audit:

```powershell
.\.venv\Scripts\python.exe -m geo_social_lab.dataset_audit catalog --output-dir outputs
```

The command writes `outputs/dataset_suitability.md` for people and `outputs/dataset_suitability.csv` for further analysis. If the RumourEval audit has been run, it reuses the aggregate-only `outputs/rumoureval_profile_summary.json` so the measured catalog remains intact. The profiler reads an existing CSV; it does not create one. This concrete example uses the event summary already in the repository:

```powershell
.\.venv\Scripts\python.exe -m geo_social_lab.dataset_audit file .\outputs\event_audit.csv `
  --name "PHEME event summary" `
  --output .\outputs\event_audit_profile.md
```

That file has one row per event, not one row per post. For another corpus, replace `outputs/event_audit.csv` with the path to a CSV that already exists. Automatic column matching is attempted first; use `examples/social-post-schema.json` only after editing its entries to match columns present in your file. The profile reports coverage, valid explicit latitude/longitude pairs, and label category counts. It does not decide whether a dataset's labels or locations are scientifically valid; read the source documentation and annotation protocol before comparing corpora.

## RumourEval stance and PHEME overlap

The official SemEval Task 8 training/development archive provides claim-related stance labels. Download it from the [SemEval data page](https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools) to `data/raw/semeval2017-task8-dataset.tar.bz2`. The PHEME archive must also be present at `data/raw/PHEME_veracity.tar.bz2`. Both files remain local and are ignored by Git.

```powershell
.\.venv\Scripts\python.exe -m geo_social_lab.rumoureval_audit `
  --archive .\data\raw\semeval2017-task8-dataset.tar.bz2 `
  --pheme-archive .\data\raw\PHEME_veracity.tar.bz2 `
  --output-dir outputs
```

This command reads both compressed archives without extracting them, measures the stance-label distribution, event-level coverage, location fields, and direct post-ID overlap, and refreshes the dataset comparison. The measured training/development archive has **4,519 posts across eight events**. All 4,519 labelled post IDs match the local PHEME archive; **155 (3.43%)** have exact coordinates there. The archives therefore provide overlapping material, not independent evaluation datasets. The report and figure contain aggregate counts only; tweet text and IDs are never exported.

When the PHEME model outputs are present, this command also regenerates `outputs/project_overview.png` from the aggregate forecast metrics, location coverage, and stance counts. To rebuild that image alone from committed aggregates, run `python -m geo_social_lab.project_overview --output-dir outputs`.

## Research context

This design takes inspiration from multimodal GeoAI work that treats spatial, temporal, semantic, and emotional evidence as distinct signals that need careful fusion. In Bernd Resch and colleagues' 2024 disaster-management study, multimodal evidence is integrated for decision support. This project explores a related but distinct question: out-of-event forecasting from real conversation trees while auditing the limitations of archived geolocation.

For the full hypotheses, feature definitions, and limitations, see [the research design](docs/research-design.md).

## References

- Kochkina, E., Liakata, M., & Zubiaga, A. (2018). [PHEME dataset for Rumour Detection and Veracity Classification](https://doi.org/10.6084/m9.figshare.6392078.v1). Figshare.
- Gorrell, G. et al. (2019). [SemEval-2017 Task 8: RumourEval](https://aclanthology.org/S19-2147/). *Proceedings of SemEval*.
- Resch, B. et al. (2024). [Multimodal Geo-Information Extraction from Social Media for Supporting Decision-Making in Disaster Management](https://agile-giss.copernicus.org/articles/5/28/2024/agile-giss-5-28-2024.pdf). *AGILE: GIScience Series*, 5, 28.
- IT:U. [GeoSocial AI research group](https://it-u.at/en/research/research-groups/geosocial-ai/detail/) and [position announcement](https://career.it-u.at/en/Job/109644).

## License

Code is MIT licensed. Dataset and tweet-content rights remain with their respective holders; see [LICENSE](LICENSE) and the PHEME dataset record.
