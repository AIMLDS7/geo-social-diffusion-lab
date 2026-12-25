# Local dataset profile: PHEME event summary

This report was computed locally from `event_audit.csv`. It contains aggregate counts and the detected schema mapping only; no post text, identifiers, coordinates, or row samples are exported.

- Rows: **9**
- Event values: **9**
- File size: **1,862 bytes**

## Detected fields and coverage

| Canonical field | Input column | Non-empty / valid rows |
| --- | --- | ---: |
| `post_id` | Not detected | — |
| `user_id` | Not detected | — |
| `event` | event | 100.00% |
| `text` | Not detected | — |
| `timestamp` | Not detected | — |
| `latitude` | Not detected | — |
| `longitude` | Not detected | — |
| `coordinates` | Not detected | — |
| `place` | Not detected | — |
| `profile_location` | Not detected | — |
| `reply_parent` | Not detected | — |
| `retweet_parent` | Not detected | — |
| `quote_parent` | Not detected | — |
| `stance_label` | Not detected | — |
| `emotion_label` | Not detected | — |
| `sentiment_label` | Not detected | — |
| `veracity_label` | Not detected | — |
| `rumour_label` | Not detected | — |

For `latitude` and `longitude`, the table reports non-empty-field coverage. The separate `valid_latlon` rate counts rows whose pair is numeric and within geographic bounds. Label values are intentionally omitted; only distinct-category counts are shown.

Coordinate validation requires explicit separate latitude and longitude columns. A combined coordinate field is reported as present but is not decoded because axis order and precision need an explicit schema.

## Label categories

No label columns were detected.

## Audit notes

- No explicit stance column was detected. This file alone cannot evaluate support, denial, or political polarisation.
- No explicit emotion column was detected. Sentiment polarity, if present, is not an emotion annotation.
- No reply, retweet, or quote-parent column was detected; network diffusion cannot be reconstructed from these fields.
- No direct coordinate or platform-place column was detected. Profile location text is not a substitute for post geolocation.

This is a schema and coverage audit, not a quality certificate. It cannot verify whether a label means stance, veracity, sentiment, or emotion; those definitions must come from the dataset documentation and annotation protocol.
