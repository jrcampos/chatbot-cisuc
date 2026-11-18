# EU Funding & Tenders Portal

One search API (`api.tech.ec.europa.eu/search-api`), three pipelines by call type. Content is
(c) European Union, reuse authorised under Commission Decision 2011/833/EU (CC BY 4.0) with
acknowledgement of the source.

| Source | File | Search type | What |
|---|---|---|---|
| `ft_portal` | `topics.py` | 1 | call topics of every programme: the ones in `config/programmes.yaml` plus a catch-all query for programmes not configured (labelled from the facet endpoint); uses the detail endpoint and the documents |
| `ft_cascade` | `cascade.py` | 8 | cascade-funding calls launched by EU-funded projects; the texts are written by the projects and shown with attribution and the portal link |
| `ft_europeaid` | `external_action.py` | 2 | EU external-action calls for proposals; the texts are the published documents |

- `__init__.py` declares the three sources: licence, attribution, record kind, the topic page used
  as first citable source, and the `frameworkProgramme` id used as programme key.
- `client.py` is the search-API access the pipelines share: request format, paging, facet labels,
  failure isolation, mapping a raw result through the pipeline's field spec, scope filter.
- `transforms.py` holds the transforms the three field specs share; pipeline-specific transforms
  live in the pipeline file.
- `config/`: `fields_topics.yaml`, `fields_cascade.yaml`, `fields_external_action.yaml`, the
  programme catalogue and detail endpoint (`programmes.yaml`), document rules
  (`programme_profiles.yaml`, `document_fields.yaml`, `document_policy.yaml`), `quality_policy.yaml`
  and verification (`verification_policy.yaml`, `verification_verdicts.yaml`).

## Field specs

- `source_url` is canonical: the API path `.../opportunities/data/topicDetails/<ID>`
  (565 records) is rewritten by `ft_topic_url` to the browsable
  `.../opportunities/portal/screen/opportunities/topic-details/<ID>` page.
- `details.description_links` keeps the links of the description HTML as
  `[{text, url}]` next to the cleaned `description` text.
- `details.actions` and `details.links` are structured, not raw JSON strings:
  `actions` is a list of `{types: [{action, grant_type: [{code, description}]}],
  status, submission_procedure, planned_opening_date, deadline_dates}`;
  `links` is a list of `{call_identifier, criterion_code, criterion_description,
  url, mga_code, mga_description, start_date, end_date}` (epoch-millisecond
  dates become ISO UTC). Opaque portal ids are dropped.
- `deadline_date` is the next upcoming cut-off (else the latest); all cut-offs
  are in `details.deadline_dates`.

## Detail endpoint (topics only)

The search payload of a topic can be empty or truncated. `detail.py` fetches the
per-topic detail JSON (URL template and payload root in `config/programmes.yaml`, `detail:`; the F&T portal
wants the lowercase identifier) through the same HTTP cache, and only fills what layer 1 left empty.
