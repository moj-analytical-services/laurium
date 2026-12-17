# Feature Specification: Human Labelling Interface

**Feature Branch**: `firebreak-288-spec-kit`

**Created**: 2026-12-17

**Status**: Draft

**Input**: User description: "github issue #288 — Create a general labelling app/interface (for
human labelling of data). A general solution for a labelling app/interface which allows
non-technical users to view raw data and classify it according to the input schema used by
Laurium. Datasets may be simple binary classifications or multi-field classifications. Data must
be surfaced securely to the right users. There will be multiple labellers who mostly label
non-overlapping subsets, with a configurable proportion (e.g. 0.1 = 10%) labelled by every
labeller so inter-rater reliability can be tested."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Label a dataset against a Laurium schema (Priority: P1)

A non-technical labeller opens a labelling session that has been prepared for them. For each
record they see the raw text and one input per schema field, restricted to that field's allowed
values and accompanied by the field's description. They pick a value for every field, move on
to the next record, and can stop and resume later without losing work. When finished, their
labels are available as a table with one row per record: the original text plus one column per
schema field.

**Why this priority**: This is the core value of the issue. Without it there is no human
labelling capability at all, and a single labeller working alone is already useful for building
evaluation sets to compare against LLM output.

**Independent Test**: Prepare a session from the single-field sentiment schema
(`ai_label`: 0 or 1) and three example texts; a tester labels all three and the exported table
matches the expected `text` / `human_label` output from the issue.

**Acceptance Scenarios**:

1. **Given** a schema with one field whose allowed values are `0` and `1` and a description,
   **When** a labeller opens a record, **Then** they see the record's text, the field
   description, and can choose only `0` or `1`.
2. **Given** a schema with four fields (sentiment, urgency, department, action_required),
   **When** a labeller opens a record, **Then** they see one input per field, each limited to
   that field's allowed values, and the record cannot be marked complete until every field has
   a value.
3. **Given** a labeller has labelled some records and closes the session, **When** they reopen
   it, **Then** previously saved labels are present and they continue from the first unlabelled
   record.
4. **Given** a labeller has labelled every assigned record, **When** results are exported,
   **Then** the output contains each record's identifier, text, and one column per schema field
   with the chosen values in their original types (e.g. integers stay integers).
5. **Given** a labeller has saved a label, **When** they return to that record, **Then** they
   can change it, and the latest value is the one exported.

---

### User Story 2 - Distribute work across multiple labellers with controlled overlap (Priority: P2)

A labelling coordinator (a technical user, e.g. an analyst using Laurium) takes a dataset and a
schema, lists the labellers, and sets an overlap proportion. The dataset is split so that each
labeller receives a mostly distinct subset, and the requested proportion of records is assigned
to every labeller. Each labeller only sees the records assigned to them. The coordinator can
see progress per labeller and gather all labels back into one combined result that records who
labelled what.

**Why this priority**: The issue expects multiple labellers working in parallel; this is what
makes labelling large datasets practical. It depends on Story 1's labelling experience.

**Independent Test**: With 100 records, 3 labellers and overlap 0.1, verify that exactly 10
records are assigned to all 3 labellers, the remaining 90 are each assigned to exactly one
labeller with per-labeller counts differing by at most 1, and the combined output has one row
per (record, labeller) pair labelled.

**Acceptance Scenarios**:

1. **Given** N records, L labellers and overlap proportion p, **When** the coordinator creates
   assignments, **Then** round(p × N) records are assigned to every labeller and every other
   record is assigned to exactly one labeller, balanced so per-labeller totals differ by at
   most one.
2. **Given** the same inputs and the same seed, **When** assignments are created twice,
   **Then** the assignments are identical.
3. **Given** overlap proportion 0, **When** assignments are created, **Then** no record is
   assigned to more than one labeller; **Given** overlap 1, **Then** every record is assigned
   to every labeller.
4. **Given** labellers are working, **When** the coordinator checks progress, **Then** they
   see, per labeller, the number of records assigned and the number completed.
5. **Given** labelling is finished (fully or partially), **When** the coordinator combines
   results, **Then** they receive one table containing record identifier, text, labeller
   identifier, and one column per schema field, with unlabelled assignments clearly
   distinguishable from labelled ones.
6. **Given** a labeller is identified as labeller A, **When** they open their session,
   **Then** they cannot see or change records or labels belonging only to other labellers.

---

### User Story 3 - Measure inter-rater reliability on the overlap subset (Priority: P3)

After labelling, the coordinator wants to know how consistently the labellers agree. Using the
records labelled by every labeller, they get agreement statistics for each schema field so they
can judge whether the schema and guidance are clear enough and whether human labels can be
trusted as a reference set.

**Why this priority**: This is the stated reason for the overlap feature, but it is only useful
once Stories 1 and 2 exist, and a coordinator could compute it manually from the combined
output in the meantime.

**Independent Test**: Provide a combined result where two labellers agree on 9 of 10 overlap
records for a field; verify the reported percentage agreement is 90% and a chance-corrected
agreement statistic is reported alongside it.

**Acceptance Scenarios**:

1. **Given** combined results with an overlap subset labelled by two or more labellers,
   **When** the coordinator requests agreement statistics, **Then** for every schema field they
   receive percentage agreement and a chance-corrected agreement statistic, plus the number of
   records it was computed on.
2. **Given** some overlap records are not yet labelled by every labeller, **When** agreement
   is computed, **Then** only records labelled by at least two labellers are included and the
   count used is reported.
3. **Given** overlap proportion 0 or fewer than two labellers, **When** agreement is
   requested, **Then** the coordinator gets a clear message that agreement cannot be computed.

---

### Edge Cases

- A schema field whose type is not a fixed set of allowed values (e.g. free text or an
  unconstrained number): the labeller gets a free-entry input validated against the field's
  type.
- The overlap proportion would assign a fractional number of records: it is rounded to the
  nearest whole record; values outside 0–1 are rejected with a clear message.
- More labellers than non-overlap records: some labellers receive only overlap records; the
  coordinator is told this before assignments are finalised.
- A record's text is empty or missing: it is still shown, and the labeller can flag it as
  unlabellable instead of choosing values.
- Very long texts: the full text remains readable (scrollable) without truncation.
- The input dataset has no stable record identifier: one is generated so labels can always be
  joined back to the source record.
- The same labeller opens their session in two places at once: the latest saved label for a
  record wins, and no labels from other records are lost.
- Several labellers save at the same moment to the shared project: every save is kept and
  none overwrites another labeller's labels.
- A labeller lacks permission to the project's shared location: they see a clear message
  telling them to request access from the coordinator, and no data is shown.
- A labeller does not recognise a value as applicable: they can flag the record (e.g.
  "unsure / skip") with an optional comment rather than being forced to guess.
- The schema changes after labelling starts: existing labels are not silently reinterpreted;
  the coordinator must start a new labelling round.

## Requirements *(mandatory)*

### Functional Requirements

**Schema and data input**

- **FR-001**: The system MUST accept the same schema format Laurium uses for extraction (field
  names mapped to types, typically sets of allowed values) together with optional per-field
  descriptions.
- **FR-002**: The system MUST accept a tabular dataset with a designated text column and an
  optional record identifier column, generating identifiers when none is supplied.
- **FR-003**: The system MUST reject a schema or dataset that cannot be used (e.g. missing text
  column, empty schema, invalid overlap value) with a message explaining what to fix.

**Labelling experience**

- **FR-004**: Labellers MUST be able to view each assigned record's full text and, for every
  schema field, its name, description and allowed values.
- **FR-005**: For fields with a fixed set of allowed values, labellers MUST only be able to
  select one of those values; for other fields, entries MUST be validated against the field's
  type.
- **FR-006**: The system MUST NOT pre-fill or display any model-generated labels to labellers
  by default, so human labels are independent of LLM output.
- **FR-007**: Labellers MUST be able to move forwards and backwards between their records, see
  how many they have completed out of their total, and jump to the next unlabelled record.
- **FR-008**: Labels MUST be saved as each record is completed so that closing or losing the
  session loses at most the record currently being edited.
- **FR-009**: Labellers MUST be able to edit previously saved labels for their own records.
- **FR-010**: Labellers MUST be able to flag a record as unlabellable or unsure, with an
  optional free-text comment, instead of supplying values.
- **FR-011**: The labelling interface MUST be usable by people without programming knowledge:
  no code, command line, or configuration editing is required to label.

**Assignment and coordination**

- **FR-012**: Coordinators MUST be able to specify a list of labellers and an overlap
  proportion between 0 and 1 inclusive.
- **FR-013**: The system MUST assign round(p × N) records to every labeller and distribute the
  remaining records so each is assigned to exactly one labeller, balancing counts to within one
  record.
- **FR-014**: Assignment MUST be reproducible given the same dataset, labellers, proportion and
  seed.
- **FR-015**: The system MUST record, for each label, the record identifier, labeller
  identifier, field values, flag/comment if any, and the time it was last saved.
- **FR-016**: Coordinators MUST be able to see per-labeller progress (assigned vs completed).
- **FR-017**: Coordinators MUST be able to export combined results as a single table, with one
  row per (record, labeller) pair, in a form that can be loaded back into the same tabular
  tools Laurium already uses for its extraction outputs.
- **FR-018**: Coordinators MUST be able to export a single-label-per-record table (for
  non-overlap records, the one label; for overlap records, a clearly marked consensus or a
  marker that labellers disagreed).

**Reliability**

- **FR-019**: The system MUST compute, per schema field, percentage agreement and a
  chance-corrected agreement statistic appropriate for the number of labellers, over records
  labelled by at least two labellers, and report the number of records used.

**Security and privacy**

- **FR-020**: Each labeller MUST only be able to see the records assigned to them, and MUST NOT
  be able to view other labellers' labels.
- **FR-021**: The labelling interface MUST run within the organisation's existing secure
  analytical environment, and access to datasets and labels MUST be restricted to the
  coordinator and their assigned labellers using that environment's existing access
  permissions on the project's storage location. The feature MUST NOT introduce its own
  separate sign-in system in this version.
- **FR-022**: Each labelling project MUST be held in one shared, centrally stored location
  that serves as the single source of truth: labellers read their assignments from it and
  their labels are saved back to it, so the coordinator sees progress and results without a
  manual merge step.
- **FR-023**: Saves from different labellers working at the same time MUST NOT overwrite or
  lose each other's labels.
- **FR-024**: The feature MUST NOT require sending any record text to an external service in
  order to label it, and MUST NOT write record text or labels anywhere other than locations
  the coordinator has chosen.

### Key Entities

- **Labelling Schema**: The set of fields to label, each with a name, a type or allowed values,
  and an optional description. Identical in form to the schema used for LLM extraction.
- **Record**: One item of raw data to be labelled; has a stable identifier and text (and may
  carry other source columns that are passed through but not labelled).
- **Labeller**: A person who labels records; has an identifier and a set of assigned records.
- **Coordinator**: The person who prepares a labelling project, assigns labellers, monitors
  progress and collects results.
- **Labelling Project**: A dataset, schema, list of labellers, overlap proportion, seed and the
  resulting assignments; the unit a coordinator creates and manages.
- **Assignment**: The link between a record and a labeller; records in the overlap subset have
  one assignment per labeller.
- **Label**: A labeller's response for one record: a value per schema field, or a flag with an
  optional comment, plus the time last saved.
- **Agreement Report**: Per-field agreement statistics computed on the overlap subset, with the
  number of records and labellers included.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A non-technical labeller, with no prior training beyond a one-page guide, can
  label their first record within 5 minutes of receiving access.
- **SC-002**: For a four-field schema like the customer-feedback example, an experienced
  labeller can label a typical short record in under 30 seconds, excluding reading time.
- **SC-003**: 100% of exported labels conform to the schema (no value outside a field's allowed
  set) and every label can be joined back to its source record.
- **SC-004**: For any dataset, labeller list and overlap proportion, the realised overlap
  subset size equals round(p × N) and per-labeller workloads differ by at most one record.
- **SC-005**: A coordinator can go from a dataset and schema to assignments ready for
  labellers in under 15 minutes, and from finished labelling to a combined table and agreement
  report in under 5 minutes.
- **SC-006**: Closing a labelling session unexpectedly loses no more than the one record
  currently being edited.
- **SC-007**: In access testing, 0 attempts by a labeller to view records not assigned to them,
  or other labellers' labels, succeed.
- **SC-008**: In user testing with at least three non-technical labellers, at least 80% rate
  the interface as easy to use and all complete their assigned records without assistance.

## Assumptions

- **Users**: Labellers are non-technical staff (e.g. subject-matter experts); coordinators are
  analysts comfortable using Laurium from Python or notebooks.
- **Schema scope**: The primary case is fields with a fixed set of allowed values, as in both
  issue examples. Each field takes a single value per record; multi-select fields (several
  values for one field on one record) are out of scope for this version.
- **Data scope**: Input is text records, one text column per record. Labelling images, audio,
  documents, or spans within text (highlighting) is out of scope.
- **Scale**: Projects up to roughly 10,000 records and 20 labellers; larger projects are
  expected to be split into multiple projects.
- **Independence**: Labellers are not shown LLM predictions or other labellers' answers;
  showing model suggestions (pre-labelling) is a possible future enhancement, out of scope here.
- **Agreement statistic**: Cohen's kappa for two labellers and Fleiss' kappa for three or more
  are taken as the default chance-corrected statistics.
- **Consensus**: Where overlap labellers disagree, the single-label export marks the
  disagreement rather than resolving it automatically; adjudication workflows are out of scope.
- **Data handling**: Consistent with the project constitution, no real sensitive data is used
  in tests, examples or documentation; synthetic or public data is used instead.
- **Dependencies**: Reuses Laurium's existing schema conventions and tabular data handling so
  human labels can be compared directly with LLM extraction output for evaluation.
- **Deployment**: This version runs inside the existing secure analytical environment (e.g.
  the MoJ Analytical Platform) and relies on its access controls. A shared hosted web service
  with its own sign-in is a planned later phase and is out of scope here; the design SHOULD
  avoid choices that would block it.
- **Shared storage**: Coordinator and labellers have access to a common storage location
  within that environment where the project is kept; the coordinator grants labellers access
  through the environment's normal permission process.
- **Packaging**: The labelling capability does not add heavy dependencies to the standard
  Laurium install; any interface-specific dependencies are optional.
