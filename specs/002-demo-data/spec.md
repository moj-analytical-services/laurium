# Feature Specification: Demo Data for Human Labelling

**Feature Branch**: `firebreak-288-spec-kit`

**Created**: 2026-12-17

**Status**: Draft

**Input**: User description: "Please add some dummy data for demo purposes."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Try the labelling tools without real data (Priority: P1)

An analyst who has heard about Laurium's human labelling tools wants to see them working
before using them on their own (possibly sensitive) data. In one short step they load a
ready-made, entirely fictional set of customer-feedback records together with its matching
schema and field descriptions, create a labelling project from it, and open the labeller app
to label a few records.

**Why this priority**: Without demo data, nobody can try or demonstrate the labelling tools
without first finding a suitable, safe dataset. This removes that barrier and is useful on its
own.

**Independent Test**: On a fresh install with no network access, load the demo data, create a
project with two labellers, open the labeller app and label a record. Everything shown is
fictional and every schema field has sensible answers.

**Acceptance Scenarios**:

1. **Given** Laurium with labelling support is installed, **When** the analyst asks for the
   demo data, **Then** they receive the records, the schema and the field descriptions, ready
   to pass straight into project creation with no edits.
2. **Given** the demo data, **When** a project is created and a labeller opens the app,
   **Then** the records read like realistic customer feedback and each record can reasonably
   be answered for every field.
3. **Given** the demo data is loaded twice, **When** the two results are compared, **Then**
   they are identical.

---

### User Story 2 - Show the coordinator results straight away (Priority: P2)

A presenter wants to demonstrate the coordinator's view (progress, combined results,
consensus and agreement) without first spending time labelling. In one step they create a
demo project at a location of their choice that already contains labels from several
fictional labellers, including some agreements, disagreements, flagged records with comments,
and unlabelled records.

**Why this priority**: Progress, consensus and agreement are only meaningful once labels
exist; pre-filled labels make a full demonstration possible in minutes. It builds on Story 1.

**Independent Test**: Create the demo project in an empty folder and immediately ask for
progress, consensus and agreement. Each shows non-trivial results: partial progress for every
labeller, at least one `agreed` and one `disagreed` record, at least one flagged record, and an
agreement figure (including kappa) for every field.

**Acceptance Scenarios**:

1. **Given** an empty location, **When** the presenter creates the demo project, **Then** a
   labelling project exists there with fictional labellers, some of whose records are already
   labelled or flagged.
2. **Given** the demo project, **When** the presenter checks progress, **Then** each labeller
   is partly complete, so the labeller app can still be shown resuming from an unfinished
   record.
3. **Given** a location that already holds a project, **When** the presenter tries to create
   the demo project there, **Then** nothing is overwritten and they are told to choose another
   location.

---

### User Story 3 - Follow the documentation with the demo data (Priority: P3)

A reader following the README or the labelling guide wants to run the examples exactly as
written. The documented examples use the demo data, so they work without the reader supplying
their own file.

**Why this priority**: It makes the docs immediately runnable, but the data is still useful
without it.

**Independent Test**: Copy the human-labelling examples from the documentation into a fresh
session and run them unchanged; they complete without errors.

**Acceptance Scenarios**:

1. **Given** the README human-labelling section, **When** a reader runs its examples
   unchanged, **Then** they succeed using the demo data.

---

### Edge Cases

- The chosen demo location already contains a project: refuse and say so; never overwrite.
- The user has no network access: the demo data and demo project still work.
- Demo records include awkward but realistic text: a long multi-paragraph complaint, a
  one-word comment, punctuation such as `<`, `>` and `&`, and non-ASCII characters (for
  example `é` and `£`). The app must show these correctly.
- The user wants fewer records (for example 20 for a quick demo): they can ask for a smaller,
  still-repeatable subset.
- The user picks their own labeller names for a demo project: the project is created for those
  names; pre-filled labels are only added for the built-in fictional labellers.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST provide a demo dataset of 200 fictional customer-feedback
  records.
- **FR-002**: Each demo record MUST have a unique id, the feedback text and at least one extra
  descriptive column (for example the feedback channel). This shows that extra columns are
  carried through to results but never shown to labellers.
- **FR-003**: The system MUST provide a schema and plain-English field descriptions for the
  demo data that match the customer-feedback example in the README: sentiment, urgency (1–5),
  department and whether action is required.
- **FR-004**: Across the dataset, every allowed value of every schema field MUST be a
  reasonable answer for at least five records.
- **FR-005**: All demo content MUST be fictional. It MUST NOT contain real people's names,
  contact details, addresses, case or account references, or text copied from real feedback.
  Any names used MUST be obviously made up.
- **FR-006**: The demo data MUST be clearly identified as synthetic, both in the data's
  description and in the documentation.
- **FR-007**: The demo data MUST be available after a normal install of Laurium with
  labelling support, without network access and without cloning the repository.
- **FR-008**: Loading the demo data MUST return identical content every time. Requesting a
  subset of a given size MUST return the same subset every time.
- **FR-009**: Users MUST be able to create a labelling project from the demo data in one step,
  at a location they choose, with sensible defaults for labellers and overlap that they can
  override.
- **FR-010**: The one-step demo project MUST include pre-filled labels from the built-in
  fictional labellers, as described in User Story 2. These MUST cover agreements,
  disagreements, flagged records with comments, and unlabelled records, leaving each labeller
  part-way through. Reference "expected" answers for evaluating LLM extraction are out of
  scope.
- **FR-011**: Creating a demo project MUST NOT overwrite an existing project. It MUST fail
  with a plain-English message instead.
- **FR-012**: The README and the labelling guide MUST show how to try the demo, and their
  human-labelling examples MUST run unchanged against the demo data.
- **FR-013**: The demo data MUST add less than 1 MB to the installed package.

### Key Entities

- **Demo dataset**: about 200 fictional customer-feedback records, each with an id, the
  feedback text and descriptive extra columns. It is fixed, so it is the same for every user.
- **Demo schema**: the four customer-feedback fields with their allowed values and
  plain-English descriptions, as used in the README.
- **Demo project**: a labelling project built from the demo dataset at a user-chosen
  location. It may include pre-filled labels from fictional labellers.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A new user can go from a fresh install to labelling a demo record in the labeller
  app in under 5 minutes, using only the documented steps.
- **SC-002**: A privacy review of 100% of demo records finds no real personal or operational
  data.
- **SC-003**: The demo data looks the same on every machine: loading it, and creating a demo
  project with the same settings, gives identical records and assignments every time.
- **SC-004**: Straight after creating the demo project, progress, consensus and agreement all
  return meaningful results:
  - every labeller is between 20% and 80% complete;
  - at least one record is `agreed` and one is `disagreed`;
  - at least one record is flagged with a comment;
  - kappa is reported for every field, with no "cannot compute" notes.
- **SC-005**: 100% of the human-labelling code examples in the README and labelling guide run
  unchanged against the demo data.

## Assumptions

- The demo data is aimed at the human labelling tools first. It reuses the README's
  customer-feedback scenario, so it also suits other Laurium examples.
- The text is written in UK English, is about a fictional organisation's online service, and
  is fixed rather than generated with an LLM or at run time. This keeps it reproducible and
  usable offline.
- 200 records is enough to show assignment, overlap and agreement, and small enough to label a
  meaningful share during a live demo. Users can request a smaller subset.
- The default demo labellers are fictional ids (for example `alice`, `bob` and `carol`), with
  10% overlap.
- The demo is for local folders or any project location the user can write to. It needs no
  Analytical Platform access grants.
- Labels pre-filled for the fictional labellers are illustrative, not ground truth. The demo
  does not provide reference answers for evaluating LLM extraction; that is out of scope.

## Clarifications

### Session 2026-12-17

- Q: How much should the demo project come pre-filled with? → A: Pre-filled labels from
  fictional labellers, including agreements, disagreements, flags and unlabelled records, but
  no reference "expected" answers (Option B).
