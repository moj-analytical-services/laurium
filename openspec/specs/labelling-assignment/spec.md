# labelling-assignment Specification

## Purpose

Decides which labellers label which items. Most items are labelled once, and a configurable shared subset is labelled by every labeller so inter-rater reliability can be measured.

## Requirements

### Requirement: Shared overlap subset
The system SHALL assign a shared subset of `round_half_up(overlap_fraction × number_of_items)` items to every labeller.

#### Scenario: Ten percent overlap
- **WHEN** a project has 100 items, 4 labellers and an overlap fraction of 0.1
- **THEN** exactly 10 items are assigned to all 4 labellers

#### Scenario: No overlap
- **WHEN** the overlap fraction is 0
- **THEN** no item is assigned to more than one labeller

#### Scenario: Full overlap
- **WHEN** the overlap fraction is 1
- **THEN** every item is assigned to every labeller

### Requirement: Non-overlapping remainder split evenly
The system SHALL assign each item outside the shared subset to exactly one labeller, so that labellers' remainder counts differ by at most one.

#### Scenario: Even split of remainder
- **WHEN** a project has 100 items, 4 labellers and an overlap fraction of 0.1
- **THEN** the 90 remaining items are each assigned to exactly one labeller, with two labellers getting 23 and two getting 22

#### Scenario: Every item is covered
- **WHEN** any valid project is created
- **THEN** every item in the dataset is assigned to at least one labeller

#### Scenario: Single labeller
- **WHEN** a project has exactly one labeller
- **THEN** every item is assigned to that labeller

### Requirement: Reproducible assignment
The system SHALL make the assignment, and each labeller's presentation order, a deterministic function of the item IDs, labeller list, overlap fraction and seed.

#### Scenario: Same inputs, same assignment
- **WHEN** two projects are created from the same dataset, labellers, overlap fraction and seed
- **THEN** both have identical assignments and presentation orders

#### Scenario: Shared subset chosen at random
- **WHEN** a project is created from a dataset ordered by some attribute (for example by date)
- **THEN** the shared subset is a seeded random sample of items, not the first or last items in dataset order

### Requirement: Shared items are not identifiable
The system SHALL interleave shared-subset items with each labeller's other items in a shuffled presentation order, and SHALL NOT show labellers which items are shared.

#### Scenario: Shared items interleaved
- **WHEN** a labeller views their assigned items
- **THEN** shared items are mixed in among their other items and no item is marked as shared

### Requirement: Assignment summary
The system SHALL give the analyst an assignment summary showing, for each labeller, the total number of assigned items and how many are shared.

#### Scenario: Summary after creation
- **WHEN** an analyst creates a project with 100 items, 4 labellers and an overlap fraction of 0.1
- **THEN** the summary lists each labeller with 10 shared items and a total of 32 or 33 items
