# labelling-results Specification

## Purpose

Turns saved human labels into analysis-ready tables shaped like Laurium's extraction outputs, and measures inter-rater agreement on the shared subset so analysts can judge label quality.

## Requirements

### Requirement: Per-labeller label table
The system SHALL give the analyst a table with one row per saved label, containing the item ID, the labeller ID, the time the label was last saved and one column per schema field, with values in their schema types.

#### Scenario: Shared item labelled by two labellers
- **WHEN** `alice` and `bob` have both labelled a shared item
- **THEN** the table has two rows for that item, one per labeller, each with that labeller's values

#### Scenario: Unlabelled items omitted
- **WHEN** an assigned item has not been labelled by a labeller
- **THEN** the table has no row for that item and labeller

### Requirement: Consolidated label table
The system SHALL give the analyst a table with one row per labelled item, containing the item ID, the text and one column per schema field named exactly as the field. Its layout SHALL match the extraction output so the two can be joined on the item ID.

#### Scenario: Binary schema output
- **WHEN** three items in a project with schema `{"ai_label": Literal[0, 1]}` have been labelled
- **THEN** the consolidated table has three rows with columns for the item ID, text and `ai_label`, and integer values 0 or 1

#### Scenario: Multi-field schema output
- **WHEN** items in a project with the fields `sentiment`, `urgency`, `department` and `action_required` have been labelled
- **THEN** each consolidated row has the item's text and one value for each of the four fields

#### Scenario: Including unlabelled items
- **WHEN** the analyst asks to include unlabelled items
- **THEN** items with no saved labels appear with missing field values

### Requirement: Resolve overlapping labels by majority
For items with more than one saved label, the consolidated table SHALL use the most common value for each field. If values tie, the field SHALL be left missing. Each row SHALL record how many labellers labelled the item.

#### Scenario: Majority value
- **WHEN** three labellers give `sentiment` values `negative`, `negative` and `neutral` for an item
- **THEN** the consolidated `sentiment` is `negative` and the label count is 3

#### Scenario: Tie
- **WHEN** two labellers give `action_required` values `yes` and `no` for an item
- **THEN** the consolidated `action_required` is missing for that item

### Requirement: Labelling progress report
The system SHALL give the analyst a report showing, for each labeller, the number of items assigned and the number labelled.

#### Scenario: Progress mid-project
- **WHEN** `alice` has labelled 12 of her 33 items and `bob` none of his 32
- **THEN** the report shows `alice` 12 of 33 and `bob` 0 of 32

### Requirement: Inter-rater agreement on the shared subset
For each field other than free text, the system SHALL report agreement over shared items labelled by every labeller: item count, percentage agreement (all labellers chose the same value) and Cohen's kappa for 2 labellers or Fleiss' kappa for 3 or more.

#### Scenario: Two labellers
- **WHEN** 2 labellers have both labelled all 10 shared items
- **THEN** each non-free-text field has 10 items, its percentage agreement and Cohen's kappa

#### Scenario: Four labellers
- **WHEN** 4 labellers have all labelled the same 10 shared items
- **THEN** each non-free-text field has 10 items, its percentage agreement and Fleiss' kappa

#### Scenario: Partially labelled shared items
- **WHEN** some shared items have not yet been labelled by every labeller
- **THEN** those items are excluded from agreement, and the report states how many were excluded

### Requirement: Agreement edge cases
The system SHALL report kappa as missing, with a reason, rather than raise an error when it cannot be calculated. Free-text fields SHALL be marked as not applicable for agreement.

#### Scenario: No overlap configured
- **WHEN** a project has an overlap fraction of 0 or a single labeller
- **THEN** the agreement report says no shared subset is available

#### Scenario: Undefined kappa
- **WHEN** every labeller chose the same single value for every shared item
- **THEN** percentage agreement is 100% and kappa is reported as missing because it is undefined

#### Scenario: Free-text field
- **WHEN** the schema has a `str` field
- **THEN** that field is listed in the agreement report as not applicable
