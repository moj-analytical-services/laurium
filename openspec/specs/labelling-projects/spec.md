# labelling-projects Specification

## Purpose

Lets an analyst turn a dataset and a Laurium output schema into a persisted human labelling project that labellers can work on and that results can be collected from.

## Requirements

### Requirement: Create a labelling project from a dataset and schema
The system SHALL let an analyst create a labelling project from a tabular dataset, naming an item ID column, a text column, a Laurium `schema` (field name to type), field `descriptions`, a list of labeller IDs, an overlap fraction, a random seed and a storage location (a local directory or an S3 URI).

#### Scenario: Binary sentiment project
- **WHEN** an analyst creates a project with schema `{"ai_label": Literal[0, 1]}`, matching descriptions, 3 texts and 2 labellers
- **THEN** a project is persisted at the storage location containing the schema, descriptions, labellers, overlap fraction, seed and each labeller's assigned items

#### Scenario: Multi-field project
- **WHEN** an analyst creates a project whose schema has the fields `sentiment`, `urgency`, `department` and `action_required`
- **THEN** the persisted project records all four fields with their allowed values and descriptions

### Requirement: Supported schema field types
The system SHALL accept schema fields typed as `Literal[...]` (all values `str`, `int` or `bool`), `bool`, `int` or `str`, and SHALL reject any other field type at project creation with an error that names the field.

#### Scenario: Supported types accepted
- **WHEN** a schema contains a `Literal["positive", "negative"]` field, a `bool` field, an `int` field and a `str` field
- **THEN** project creation succeeds

#### Scenario: Unsupported type rejected
- **WHEN** a schema contains a field typed `float` or `list[str]`
- **THEN** project creation fails with an error naming that field and its unsupported type, and nothing is written to storage

### Requirement: Validate project inputs
The system SHALL reject project creation, without writing to storage, when the inputs are invalid.

#### Scenario: Missing columns
- **WHEN** the named ID column, text column or any context column is not in the dataset
- **THEN** creation fails with an error naming the missing column

#### Scenario: Duplicate or missing item IDs
- **WHEN** the ID column contains duplicate or null values
- **THEN** creation fails with an error reporting the problem

#### Scenario: Invalid labellers
- **WHEN** the labeller list is empty, contains duplicates (compared case-insensitively) or contains an ID that is empty or not usable as a storage path segment
- **THEN** creation fails with an error describing the invalid labeller ID

#### Scenario: Invalid overlap fraction
- **WHEN** the overlap fraction is less than 0 or greater than 1
- **THEN** creation fails with an error stating the valid range

#### Scenario: Descriptions for unknown fields
- **WHEN** `descriptions` contains a key that is not a schema field
- **THEN** creation fails with an error naming the unknown key

### Requirement: Field descriptions are optional per field
The system SHALL allow schema fields with no entry in `descriptions`, treating their description as empty.

#### Scenario: Field without description
- **WHEN** a schema field has no matching key in `descriptions`
- **THEN** project creation succeeds and the field is recorded with an empty description

### Requirement: Refuse to overwrite an existing project
The system SHALL refuse to create a project at a storage location that already contains a project, unless the analyst explicitly asks to overwrite it.

#### Scenario: Existing project protected
- **WHEN** an analyst creates a project at a location that already holds one, without requesting overwrite
- **THEN** creation fails and the existing project, including any saved labels, is unchanged

### Requirement: Reopen a persisted project
The system SHALL let an analyst or the labelling interface reopen a project from its storage location, restoring its schema with the original value types (for example `int` choices stay `int`).

#### Scenario: Round-trip schema types
- **WHEN** a project created with `Literal[1, 2, 3, 4, 5]` and `Literal["yes", "no"]` fields is reopened
- **THEN** the reopened project's allowed values are the integers 1 to 5 and the strings "yes" and "no"
