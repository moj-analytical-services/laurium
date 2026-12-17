# labelling-demo Specification

## Purpose

Lets analysts, developers and prospective labellers try the human-labelling workflow straight away. It provides built-in fictional datasets and a one-step way to create a demonstration project, optionally with simulated labels.

## Requirements

### Requirement: Built-in fictional demo datasets
The system SHALL provide two built-in demo datasets, `reviews` and `tickets`. Each SHALL include a table of items, a Laurium schema, a description for every field and a reference label for every item, using only values the schema allows. The datasets SHALL be fictional, SHALL contain no personal data and SHALL be available without network access.

#### Scenario: Binary reviews dataset
- **WHEN** a user loads the `reviews` demo dataset
- **THEN** they get at least 30 items, each with an ID and a review text
- **AND** the schema `{"ai_label": Literal[0, 1]}` with a description of the field
- **AND** a reference `ai_label` of 0 or 1 for every item

#### Scenario: Multi-field tickets dataset
- **WHEN** a user loads the `tickets` demo dataset
- **THEN** they get at least 30 items, each with an ID, a ticket text and a `channel` column
- **AND** a schema with `sentiment` (`positive`, `negative`, `neutral`), `urgency` (1 to 5), `department` (`IT`, `Support`, `Product`, `Sales`, `Other`) and `action_required` (`yes`, `no`)
- **AND** a description for each field
- **AND** reference values for all four fields for every item

#### Scenario: Unknown dataset name
- **WHEN** a user asks for a demo dataset other than `reviews` or `tickets`
- **THEN** an error is raised that lists the available dataset names

### Requirement: Create a demo labelling project
The system SHALL create a standard labelling project from a chosen demo dataset at a local directory or S3 location. Users SHALL be able to choose the labellers, overlap fraction and seed, and whether to overwrite. The defaults SHALL be the `tickets` dataset, labellers `alice`, `bob` and `carol`, overlap 0.2 and seed 0. Reference labels SHALL NOT be written to the project.

#### Scenario: Default demo project
- **WHEN** a user creates a demo project at an empty location without other options
- **THEN** a labelling project exists there for the `tickets` dataset with labellers `alice`, `bob` and `carol`
- **AND** 20% of items (rounded as for any project) are shared by all labellers
- **AND** the `channel` column is shown to labellers as read-only context

#### Scenario: Opened like any other project
- **WHEN** a demo project has been created
- **THEN** it can be opened for results and labelled through the labelling interface exactly like a project created from a user's own data

#### Scenario: Reference labels kept out of the project
- **WHEN** a demo project is created without simulated labels
- **THEN** no reference label value appears in any labeller's items or context, or in the project's stored items

#### Scenario: Existing project protected
- **WHEN** a user creates a demo project at a location that already holds a project, without asking to overwrite
- **THEN** creation fails with the existing-project error and the existing project is unchanged

### Requirement: Simulated labels
On request, the system SHALL pre-label a fraction (0 to 1, rounded down to whole items) of each demo labeller's assigned items. It SHALL save them through the normal per-labeller labelling path, so they are validated, stored and reported like labels saved in the interface. Shared items SHALL be labelled before unshared ones. For the same dataset, labellers, overlap, seed and simulation settings, the result SHALL be the same.

#### Scenario: No simulation by default
- **WHEN** a demo project is created without requesting simulated labels
- **THEN** every labeller has 0 items labelled

#### Scenario: Full simulation
- **WHEN** a demo project is created with a simulated fraction of 1
- **THEN** every labeller's progress shows all assigned items labelled
- **AND** consolidated results have a value for every field of every item, except where labellers tie
- **AND** agreement results are available for every schema field

#### Scenario: Partial simulation labels shared items first
- **WHEN** a demo project is created with a simulated fraction below 1 but no smaller than each labeller's proportion of shared items
- **THEN** every shared item is labelled by every labeller
- **AND** every labeller still has at least one unlabelled item to label in the interface

#### Scenario: Repeatable simulation
- **WHEN** two demo projects are created with identical dataset, labellers, overlap, seed and simulation settings
- **THEN** their labels tables have the same items, labellers and values

#### Scenario: Invalid simulated fraction
- **WHEN** a simulated fraction below 0 or above 1 is requested
- **THEN** an error is raised before anything is written

### Requirement: Controlled disagreement in simulated labels
The system SHALL accept a disagreement rate from 0 to 1, defaulting to 0.15. For each simulated label and field, the reference value SHALL be replaced with that probability by a different value allowed by the schema. Each labeller's disagreements SHALL be drawn independently, so agreement statistics vary realistically.

#### Scenario: No disagreement
- **WHEN** labels are fully simulated with a disagreement rate of 0
- **THEN** every simulated label equals the item's reference label
- **AND** percent agreement is 100 for every field

#### Scenario: Some disagreement
- **WHEN** the default demo project is created with labels fully simulated at the default disagreement rate
- **THEN** every simulated value is allowed by the schema
- **AND** at least one shared item has differing values between labellers for at least one field

#### Scenario: Invalid disagreement rate
- **WHEN** a disagreement rate below 0 or above 1 is requested
- **THEN** an error is raised before anything is written

### Requirement: Demo command
The system SHALL provide the command `python -m laurium.labelling.demo <location>`, with options for dataset, labellers, overlap fraction, seed, simulated fraction, disagreement rate and overwrite. On success it SHALL print a project summary and each labeller's exact command for opening the interface. Creating the demo SHALL NOT require the interface's optional dependencies.

#### Scenario: Create demo from the command line
- **WHEN** a user runs `python -m laurium.labelling.demo demo-project --dataset reviews`
- **THEN** a `reviews` demo project is created in `demo-project`
- **AND** the output lists each labeller with their assigned and shared item counts
- **AND** the output shows a command of the form `python -m laurium.labelling demo-project --labeller <id>` for each labeller
- **AND** the command exits with status 0

#### Scenario: Command refuses to overwrite
- **WHEN** a user runs the demo command against a location that already holds a project, without the overwrite option
- **THEN** a plain-language message says a project already exists and names the overwrite option
- **AND** the command exits with a non-zero status and no traceback

#### Scenario: Invalid option value
- **WHEN** a user gives an unknown dataset or an out-of-range fraction or rate
- **THEN** a plain-language error is shown, the command exits with a non-zero status and nothing is written

#### Scenario: Help
- **WHEN** a user runs the demo command with `--help`
- **THEN** usage is shown, describing every option and its default

### Requirement: Demo notebook
The system SHALL include a marimo notebook that uses the same demo capability. It SHALL let a user create a demo project with their chosen dataset, labellers, overlap and simulation settings. It SHALL show how to open the interface for each labeller. It SHALL display progress, consolidated labels and agreement, and compare the consolidated labels with the reference labels.

#### Scenario: Walkthrough with simulated labels
- **WHEN** a user runs the notebook and creates a demo project with simulated labels
- **THEN** the notebook shows the project summary, each labeller's launch command, the progress table, the consolidated labels and the agreement table
- **AND** for each field, the proportion of consolidated values that match the reference labels

#### Scenario: Refresh after labelling
- **WHEN** a user labels items in the interface and then refreshes the results in the notebook
- **THEN** the progress, consolidated, agreement and reference-comparison outputs include the new labels
