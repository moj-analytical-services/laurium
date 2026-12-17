# labelling-access-control Specification

## Purpose

Makes sure raw data and labels in a labelling project only reach the people entitled to them. Each labeller sees only their own assigned items and labels, and identity cannot be spoofed in hosted deployments.

## Requirements

### Requirement: Per-labeller storage partitioning
The system SHALL store each labeller's assigned items (text and context columns), field definitions and labels under a storage location specific to that labeller. That location SHALL contain no other labeller's items or labels.

#### Scenario: Labeller area contents
- **WHEN** a project with labellers `alice` and `bob` is created
- **THEN** `alice`'s area contains only the items assigned to `alice`, the field definitions and `alice`'s labels, and nothing assigned only to `bob`

#### Scenario: Labeller area is self-sufficient
- **WHEN** a labeller can access only their own area of a project
- **THEN** that is enough to open the interface and label all their assigned items

### Requirement: Admin-only project data
The system SHALL keep the full item set, the complete assignment map and the labeller list in an admin area that is separate from every labeller area.

#### Scenario: Admin area separation
- **WHEN** a project is created
- **THEN** the full dataset and assignment map are written only to the admin area, and no labeller area contains them

### Requirement: Interface reads only the current labeller's area
The labelling interface SHALL read and write only the storage area of the labeller identified for the session, and SHALL NOT read any other labeller's area or the admin area.

#### Scenario: Storage access during labelling
- **WHEN** `alice` uses the interface to view and label her items
- **THEN** no storage read or write is made outside `alice`'s area

### Requirement: Personal mode identity
In personal mode the interface SHALL take the labeller ID from launch configuration. Each person runs it with their own storage credentials, so storage permissions are the access boundary.

#### Scenario: Permitted labeller
- **WHEN** `alice` launches the interface in personal mode with labeller ID `alice` and credentials that can access `alice`'s area
- **THEN** her assigned items are shown

#### Scenario: Storage denies access
- **WHEN** someone launches the interface with labeller ID `bob` using credentials that cannot access `bob`'s area
- **THEN** the interface shows an access-denied message and no item content

#### Scenario: Unknown labeller
- **WHEN** the configured labeller ID has no area in the project
- **THEN** the interface shows an error saying the labeller is not part of the project, and no item content

### Requirement: Hosted mode identity
In hosted mode the interface SHALL take the labeller's identity only from a configured trusted request header set by an authenticating proxy. It SHALL match the identity case-insensitively against the project's labeller IDs and SHALL ignore any identity supplied by URL, query parameter or user input.

#### Scenario: Authenticated labeller
- **WHEN** a request reaches a hosted interface with the trusted header set to `Alice@Example.gov.uk` and the project has labeller `alice@example.gov.uk`
- **THEN** that labeller's assigned items are shown

#### Scenario: Missing identity header
- **WHEN** a request reaches a hosted interface without the trusted header
- **THEN** the interface shows an access-denied message and no item content

#### Scenario: Identity not in project
- **WHEN** the trusted header identifies a user who is not a labeller on the project
- **THEN** the interface shows an access-denied message and no item content

#### Scenario: Spoofing attempt
- **WHEN** an authenticated labeller passes a different labeller ID through a URL or query parameter
- **THEN** the supplied ID is ignored and only the header-identified labeller's items are shown

### Requirement: No data leakage outside project storage
The system SHALL NOT write item text, context values or label values anywhere other than the project storage, including logs, error messages and local caches.

#### Scenario: Error while saving
- **WHEN** saving a label fails because of a storage error
- **THEN** the error shown or logged names the item ID and the failure, not the item's text or label values

### Requirement: Labeller IDs cannot escape their storage area
The system SHALL reject labeller IDs and identities that could resolve to a location outside the labeller's own area, such as IDs containing path separators or relative path segments.

#### Scenario: Path traversal ID
- **WHEN** a project is created with labeller ID `../admin` or `a/b`
- **THEN** creation fails with an error describing the invalid labeller ID
