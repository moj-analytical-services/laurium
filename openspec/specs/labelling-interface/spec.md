# labelling-interface Specification

## Purpose

Gives non-technical labellers a no-code interface to read their assigned items and record labels that conform to the project's Laurium schema.

## Requirements

### Requirement: Present one assigned item at a time
The interface SHALL show the current labeller one assigned item at a time, in their presentation order, with the item's text, its read-only context columns and their progress (items labelled out of items assigned).

#### Scenario: Viewing an item
- **WHEN** a labeller with 33 assigned items, 5 of them labelled, opens an item
- **THEN** the interface shows that item's text and context values, and progress showing 5 of 33 labelled

### Requirement: Render item content as plain text
The interface SHALL display item text and context values as literal plain text, preserving line breaks, and SHALL NOT interpret them as Markdown, HTML or script.

#### Scenario: Text containing markup
- **WHEN** an item's text contains `<script>alert(1)</script>` or `**bold**`
- **THEN** the interface shows those characters literally and does not run or format them

### Requirement: Type-appropriate input controls
The interface SHALL show one input per schema field, labelled with the field name and its description, using a control that matches the field type.

#### Scenario: Literal field
- **WHEN** a field is typed `Literal["IT", "Support", "Product", "Sales", "Other"]`
- **THEN** the labeller can choose exactly one of those five values and no other

#### Scenario: Integer literal field
- **WHEN** a field is typed `Literal[1, 2, 3, 4, 5]`
- **THEN** the labeller picks one of the values 1 to 5, and the saved value is an integer

#### Scenario: Boolean field
- **WHEN** a field is typed `bool`
- **THEN** the labeller chooses an explicit true or false option, and an unanswered field is distinct from false

#### Scenario: Integer field
- **WHEN** a field is typed `int`
- **THEN** the labeller can enter only a whole number

#### Scenario: Free-text field
- **WHEN** a field is typed `str`
- **THEN** the labeller can enter multi-line free text

#### Scenario: Description shown
- **WHEN** a field has the description "Sentiment classification (1=positive, 0=negative)"
- **THEN** that description is shown with the field's input

### Requirement: No pre-selected answers
The interface SHALL show every field of a not-yet-labelled item as unanswered, with no default value pre-selected.

#### Scenario: New item
- **WHEN** a labeller opens an item they have not labelled
- **THEN** no choice is selected and no number or text is pre-filled

### Requirement: Validate before saving
The interface SHALL save a label only when every non-text field has a value that is valid for its schema type. Free-text fields may be left empty. Otherwise it SHALL show which fields need attention and save nothing.

#### Scenario: Incomplete label
- **WHEN** a labeller tries to save with the `urgency` field unanswered
- **THEN** nothing is saved and the interface says `urgency` must be answered

#### Scenario: Complete label
- **WHEN** a labeller answers every field validly and saves
- **THEN** the label is stored and the interface moves to the next item in their presentation order

### Requirement: Labels persist immediately
The interface SHALL write each saved label to the project storage when it is saved, so no saved work is lost if the session ends.

#### Scenario: Session closed and reopened
- **WHEN** a labeller saves labels for 5 items, closes the interface and opens it again
- **THEN** all 5 labels are still recorded and progress shows 5 labelled

### Requirement: Resume and navigate
The interface SHALL open at the labeller's first unlabelled item, and SHALL let them move to the next or previous item and jump to the next unlabelled item.

#### Scenario: Resume at first unlabelled item
- **WHEN** a labeller has labelled the first 5 items in their order and reopens the interface
- **THEN** the 6th item is shown

#### Scenario: Jump to next unlabelled
- **WHEN** a labeller is on a labelled item and asks for the next unlabelled item
- **THEN** the interface shows the next item in their order that has no saved label, wrapping to the start if needed

### Requirement: Revise previous labels
The interface SHALL show a labeller's saved values when they revisit an item, and SHALL replace the stored label with the newly saved values when they save again.

#### Scenario: Correcting a label
- **WHEN** a labeller revisits an item saved with `sentiment = "neutral"`, changes it to `"negative"` and saves
- **THEN** the item's stored label for that labeller has `sentiment = "negative"`

### Requirement: Completion state
The interface SHALL tell the labeller when every assigned item has a saved label.

#### Scenario: All items labelled
- **WHEN** a labeller saves the last unlabelled item in their assignment
- **THEN** the interface shows that their assignment is complete, while still letting them review and revise labels

### Requirement: No exposure to other labels
The interface SHALL NOT show a labeller any other labeller's labels, model-generated labels or which other labellers were assigned the same item.

#### Scenario: Shared item
- **WHEN** a labeller views an item that is also assigned to other labellers
- **THEN** only that labeller's own saved values, if any, are shown
