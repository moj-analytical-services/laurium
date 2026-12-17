# Laurium

Laurium extracts structured data from free text using language models, and
supports humans in producing the labelled data needed to evaluate and train
those models.

## Schemas

**Schema**:
The set of **Fields** to be extracted from each text, each with a type and a
description. The same Schema drives both LLM extraction and human labelling.
_Avoid_: Output format, label spec

**Field**:
One named, typed item in a **Schema**, such as `sentiment` or `urgency`.
_Avoid_: Column, attribute, label (when meaning the field itself)

**Multi-field Schema**:
A **Schema** with more than one **Field**, where each **Record** gets a value
for every Field.
_Avoid_: Multi-label (reserved for choosing several values within one Field)

## Human labelling

**Record**:
One unit of data to be labelled: a text, any display-only context, and an
identifier.
_Avoid_: Item, row, example (reserved for few-shot prompt examples), text

**Labeller**:
A person who assigns human values to the **Fields** of a **Schema** for a
**Record**.
_Avoid_: Annotator, rater, reviewer

**Assignment**:
The set of **Records** allocated to one **Labeller** to label, made up of their
exclusive share plus the whole **Overlap Subset**, in a shuffled order.
_Avoid_: Batch, queue, task

**Overlap Subset**:
The fraction of **Records** that every **Labeller** labels, so that agreement
between Labellers can be measured. All other Records are each labelled by
exactly one Labeller.
_Avoid_: Gold set, calibration set

**Response**:
What a **Labeller** last recorded for one **Record**: either a value for every
**Field**, or a **Skip**.
_Avoid_: Answer, annotation

**Skip**:
A **Labeller**'s explicit decision not to label a **Record**, with an optional
reason. A Skip is recorded and is distinct from a label.
_Avoid_: Unsure, abstain, N/A

**Simulated Response**:
A **Response** generated for a demo on behalf of a **Labeller**, rather than
given by a person. It looks the same as any other Response in the results.
_Avoid_: Fake label, synthetic label

**Guidelines**:
Free-form instructions telling **Labellers** how to apply the **Schema**,
beyond the one-line **Field** descriptions.
_Avoid_: Instructions, rubric, codebook
