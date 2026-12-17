"""Tests for creating and working through labelling Assignments."""

from typing import Annotated, Literal

import pandas as pd
import pydantic
import pytest

from laurium.labelling import create_assignments, open_assignment

SCHEMA = {"sentiment": Literal["positive", "negative"]}
DESCRIPTIONS = {"sentiment": "Overall tone of the text"}


def make_df(n: int) -> pd.DataFrame:
    """Build a DataFrame of `n` distinct texts with a unique `id` column."""
    return pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(n)],
            "text": [f"t{i}" for i in range(n)],
        }
    )


def record_ids(location, labeller) -> list:
    """Return the IDs of the Records in a Labeller's Assignment."""
    return [r.id for r in open_assignment(location, labeller).records]


def test_records_are_split_evenly_without_overlap(tmp_path):
    """With no overlap, every Record goes to exactly one Labeller."""
    create_assignments(
        make_df(5),
        SCHEMA,
        DESCRIPTIONS,
        labellers=["alice", "bob"],
        location=tmp_path,
        text_column="text",
        id_column="id",
        seed=0,
    )

    alice = record_ids(tmp_path, "alice")
    bob = record_ids(tmp_path, "bob")

    assert sorted([len(alice), len(bob)]) == [2, 3]
    assert sorted(alice + bob) == ["r0", "r1", "r2", "r3", "r4"]


def test_overlap_subset_is_labelled_by_every_labeller(tmp_path):
    """Overlap size is rounded half-up; the rest is split evenly."""
    create_assignments(
        make_df(95),
        SCHEMA,
        DESCRIPTIONS,
        labellers=["alice", "bob"],
        location=tmp_path,
        text_column="text",
        id_column="id",
        overlap=0.1,
        seed=0,
    )

    alice = set(record_ids(tmp_path, "alice"))
    bob = set(record_ids(tmp_path, "bob"))

    assert len(alice & bob) == 10
    assert sorted([len(alice - bob), len(bob - alice)]) == [42, 43]
    assert len(alice | bob) == 95


def test_each_labeller_sees_records_in_their_own_shuffled_order(tmp_path):
    """Overlap Records are mixed in, and orders differ between Labellers."""
    create_assignments(
        make_df(40),
        SCHEMA,
        DESCRIPTIONS,
        labellers=["alice", "bob"],
        location=tmp_path,
        text_column="text",
        id_column="id",
        overlap=0.5,
        seed=0,
    )

    alice = record_ids(tmp_path, "alice")
    bob = record_ids(tmp_path, "bob")
    shared = set(alice) & set(bob)

    assert set(alice[: len(shared)]) != shared
    assert [i for i in alice if i in shared] != [i for i in bob if i in shared]


def test_same_seed_gives_same_assignments(tmp_path):
    """Allocation is reproducible given the same inputs and seed."""
    for run in ("a", "b"):
        create_assignments(
            make_df(30),
            SCHEMA,
            DESCRIPTIONS,
            labellers=["alice", "bob"],
            location=tmp_path / run,
            text_column="text",
            overlap=0.2,
            seed=42,
        )

    for labeller in ("alice", "bob"):
        assert record_ids(tmp_path / "a", labeller) == record_ids(
            tmp_path / "b", labeller
        )


def test_generated_ids_are_returned_for_joining_back(tmp_path):
    """Without an ID column, generated IDs are added to the returned data."""
    df = make_df(6).drop(columns="id")

    returned = create_assignments(
        df,
        SCHEMA,
        DESCRIPTIONS,
        labellers=["alice", "bob"],
        location=tmp_path,
        text_column="text",
    )

    assert "id" not in df.columns
    assert list(returned["text"]) == list(df["text"])
    assert returned["record_id"].is_unique
    assigned = record_ids(tmp_path, "alice") + record_ids(tmp_path, "bob")
    assert sorted(assigned) == sorted(returned["record_id"])


def test_duplicate_ids_are_rejected(tmp_path):
    """A named ID column must be unique."""
    df = make_df(3).assign(id=["a", "b", "a"])

    with pytest.raises(ValueError, match="unique"):
        create_assignments(
            df,
            SCHEMA,
            DESCRIPTIONS,
            labellers=["alice", "bob"],
            location=tmp_path,
            text_column="text",
            id_column="id",
        )


@pytest.mark.parametrize(
    ("labellers", "overlap", "message"),
    [
        (["alice"], 0.1, "more than one Labeller"),
        (["alice", "bob"], 1.5, "between 0 and 1"),
        (["alice", "alice"], 0.0, "unique"),
        (["alice", "Alice"], 0.0, "unique"),
        (["al/ice", "bob"], 0.0, "letters, digits"),
    ],
)
def test_invalid_allocation_is_rejected(tmp_path, labellers, overlap, message):
    """Allocation settings that cannot make sense fail loudly."""
    with pytest.raises(ValueError, match=message):
        create_assignments(
            make_df(10),
            SCHEMA,
            DESCRIPTIONS,
            labellers=labellers,
            location=tmp_path,
            text_column="text",
            overlap=overlap,
        )


def test_single_labeller_without_overlap_gets_everything(tmp_path):
    """One Labeller with no overlap labels every Record."""
    create_assignments(
        make_df(4),
        SCHEMA,
        DESCRIPTIONS,
        labellers=["alice"],
        location=tmp_path,
        text_column="text",
        id_column="id",
    )

    assert sorted(record_ids(tmp_path, "alice")) == ["r0", "r1", "r2", "r3"]


class Address(pydantic.BaseModel):
    """A nested model, which cannot be labelled as a single Field."""

    street: str


@pytest.mark.parametrize(
    "field_type",
    [
        dict[str, str],
        Address,
        list[str],
        int | str,
        bytes,
        Annotated[int, pydantic.Field(multiple_of=5)],
        Annotated[str, pydantic.Field(max_length=3)],
        pydantic.constr(pattern="^[a-z]+$"),
    ],
)
def test_unsupported_field_types_are_rejected_at_setup(tmp_path, field_type):
    """Schemas with types the app cannot render fail before writing."""
    with pytest.raises(TypeError, match="unsupported"):
        create_assignments(
            make_df(2),
            {"field": field_type},
            {},
            labellers=["alice"],
            location=tmp_path,
            text_column="text",
        )

    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    "name", ["labeller", "skipped", "timestamp", "id", "text"]
)
def test_field_names_that_clash_with_output_columns_are_rejected(
    tmp_path, name
):
    """Field names must not collide with merged output columns."""
    with pytest.raises(ValueError, match=name):
        create_assignments(
            make_df(2),
            {name: str},
            {},
            labellers=["alice"],
            location=tmp_path,
            text_column="text",
            id_column="id",
        )


def test_generated_ids_never_overwrite_an_existing_column(tmp_path):
    """An existing ``record_id`` column must be named, not overwritten."""
    df = make_df(2).rename(columns={"id": "record_id"})

    with pytest.raises(ValueError, match="record_id"):
        create_assignments(
            df,
            SCHEMA,
            DESCRIPTIONS,
            labellers=["alice"],
            location=tmp_path,
            text_column="text",
        )


def test_overlap_rounds_half_up_exactly(tmp_path):
    """29% of 50 Records is 14.5, which rounds up to 15."""
    create_assignments(
        make_df(50),
        SCHEMA,
        DESCRIPTIONS,
        labellers=["alice", "bob"],
        location=tmp_path,
        text_column="text",
        id_column="id",
        overlap=0.29,
        seed=0,
    )

    shared = set(record_ids(tmp_path, "alice")) & set(
        record_ids(tmp_path, "bob")
    )
    assert len(shared) == 15


def test_ids_must_be_text_or_integers(tmp_path):
    """IDs that would not survive saving unchanged are rejected."""
    df = make_df(2).assign(id=pd.to_datetime(["2024-01-01", "2024-01-02"]))

    with pytest.raises(TypeError, match="'id'"):
        create_assignments(
            df,
            SCHEMA,
            DESCRIPTIONS,
            labellers=["alice"],
            location=tmp_path,
            text_column="text",
            id_column="id",
        )


def test_records_without_text_are_rejected(tmp_path):
    """A missing text would show Labellers 'nan', so it fails at setup."""
    df = make_df(2).assign(text=["fine", None])

    with pytest.raises(ValueError, match="'text'"):
        create_assignments(
            df,
            SCHEMA,
            DESCRIPTIONS,
            labellers=["alice"],
            location=tmp_path,
            text_column="text",
            id_column="id",
        )
