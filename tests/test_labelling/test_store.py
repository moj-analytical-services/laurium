"""Tests for src/laurium/labelling/store.py."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from laurium.labelling.schema import load_fields
from laurium.labelling.storage import open_storage
from laurium.labelling.store import (
    JOB_KEY,
    LABELS_PREFIX,
    create_job,
    latest_labels,
    load_job,
    next_unlabelled,
    read_labels,
    rows_to_label,
    save_label,
)

SAVED_AT = datetime(2025, 1, 2, 10, 0, tzinfo=UTC)


def _save(storage, job, row_id, values, status="labelled", minutes=0):
    """Save a label for ann at a fixed time plus some minutes."""
    return save_label(
        storage,
        job,
        "ann",
        "platform",
        row_id,
        status,
        values,
        now=SAVED_AT + timedelta(minutes=minutes),
    )


def test_create_job_writes_job_that_loads_back(storage, make_job):
    """A created job loads back unchanged."""
    job = make_job(storage)

    assert load_job(storage) == job
    assert list(job.texts) == [f"c{index}" for index in range(6)]


def test_create_job_stores_only_row_id_and_text(storage, schema):
    """Only the row ID and text are stored from the input data."""
    data = pd.DataFrame(
        {"text": ["hello"], "case_id": ["c1"], "name": ["Private Person"]}
    )

    create_job(storage, data, "text", schema, {}, ["ann"], 0.0, 1, "case_id")

    raw = storage.read(JOB_KEY).decode()
    assert json.loads(raw)["rows"] == [{"row_id": "c1", "text": "hello"}]
    assert "Private Person" not in raw


def test_loaded_fields_match_schema_with_option_types(
    storage, make_job, schema, descriptions
):
    """Loaded fields match the schema, with int options still int."""
    make_job(storage)

    fields = load_job(storage).fields

    assert list(fields) == load_fields(schema, descriptions)
    assert all(type(option) is int for option in fields[1].options)


def test_create_job_without_id_column_uses_positions(storage, schema):
    """Without an ID column, row positions are the row IDs."""
    data = pd.DataFrame({"text": ["a", "b", "c"]}, index=[10, 20, 30])

    job = create_job(storage, data, "text", schema, {}, ["ann"], 0.0, 1)

    assert job.texts == {"0": "a", "1": "b", "2": "c"}


def test_create_job_at_existing_job_raises_and_keeps_job(storage, make_job):
    """Setting up a job where one exists fails and keeps the old job."""
    make_job(storage, labellers=["ann"])
    before = storage.read(JOB_KEY)

    with pytest.raises(ValueError, match="already holds a job"):
        make_job(storage, labellers=["ben"])

    assert storage.read(JOB_KEY) == before


def test_create_job_raced_by_another_raises(tmp_path, schema, monkeypatch):
    """A job written between the check and the write isn't overwritten."""
    storage = open_storage(tmp_path)
    monkeypatch.setattr(storage, "exists", lambda key: False)
    storage.write_new(JOB_KEY, b"{}")
    data = pd.DataFrame({"text": ["a"]})

    with pytest.raises(ValueError, match="already holds a job"):
        create_job(storage, data, "text", schema, {}, ["ann"], 0.0, 1)


@pytest.mark.parametrize(
    ("data", "id_column", "message"),
    [
        (pd.DataFrame({"body": ["a"]}), None, "column=text"),
        (pd.DataFrame({"text": ["a"]}), "case_id", "column=case_id"),
        (pd.DataFrame({"text": ["a", None]}), None, "1 values"),
        (pd.DataFrame({"text": ["a", "b"], "id": [1, None]}), "id", "missing"),
        (pd.DataFrame({"text": ["a", "b"], "id": [1, 1]}), "id", "unique"),
    ],
)
def test_create_job_with_bad_data_raises(
    tmp_path, schema, data, id_column, message
):
    """Missing columns, non-text or bad IDs are rejected before writing."""
    storage = open_storage(tmp_path)

    with pytest.raises(ValueError, match=message):
        create_job(storage, data, "text", schema, {}, ["a"], 0.0, 1, id_column)

    assert not storage.exists(JOB_KEY)


def test_save_label_adds_record_under_labeller(
    storage, make_job, labelled_values
):
    """Saving writes one new record under the labeller's prefix."""
    job = make_job(storage)
    row_id = job.allocation.rows_for("ann")[0]

    record = _save(storage, job, row_id, labelled_values)

    keys = storage.list(LABELS_PREFIX)
    assert len(keys) == 1
    assert keys[0].startswith("labels/ann/20250102T100000000000Z-")
    saved = json.loads(storage.read(keys[0]))
    assert saved == {
        "format_version": 1,
        "row_id": row_id,
        "labeller": "ann",
        "identity_source": "platform",
        "status": "labelled",
        "values": labelled_values,
        "saved_at": "2025-01-02T10:00:00+00:00",
    }
    assert record.values == labelled_values


def test_save_label_matches_labeller_ignoring_case(
    storage, make_job, labelled_values
):
    """A name in a different case saves under the allocation's spelling."""
    job = make_job(storage)
    row_id = job.allocation.rows_for("ann")[0]

    record = save_label(
        storage, job, "ANN", "typed", row_id, "labelled", labelled_values
    )

    assert (record.labeller, record.identity_source) == ("ann", "typed")


def test_edit_keeps_earlier_record_and_latest_wins(
    storage, make_job, labelled_values
):
    """Editing adds a record; the latest wins and the earlier is unchanged."""
    job = make_job(storage)
    row_id = job.allocation.rows_for("ann")[0]
    _save(storage, job, row_id, labelled_values)
    first = storage.list(LABELS_PREFIX)
    first_content = storage.read(first[0])

    _save(storage, job, row_id, {**labelled_values, "urgency": 1}, minutes=5)

    records = read_labels(storage, job)
    assert [record.values["urgency"] for record in records] == [4, 1]
    assert latest_labels(records)[("ann", row_id)].values["urgency"] == 1
    assert storage.read(first[0]) == first_content


def test_latest_labels_uses_save_time_not_input_order(
    make_record, labelled_values
):
    """The latest record is chosen by save time."""
    later = make_record("r1", "ann", {"note": "later"}, minute=9)
    earlier = make_record("r1", "ann", {"note": "earlier"}, minute=1)

    latest = latest_labels([later, earlier])

    assert latest[("ann", "r1")] is later


def test_read_labels_converts_values_to_field_types(
    storage, make_job, labelled_values
):
    """Values read back have the field's type."""
    job = make_job(storage)
    row_id = job.allocation.rows_for("ann")[0]
    _save(storage, job, row_id, {**labelled_values, "urgency": "4"})

    (record,) = read_labels(storage, job)

    assert record.values["urgency"] == 4
    assert type(record.values["urgency"]) is int


def test_read_labels_for_one_labeller_skips_others(
    storage, make_job, labelled_values
):
    """Reading one labeller's labels leaves out other labellers."""
    job = make_job(storage)
    shared = job.allocation.shared[0]
    _save(storage, job, shared, labelled_values)
    save_label(
        storage, job, "ben", "platform", shared, "skipped", {}, SAVED_AT
    )

    records = read_labels(storage, job, "Ben")

    assert [record.labeller for record in records] == ["ben"]


def test_read_labels_for_unknown_labeller_raises(storage, make_job):
    """Reading labels for someone not in the job is rejected."""
    job = make_job(storage)

    with pytest.raises(ValueError, match="isn't part of this job"):
        read_labels(storage, job, "zed")


def test_local_and_s3_locations_give_same_labels(
    tmp_path, fake_s3, make_job, labelled_values
):
    """Local and S3 locations give the same job and labels."""
    results = []
    for location in [tmp_path, "s3://bucket/job"]:
        storage = open_storage(location, s3_client=fake_s3)
        job = make_job(storage)
        _save(storage, job, job.allocation.rows_for("ann")[0], labelled_values)
        results.append((job, read_labels(storage, job)))

    assert results[0] == results[1]


def test_simultaneous_saves_keep_every_record(
    storage, make_job, labelled_values
):
    """Saves at the same instant all keep their records."""
    job = make_job(storage)
    shared = job.allocation.shared[0]

    for labeller in ["ann", "ben", "ann"]:
        save_label(
            storage,
            job,
            labeller,
            "platform",
            shared,
            "labelled",
            labelled_values,
            now=SAVED_AT,
        )

    assert len(read_labels(storage, job)) == 3


def test_unsure_keeps_given_values_and_drops_none(storage, make_job):
    """An unsure label keeps given values and drops empty ones."""
    job = make_job(storage)
    row_id = job.allocation.rows_for("ann")[0]

    record = _save(
        storage, job, row_id, {"urgency": "2", "note": None}, "unsure"
    )

    assert record.values == {"urgency": 2}


def test_skip_saves_no_values(storage, make_job):
    """A skipped label has no values."""
    job = make_job(storage)
    row_id = job.allocation.rows_for("ann")[0]

    record = _save(storage, job, row_id, {"note": None}, "skipped")

    assert record.values == {}


@pytest.mark.parametrize(
    ("labeller", "source", "status", "values", "message"),
    [
        ("zed", "platform", "labelled", {}, "isn't part of this job"),
        ("ann", "guessed", "labelled", {}, "identity_source"),
        ("ann", "platform", "done", {}, "status"),
        ("ann", "platform", "labelled", {"note": ""}, "need a value"),
        ("ann", "platform", "unsure", {"colour": "red"}, "unknown fields"),
        ("ann", "platform", "unsure", {"urgency": 9}, "field=urgency"),
        ("ann", "platform", "skipped", {"note": "x"}, "can't have values"),
    ],
)
def test_save_label_with_bad_input_raises_and_writes_nothing(
    storage, make_job, labeller, source, status, values, message
):
    """Invalid labels are rejected without writing anything."""
    job = make_job(storage)
    row_id = job.allocation.rows_for("ann")[0]

    with pytest.raises(ValueError, match=message):
        save_label(
            storage, job, labeller, source, row_id, status, values, SAVED_AT
        )

    assert storage.list(LABELS_PREFIX) == []


def test_save_label_for_row_not_allocated_raises(storage, make_job):
    """Saving a row allocated to someone else is rejected."""
    job = make_job(storage, overlap_fraction=0.0)
    bens_row = job.allocation.assigned["ben"][0]

    with pytest.raises(ValueError, match=f"row_id={bens_row}"):
        _save(storage, job, bens_row, {}, "skipped")


def test_save_label_with_naive_time_raises(storage, make_job):
    """A save time without a time zone is rejected."""
    job = make_job(storage)
    row_id = job.allocation.rows_for("ann")[0]

    with pytest.raises(ValueError, match="time zone"):
        save_label(
            storage,
            job,
            "ann",
            "platform",
            row_id,
            "skipped",
            {},
            datetime(2025, 1, 2, 10, 0),
        )


def test_labeller_name_with_space_and_slash_round_trips(tmp_path, schema):
    """Names with spaces or slashes save and read back safely."""
    storage = open_storage(tmp_path)
    data = pd.DataFrame({"text": ["a"]})
    job = create_job(storage, data, "text", schema, {}, ["Ann Lee/x"], 0, 1)

    save_label(storage, job, "ann lee/x", "typed", "0", "skipped", {})

    assert [r.labeller for r in read_labels(storage, job)] == ["Ann Lee/x"]


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[]",
        b'{"labeller": "ben"}',
    ],
)
def test_read_labels_with_invalid_record_raises(storage, make_job, content):
    """An unreadable record raises an error naming its key."""
    job = make_job(storage)
    storage.write_new("labels/ann/bad.json", content)

    with pytest.raises(ValueError, match="key=labels/ann/bad.json"):
        read_labels(storage, job)


@pytest.mark.parametrize(
    "stray_key",
    ["labels/.DS_Store", "labels/ann/.tmp-x", "labels/a.json"],
)
def test_read_labels_skips_keys_that_are_not_records(
    storage, make_job, labelled_values, stray_key, caplog
):
    """Hidden or stray files don't stop reading."""
    job = make_job(storage)
    _save(storage, job, job.allocation.shared[0], labelled_values)
    storage.write_new(stray_key, b"")

    with caplog.at_level("WARNING"):
        records = read_labels(storage, job)

    assert len(records) == 1
    assert "label keys skipped count=1" in caplog.text


def test_read_labels_skips_s3_folder_marker(
    fake_s3, make_job, labelled_values
):
    """An empty folder object made in the S3 console doesn't stop reading."""
    storage = open_storage("s3://bucket/jobs/reviews", s3_client=fake_s3)
    job = make_job(storage)
    _save(storage, job, job.allocation.shared[0], labelled_values)
    storage.write_new("labels/ann/", b"")

    assert len(read_labels(storage, job, "ann")) == 1


def test_create_job_where_labels_exist_raises(storage, schema):
    """A new job isn't set up over labels left from an earlier job."""
    storage.write_new("labels/ann/old.json", b"{}")
    data = pd.DataFrame({"text": ["a"]})

    with pytest.raises(ValueError, match="already holds labels"):
        create_job(storage, data, "text", schema, {}, ["ann"], 0.0, 1)

    assert not storage.exists(JOB_KEY)


def test_read_labels_with_record_in_wrong_folder_raises(
    storage, make_job, labelled_values
):
    """A record in another labeller's folder is rejected."""
    job = make_job(storage)
    _save(storage, job, job.allocation.shared[0], labelled_values)
    (key,) = storage.list(LABELS_PREFIX)
    storage.write_new(key.replace("/ann/", "/ben/"), storage.read(key))

    with pytest.raises(ValueError, match="labels/ben/"):
        read_labels(storage, job)


def test_load_job_with_unknown_format_raises(tmp_path):
    """A job file from an unknown format version is rejected."""
    storage = open_storage(tmp_path)
    storage.write_new(JOB_KEY, b'{"format_version": 99}')

    with pytest.raises(ValueError, match="format version"):
        load_job(storage)


def test_rows_to_label_puts_unlabelled_rows_first(
    storage, make_job, labelled_values
):
    """Unlabelled rows come first, then rows with saved records."""
    job = make_job(storage)
    rows = job.allocation.rows_for("ann")
    _save(storage, job, rows[0], labelled_values)
    _save(storage, job, rows[2], {}, "skipped")
    latest = latest_labels(read_labels(storage, job))

    order = rows_to_label(job, "ann", latest)

    assert order == [rows[1], *rows[3:], rows[0], rows[2]]


@pytest.mark.parametrize(
    ("after", "expected"),
    [(None, "b"), ("b", "d"), ("d", "b"), ("missing", "b")],
)
def test_next_unlabelled_wraps_round(make_record, after, expected):
    """The next unlabelled row is found after the current one, wrapping."""
    latest = latest_labels(
        [make_record(row, "ann", {}, "skipped") for row in ["a", "c"]]
    )

    assert next_unlabelled(["a", "b", "c", "d"], "ann", latest, after) == (
        expected
    )


def test_next_unlabelled_when_all_done_is_none(make_record):
    """There is no next row once every row has a record."""
    latest = latest_labels([make_record("a", "ann", {}, "skipped")])

    assert next_unlabelled(["a"], "ann", latest, "a") is None
