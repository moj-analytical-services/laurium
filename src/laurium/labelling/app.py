"""Streamlit app where a person labels the texts assigned to them.

Start the app with the ``laurium-label`` command::

    laurium-label <project-path>

The app finds the labeller from their AWS identity with
``laurium.labelling.identity.get_current_labeller``. Tests replace that
function to run the app as a fake labeller.

For a local project folder, the labeller can be given by hand instead::

    laurium-label --labeller demo_user ./laurium-labelling-demo

The functions in this module that do not start with an underscore are pure
helpers. The Streamlit page is built in ``main``.
"""

import sys
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, NoReturn

import pandas as pd
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

from laurium.labelling import identity, labels, storage
from laurium.labelling.fields import FieldSpec, LiteralValue

MAX_RADIO_OPTIONS = 6

_PROJECT = "labelling_project"
_LABELS = "labelling_labels"
_POSITION = "labelling_position"
_SAVED = "labelling_saved"


@dataclass(frozen=True)
class FormDefaults:
    """Starting values for the labelling form of one item.

    Attributes
    ----------
    values : dict[str, Any]
        Maps field names to a starting value, or None if there is none.
    skipped : bool
        Starting value of the "Unsure / skip" checkbox.
    note : str
        Starting value of the note.
    """

    values: dict[str, Any]
    skipped: bool
    note: str


@dataclass(frozen=True)
class LoadedProject:
    """Project data that does not change while the app runs.

    Attributes
    ----------
    project_path : str
        The project folder or ``s3://`` path.
    labeller : str
        The current labeller.
    config : storage.ProjectConfig
        The project settings.
    assignment : pd.DataFrame
        The texts assigned to the labeller, in labelling order.
    """

    project_path: str
    labeller: str
    config: storage.ProjectConfig
    assignment: pd.DataFrame


@dataclass(frozen=True)
class AppArgs:
    """The script arguments of the app.

    Attributes
    ----------
    project_path : str
        The project folder or ``s3://`` path.
    labeller : str or None
        The labeller name given with ``--labeller``, or None if the
        labeller must be found from the AWS identity.
    """

    project_path: str
    labeller: str | None


def parse_app_args(argv: list[str]) -> AppArgs:
    """Read the project path and optional labeller from the arguments.

    The arguments have the form ``<project-path> [--labeller NAME]``.

    Parameters
    ----------
    argv : list[str]
        The script arguments, for example ``sys.argv``. The first item is
        the script name.

    Returns
    -------
    AppArgs
        The project path and the labeller name, if one was given.

    Raises
    ------
    ValueError
        If no project path is given, the other arguments are not known, or
        a labeller is given for an S3 project or has a bad name.
    """
    if len(argv) < 2:
        raise ValueError(
            "No project path was given. Start the app with "
            "'laurium-label <project-path>'."
        )
    project_path, rest = argv[1], argv[2:]
    if rest and (len(rest) != 2 or rest[0] != "--labeller"):
        raise ValueError(
            f"Unknown app arguments {rest}. "
            "Use '<project-path> [--labeller NAME]'."
        )
    labeller = rest[1] if rest else None
    if labeller is not None:
        identity.check_labeller_override(project_path, labeller)
    return AppArgs(project_path=project_path, labeller=labeller)


def to_python(value: Any) -> Any:
    """Convert a stored value to a plain Python value.

    Parameters
    ----------
    value : Any
        A value from a pandas table. It can be a NumPy scalar or a
        missing value.

    Returns
    -------
    Any
        None for missing values, otherwise a plain Python value.
    """
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return None
    return value.item() if hasattr(value, "item") else value


def match_option(
    value: Any, options: Iterable[LiteralValue]
) -> LiteralValue | None:
    """Find the option that is equal to a stored value.

    Stored values can have a different type from the options. For example
    an option ``1`` can be read back as ``1.0`` or as a NumPy integer.

    Parameters
    ----------
    value : Any
        The stored value.
    options : Iterable of bool, int, float or str
        The allowed values.

    Returns
    -------
    bool, int, float, str or None
        The matching option, or None if the value is missing or does not
        match any option. Booleans only match booleans.
    """
    native = to_python(value)
    matches = [
        option
        for option in options
        if native is not None
        and isinstance(option, bool) == isinstance(native, bool)
        and option == native
    ]
    return matches[0] if matches else None


def labelled_ids(label_table: pd.DataFrame) -> set[Any]:
    """Return the ids that have a saved label.

    Parameters
    ----------
    label_table : pd.DataFrame
        A label table.

    Returns
    -------
    set
        The ids, as plain Python values.
    """
    return {to_python(item_id) for item_id in label_table["id"].tolist()}


def next_unlabelled_position(
    item_ids: list[Any], done_ids: set[Any], start: int = 0
) -> int | None:
    """Find the position of the next item without a label.

    Parameters
    ----------
    item_ids : list
        The item ids, in labelling order.
    done_ids : set
        The ids that already have a label.
    start : int, optional
        The first position to check. The search goes to the end of the
        list and then continues from the beginning. Default is 0.

    Returns
    -------
    int or None
        The position, or None if every item has a label.
    """
    count = len(item_ids)
    order = [(start + step) % count for step in range(count)]
    found = [
        position for position in order if item_ids[position] not in done_ids
    ]
    return found[0] if found else None


def find_label(
    label_table: pd.DataFrame, item_id: Any
) -> dict[str, Any] | None:
    """Return the saved label for one item.

    Parameters
    ----------
    label_table : pd.DataFrame
        A label table for one labeller.
    item_id : Any
        The item id.

    Returns
    -------
    dict or None
        The label row, or None if the item has no label.
    """
    rows = label_table.loc[label_table["id"] == item_id]
    return None if rows.empty else rows.iloc[0].to_dict()


def _default_value(spec: FieldSpec, value: Any) -> Any:
    if spec.kind == "literal":
        return match_option(value, spec.values or [])
    if spec.kind == "bool":
        return match_option(value, [True, False])
    return to_python(value)


def form_defaults(
    specs: list[FieldSpec], label: dict[str, Any] | None
) -> FormDefaults:
    """Build the starting form values for one item.

    Parameters
    ----------
    specs : list[FieldSpec]
        The field specs.
    label : dict or None
        The saved label row for the item, or None if there is none.

    Returns
    -------
    FormDefaults
        Empty values for a new item, or the saved values when editing.
    """
    row = label or {}
    return FormDefaults(
        values={
            spec.name: _default_value(spec, row.get(spec.name))
            for spec in specs
        },
        skipped=bool(to_python(row.get("skipped")) or False),
        note=to_python(row.get("note")) or "",
    )


def missing_fields(
    specs: list[FieldSpec], values: dict[str, Any]
) -> list[str]:
    """List the fields that have no value.

    Parameters
    ----------
    specs : list[FieldSpec]
        The field specs.
    values : dict[str, Any]
        Maps field names to the values from the form.

    Returns
    -------
    list[str]
        Names of fields that are None or blank text, in spec order.
    """
    return [
        spec.name
        for spec in specs
        if values.get(spec.name) is None
        or (
            isinstance(values.get(spec.name), str)
            and not values[spec.name].strip()
        )
    ]


def _clean_value(spec: FieldSpec, value: Any) -> Any:
    if value is None:
        return None
    if spec.kind == "int":
        return int(value)
    if spec.kind == "float":
        return float(value)
    return value


def clean_values(
    specs: list[FieldSpec], values: dict[str, Any]
) -> dict[str, Any]:
    """Convert form values to the field types.

    Parameters
    ----------
    specs : list[FieldSpec]
        The field specs.
    values : dict[str, Any]
        Maps field names to the values from the form.

    Returns
    -------
    dict[str, Any]
        The values, with numbers converted to ``int`` or ``float``.
    """
    return {
        spec.name: _clean_value(spec, values.get(spec.name)) for spec in specs
    }


def _option_index(options: list[Any], value: Any) -> int | None:
    return None if value is None else options.index(value)


def _field_widget(spec: FieldSpec, default: Any, key: str) -> Any:
    """Show the form widget for one field and return its value."""
    help_text = spec.description or None
    if spec.kind in ("literal", "bool"):
        options: list[Any] = (
            list(spec.values or [])
            if spec.kind == "literal"
            else [True, False]
        )
        format_func = (
            (lambda option: "Yes" if option else "No")
            if spec.kind == "bool"
            else str
        )
        widget = st.selectbox if len(options) > MAX_RADIO_OPTIONS else st.radio
        return widget(
            spec.name,
            options,
            index=_option_index(options, default),
            format_func=format_func,
            help=help_text,
            key=key,
        )
    if spec.kind == "str":
        return st.text_area(
            spec.name, value=default or "", help=help_text, key=key
        )
    if spec.kind == "int":
        return st.number_input(
            spec.name, value=default, step=1, help=help_text, key=key
        )
    return st.number_input(
        spec.name,
        value=None if default is None else float(default),
        help=help_text,
        key=key,
    )


def _stop_with_error(message: str) -> NoReturn:
    st.error(message)
    st.stop()


def _load_project() -> LoadedProject:
    """Load the project once per browser session."""
    if _PROJECT in st.session_state:
        return st.session_state[_PROJECT]
    try:
        args = parse_app_args(sys.argv)
    except ValueError as error:
        _stop_with_error(str(error))
    project_path = args.project_path
    try:
        labeller = (
            args.labeller
            if args.labeller is not None
            else identity.get_current_labeller()
        )
    except (ValueError, BotoCoreError, ClientError) as error:
        _stop_with_error(f"Could not find who you are. {error}")
    try:
        config = storage.load_config(project_path)
        assignment = storage.load_assignment(project_path, config, labeller)
        label_table = storage.load_labeller_labels(
            project_path, config, labeller
        )
    except FileNotFoundError:
        _stop_with_error(f"No labelling project was found at {project_path}.")
    except (ValueError, BotoCoreError, ClientError) as error:
        _stop_with_error(f"Could not open the labelling project. {error}")
    loaded = LoadedProject(project_path, labeller, config, assignment)
    start = next_unlabelled_position(
        assignment["id"].tolist(), labelled_ids(label_table)
    )
    st.session_state[_PROJECT] = loaded
    st.session_state[_LABELS] = label_table
    st.session_state[_POSITION] = 0 if start is None else start
    return loaded


def _move(step: int, total: int) -> None:
    position = st.session_state[_POSITION] + step
    st.session_state[_POSITION] = min(max(position, 0), total - 1)


def _show_navigation(position: int, total: int) -> None:
    previous_column, next_column, jump_column = st.columns(3)
    previous_column.button(
        "Previous",
        key="previous",
        on_click=_move,
        args=(-1, total),
        disabled=position == 0,
    )
    next_column.button(
        "Next",
        key="next",
        on_click=_move,
        args=(1, total),
        disabled=position == total - 1,
    )
    with jump_column.form("jump_form", border=False):
        target = st.number_input(
            "Go to item number",
            min_value=1,
            max_value=total,
            value=position + 1,
            step=1,
            key=f"jump_{position}",
        )
        if st.form_submit_button("Go", key="go"):
            st.session_state[_POSITION] = int(target) - 1
            st.rerun()


def _show_item(item: pd.Series, context_columns: list[str]) -> None:
    with st.container(border=True):
        st.text(str(item["text"]))
    for column in context_columns:
        st.caption(column)
        st.text(str(to_python(item[column])))


def _save(
    project: LoadedProject,
    item_id: Any,
    values: dict[str, Any],
    skipped: bool,
    note: str,
) -> None:
    """Check and save one label, then move to the next unlabelled item."""
    specs = project.config.fields
    missing = [] if skipped else missing_fields(specs, values)
    if missing:
        _stop_with_error(
            f"Please fill in these fields: {', '.join(missing)}. "
            "Or tick 'Unsure / skip'."
        )
    try:
        # Read the file again, so labels saved in another browser session
        # are not lost.
        current_labels = storage.load_labeller_labels(
            project.project_path, project.config, project.labeller
        )
        new_labels = labels.upsert_label(
            current_labels,
            specs,
            item_id,
            project.labeller,
            clean_values(specs, values),
            skipped,
            note,
            pd.Timestamp.now(tz="UTC"),
        )
        storage.save_labeller_labels(
            project.project_path, project.config, project.labeller, new_labels
        )
    except ValueError as error:
        _stop_with_error(f"The label is not valid. {error}")
    except (OSError, BotoCoreError, ClientError) as error:
        _stop_with_error(f"Could not save the label. {error}")
    item_ids = project.assignment["id"].tolist()
    position = st.session_state[_POSITION]
    following = next_unlabelled_position(
        item_ids, labelled_ids(new_labels), (position + 1) % len(item_ids)
    )
    st.session_state[_LABELS] = new_labels
    st.session_state[_POSITION] = position if following is None else following
    st.session_state[_SAVED] = True
    st.rerun()


def main() -> None:
    """Build the labelling page."""
    st.set_page_config(page_title="Laurium labelling")
    st.title("Laurium labelling")
    project = _load_project()
    assignment = project.assignment
    total = len(assignment)
    if total == 0:
        st.info("No texts are assigned to you in this project.")
        st.stop()
    if st.session_state.pop(_SAVED, False):
        st.toast("Label saved.")

    label_table = st.session_state[_LABELS]
    position = st.session_state[_POSITION]
    done = len(labelled_ids(label_table) & set(assignment["id"].tolist()))
    st.caption(f"Labeller: {project.labeller}")
    st.markdown(
        f"**Item {position + 1} of {total}** - {done} of {total} labelled"
    )
    st.progress(done / total)
    if done == total:
        st.success(
            "All items are labelled. You can still go back and change them."
        )
    _show_navigation(position, total)

    item = assignment.iloc[position]
    item_id = to_python(item["id"])
    _show_item(item, project.config.context_columns)

    specs = project.config.fields
    defaults = form_defaults(specs, find_label(label_table, item_id))
    with st.form(f"label_form_{position}"):
        values = {
            spec.name: _field_widget(
                spec, defaults.values[spec.name], f"{position}:{spec.name}"
            )
            for spec in specs
        }
        skipped = st.checkbox(
            "Unsure / skip", value=defaults.skipped, key=f"{position}:skipped"
        )
        note = st.text_area(
            "Note (optional)", value=defaults.note, key=f"{position}:note"
        )
        submitted = st.form_submit_button("Save", key="save")
    if submitted:
        _save(project, item_id, values, skipped, note)


if __name__ == "__main__":
    main()
