"""Streamlit app for labelling the items in a `LabellingProject`.

Run with ``laurium-label --project <root> --labeller <name>`` or
``streamlit run app.py -- --project <root> --labeller <name>``. The project
and labeller can also be set with the ``LAURIUM_LABEL_PROJECT`` and
``LAURIUM_LABEL_LABELLER`` environment variables.
"""

import argparse
import html
import os
import sys
from typing import Any

import pandas as pd
import streamlit as st

from laurium.labelling.cli import LABELLER_ENV, PROJECT_ENV
from laurium.labelling.project import ID_COLUMN, TEXT_COLUMN, LabellingProject
from laurium.labelling.schema import FieldSpec


def _settings() -> tuple[str | None, str | None]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--project")
    parser.add_argument("--labeller")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return (
        args.project or os.environ.get(PROJECT_ENV),
        args.labeller or os.environ.get(LABELLER_ENV),
    )


@st.cache_resource(show_spinner="Loading project...")
def _load_project(root: str) -> LabellingProject:
    return LabellingProject.load(root)


def _field_label(spec: FieldSpec) -> str:
    return spec.name + (" *" if spec.required else "")


def _yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def _field_widget(spec: FieldSpec, current: Any, key: str) -> Any:
    """Render an input widget for a field and return its value."""
    label, help_text = _field_label(spec), spec.description or None
    if spec.kind in ("choice", "boolean"):
        if spec.kind == "choice":
            options, fmt = list(spec.options), str
        else:
            options, fmt = [True, False], _yes_no
        index = next(
            (
                i
                for i, o in enumerate(options)
                if o == current and type(o) is type(current)
            ),
            None,
        )
        return st.radio(
            label,
            options,
            index=index,
            format_func=fmt,
            horizontal=len(options) <= 6,
            help=help_text,
            key=key,
        )
    if spec.kind == "multi_choice":
        # Use option positions as values so options that compare equal
        # (e.g. True and 1) remain distinct
        chosen = st.multiselect(
            label,
            range(len(spec.options)),
            default=[spec._option_index(v) for v in current or []],
            format_func=lambda i: str(spec.options[i]),
            help=help_text,
            key=key,
        )
        return [spec.options[i] for i in chosen]
    if spec.kind == "text":
        return st.text_area(
            label, value=current or "", help=help_text, key=key
        )
    return st.number_input(
        label,
        value=current,
        step=1 if spec.kind == "integer" else None,
        help=help_text,
        key=key,
    )


def _show_text(text: str) -> None:
    # Escape the text so it is displayed exactly as written, not rendered
    st.html(
        '<div style="white-space: pre-wrap; font-size: 1.1rem; '
        "padding: 1rem; border: 1px solid rgba(128,128,128,0.4); "
        f'border-radius: 0.5rem;">{html.escape(text)}</div>'
    )


def _first_unlabelled(items: pd.DataFrame, done: set[str]) -> int:
    for position, item_id in enumerate(items[ID_COLUMN]):
        if item_id not in done:
            return position
    return 0


def _go_to(position: int) -> None:
    st.session_state.position = position


def main() -> None:
    """Run the labelling app."""
    st.set_page_config(page_title="Laurium labelling", layout="wide")
    root, labeller = _settings()
    if not root:
        st.error(
            "No project given. Start the app with "
            "`laurium-label --project <path> --labeller <name>`."
        )
        st.stop()

    try:
        project = _load_project(root)
    except Exception as e:  # noqa: BLE001 - show any loading problem
        st.error(f"Could not load project at {root}: {e}")
        st.stop()

    if not labeller:
        st.error("No labeller given. Start the app with `--labeller <name>`.")
        st.stop()
    if labeller not in project.labellers:
        st.error(f"{labeller!r} is not a labeller on this project.")
        st.stop()

    if st.session_state.get("session") != (root, labeller):
        st.session_state.session = (root, labeller)
        st.session_state.queue = project.items_for(labeller)
        st.session_state.saves = 0
        st.session_state.pop("position", None)
    items: pd.DataFrame = st.session_state.queue
    n_items = len(items)
    if n_items == 0:
        st.info("You have no items to label in this project.")
        st.stop()
    labels = project.labels_for(labeller).set_index(ID_COLUMN)
    done = set(labels.index)

    if "position" not in st.session_state:
        st.session_state.position = _first_unlabelled(items, done)
    position = min(st.session_state.position, n_items - 1)

    with st.sidebar:
        st.header("Laurium labelling")
        st.caption(f"Labeller: **{labeller}**")
        n_skipped = int(labels["skipped"].sum())
        st.progress(len(done) / n_items, text=f"{len(done)} of {n_items} done")
        st.caption(f"{n_skipped} skipped")
        if project.instructions:
            with st.expander("Instructions", expanded=not done):
                st.markdown(project.instructions)
        st.session_state.jump = position + 1
        st.number_input(
            "Go to item",
            min_value=1,
            max_value=n_items,
            key="jump",
            on_change=lambda: _go_to(st.session_state.jump - 1),
        )
        st.button(
            "Next unlabelled",
            on_click=_go_to,
            args=(_first_unlabelled(items, done),),
            disabled=len(done) == n_items,
        )

    if len(done) == n_items:
        st.success("All items labelled - thank you! You can still edit them.")

    item = items.iloc[position]
    item_id = item[ID_COLUMN]
    existing = labels.loc[item_id] if item_id in done else None
    status = (
        "not yet labelled"
        if existing is None
        else ("skipped" if existing["skipped"] else "labelled")
    )
    st.subheader(f"Item {position + 1} of {n_items}")
    # Data is shown with st.text, never Markdown, so it can't render links
    # or images that would contact other sites
    st.text(f"ID: {item_id} · {status}")
    _show_text(item[TEXT_COLUMN])
    for col in project.display_columns:
        st.text(f"{col}: {item[col]}")

    # Keys include the labeller and a save counter so that forms are rebuilt
    # from saved values, never from another labeller's or a stale input
    prefix = f"{labeller}:{st.session_state.saves}:{item_id}"
    with st.form(key=f"{prefix}:form"):
        values = {
            spec.name: _field_widget(
                spec,
                None if existing is None else existing[spec.name],
                key=f"{prefix}:{spec.name}",
            )
            for spec in project.fields
        }
        comment = st.text_input(
            "Comment (optional)",
            value="" if existing is None else existing["comment"],
            key=f"{prefix}:comment",
        )
        save_col, skip_col = st.columns(2)
        save = save_col.form_submit_button(
            "Save and next", type="primary", width="stretch"
        )
        skip = skip_col.form_submit_button("Skip", width="stretch")

    if save or skip:
        try:
            project.save_label(
                labeller, item_id, values, skipped=skip, comment=comment
            )
        except ValueError as e:
            st.error(str(e))
        else:
            st.session_state.saves += 1
            _go_to(min(position + 1, n_items - 1))
            st.rerun()

    prev_col, next_col = st.columns(2)
    prev_col.button(
        "← Previous",
        on_click=_go_to,
        args=(position - 1,),
        disabled=position == 0,
        width="stretch",
    )
    next_col.button(
        "Next →",
        on_click=_go_to,
        args=(position + 1,),
        disabled=position == n_items - 1,
        width="stretch",
    )


if __name__ == "__main__":
    main()
