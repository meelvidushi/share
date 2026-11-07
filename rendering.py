from __future__ import annotations

import json
from typing import Any

from kernel_sdk import FlatPromptConfig, ResolvedComponentNode


def render_component_tree_markdown(node: ResolvedComponentNode) -> str:
    """
    Render `node`'s subtree as the synthetic markdown view bound to `bindings.component_tree`.

    Parameters
    ----------
    node: ResolvedComponentNode
        Subtree root rendered into the prompt
    """
    lines: list[str] = []
    _render_node(node, lines, depth=0, path="root")
    return "\n".join(lines).strip()


def _render_node(
    node: ResolvedComponentNode, lines: list[str], *, depth: int, path: str
) -> None:
    """
    Append one node's markdown block plus a recursive call for every direct child.

    Parameters
    ----------
    node: ResolvedComponentNode
        Node being rendered
    lines: list[str]
        Accumulator extended in place
    depth: int
        Depth from the rendered root (root == 0)
    path: str
        Dot-segmented position path for this node (root, root.1, root.1.2, …)
    """
    heading = "#" * (depth + 1)
    child_heading = "#" * (depth + 2)

    local_metadata = getattr(node, "local_metadata", None)
    label = (
        getattr(local_metadata, "label", None)
        or getattr(node, "name", None)
        or getattr(node, "component_id", "unknown")
    )

    children = getattr(node, "children", None) or []
    purpose = getattr(node, "purpose", None)

    lines.extend(
        [
            f"{heading} Component {path}: {label}",
            f"- depth: {depth}",
            f"- component_id: `{getattr(node, 'component_id', 'unknown')}`",
            f"- direct_child_count: {len(children)}",
        ]
    )
    # An empty purpose is left out rather than filled with a placeholder the model would read as content.
    if purpose:
        lines.append(f"- purpose: {purpose}")

    if children:
        lines.append("- direct_children_in_order:")
        for index, child in enumerate(children, start=1):
            child_local_metadata = getattr(child, "local_metadata", None)
            child_label = (
                getattr(child_local_metadata, "label", None)
                or getattr(child, "name", None)
                or getattr(child, "component_id", "unknown")
            )
            lines.append(
                f"  {index}. `{getattr(child, 'component_id', 'unknown')}` -- {child_label}"
            )
    else:
        lines.append("- direct_children_in_order: []")

    inline_body = _inline_component_body(node) if depth > 0 else ""
    if inline_body:
        lines.extend(["", f"{child_heading} Evaluation Body", inline_body])
    elif node.purpose:
        lines.extend(["", f"{child_heading} Purpose", node.purpose])

    output_schema = getattr(node, "output_schema", None)
    if output_schema:
        lines.extend(["", f"{child_heading} Output Contract"])
        lines.append("This component's `output` object must match this contract:")
        lines.append(
            f"```json\n{json.dumps(output_schema, indent=2, sort_keys=True)}\n```"
        )

    combinator = getattr(node, "combinator", None)
    if combinator:
        lines.extend(["", f"{child_heading} Child Aggregation / Combinator"])
        lines.extend(_render_combinator(combinator))

    for index, child in enumerate(children, start=1):
        lines.append("")
        _render_node(child, lines, depth=depth + 1, path=f"{path}.{index}")


def _inline_component_body(node: ResolvedComponentNode) -> str:
    """Return the component-owned inline evaluation body rendered inline by the parent."""
    config = node.kernel.config if node.kernel else None
    if not isinstance(config, dict):
        return ""
    body = FlatPromptConfig.model_validate(config).inline_evaluation_body
    return body.strip() if body else ""


def _render_combinator(combinator: Any) -> list[str]:
    """Render a combinator spec as a list of markdown lines describing aggregation semantics."""
    kind = getattr(combinator, "kind", None)
    short_circuit = bool(getattr(combinator, "short_circuit", False))

    if kind == "builtin":
        operator = getattr(combinator, "operator", "")
        meaning = (
            "All direct child results must support the parent outcome."
            if operator == "all_true"
            else "At least one direct child result may support the parent outcome."
            if operator == "any_true"
            else "Apply this built-in operator to the direct child outputs."
        )
        return [
            "- type: built-in",
            f"- operator: `{operator}`",
            f"- short_circuit: {str(short_circuit).lower()}",
            f"- meaning: {meaning}",
            "- scope: combine only this component's direct child outputs; do not aggregate grandchildren except through their parent child result.",
        ]

    if kind == "prompt":
        return [
            "- type: prompt-defined",
            f"- short_circuit: {str(short_circuit).lower()}",
            "- scope: combine only this component's direct child outputs; do not aggregate grandchildren except through their parent child result.",
            "- instructions:",
            _indent(
                getattr(combinator, "instructions", None)
                or "Use the component instructions to combine direct child outputs.",
                "  ",
            ),
        ]

    if hasattr(combinator, "model_dump"):
        return [
            "```json",
            json.dumps(
                combinator.model_dump(mode="json", by_alias=True),
                indent=2,
                sort_keys=True,
            ),
            "```",
        ]
    return [str(combinator)]


def _indent(text: str, prefix: str) -> str:
    """Indent every line of `text` by `prefix`, preserving empty lines without trailing whitespace."""
    return "\n".join(
        f"{prefix}{line}" if line else prefix.rstrip() for line in text.splitlines()
    )
