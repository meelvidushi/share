from __future__ import annotations

from kernel_sdk import KernelSpec, LocalNodeMetadata, ResolvedComponentNode
from kernels.flat_prompt.rendering import render_component_tree_markdown


def _node(
    component_id: str,
    *,
    purpose: str = "",
    children: list[ResolvedComponentNode] | None = None,
) -> ResolvedComponentNode:
    return ResolvedComponentNode(
        component_id=component_id,
        major_version=1,
        minor_version=0,
        save_version=0,
        name=component_id,
        purpose=purpose,
        kernel=KernelSpec(kind="flat_prompt"),
        local_metadata=LocalNodeMetadata(node_id=component_id),
        children=children or [],
    )


def test_no_placeholder_text_is_rendered() -> None:
    markdown = render_component_tree_markdown(
        _node("component.root", children=[_node("component.child")])
    )

    assert "No instructions provided." not in markdown
    assert "No purpose provided." not in markdown
    assert "Instructions" not in markdown
    assert "- purpose:" not in markdown
    assert "## Component root.1: component.child" in markdown


def test_provided_purpose_is_rendered() -> None:
    markdown = render_component_tree_markdown(
        _node("component.root", purpose="Root purpose")
    )

    assert "- purpose: Root purpose" in markdown
    assert "## Purpose\nRoot purpose" in markdown
