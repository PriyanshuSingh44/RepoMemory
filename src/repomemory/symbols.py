"""Extract declarations without executing the project or dropping unparsed code."""

from functools import lru_cache

import tree_sitter_typescript
from tree_sitter import Language, Parser, Query, QueryCursor


SUFFIXES = (".ts", ".mts", ".cts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
KINDS = {
    "class_declaration": "class",
    "abstract_class_declaration": "class",
    "interface_declaration": "interface",
    "type_alias_declaration": "type",
    "enum_declaration": "enum",
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "method_definition": "method",
}


@lru_cache(maxsize=2)
def grammar(jsx):
    module = tree_sitter_typescript
    language = Language(module.language_tsx() if jsx else module.language_typescript())
    patterns = [f"({kind}) @declaration" for kind in KINDS]
    patterns.append("""
        (variable_declarator name: (identifier)
            value: [(arrow_function) (function_expression)]) @declaration
    """)
    return language, Query(language, "\n".join(patterns))


def annotate(chunks, content, path):
    """Attach each declaration to one covering window, including in overlapping regions."""
    if not chunks:
        return
    language, query = grammar(path.lower().endswith((".tsx", ".jsx", ".js", ".mjs", ".cjs")))
    tree = Parser(language).parse(content.encode("utf8"))
    nodes = QueryCursor(query).captures(tree.root_node).get("declaration", ())
    index = 0
    for node in sorted(nodes, key=lambda n: n.start_byte):
        name = node.child_by_field_name("name")
        if not name or name.is_missing or name.type == "computed_property_name":
            continue
        symbol = name.text.decode("utf8")
        kind = KINDS.get(node.type, "function")
        if kind == "method":
            if node.parent.type != "class_body":
                continue
            owner = node.parent.parent.child_by_field_name("name")
            if owner:
                symbol = f"{owner.text.decode('utf8')}.{symbol}"
        line = name.start_point.row + 1
        while index + 1 < len(chunks) and chunks[index + 1]["start_line"] <= line:
            index += 1
        chunk = chunks[index]
        if chunk["start_line"] <= line <= chunk["end_line"]:
            chunk.setdefault("declarations", []).append((symbol, kind, line))
