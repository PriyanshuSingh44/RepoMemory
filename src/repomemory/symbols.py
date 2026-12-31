"""Extract declarations without executing the project or dropping unparsed code."""

from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate

import tree_sitter_typescript
from tree_sitter import Language, Parser, Query, QueryCursor


SUFFIXES = (".ts", ".mts", ".cts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
MAX_BODY_SPANS = 64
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
    data = content.encode("utf8")
    tree = Parser(language).parse(data)
    nodes = QueryCursor(query).captures(tree.root_node).get("declaration", ())
    bodies = []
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
        if kind in ("method", "function"):
            target = node.child_by_field_name("value") if node.type == "variable_declarator" else node
            body = target.child_by_field_name("body")
            if body and not node.has_error:
                bodies.append((body.start_byte, body.end_byte, symbol, kind))
    if bodies:
        _attach_bodies(chunks, data, bodies)


def _attach_bodies(chunks, data, bodies):
    """Clip UTF-8 byte ranges to the actual stripped text of each overlapping window."""
    lines = list(accumulate(map(len, data.splitlines(keepends=True)), initial=0))
    if chunks[-1]["end_line"] >= len(lines):
        return  # Python splitlines can also break on Unicode separators.
    ends = [lines[c["end_line"]] for c in chunks]
    windows = []
    for chunk, end in zip(chunks, ends):
        text = chunk["text"].encode("utf8")
        offset = data.find(text, lines[chunk["start_line"] - 1], end)
        windows.append((offset, offset + len(text)))
    for start, end, name, kind in bodies:
        i = bisect_right(ends, start)
        while i < len(chunks) and lines[chunks[i]["start_line"] - 1] < end:
            offset, limit = windows[i]
            if 0 <= offset < end and start < limit:
                spans = chunks[i].setdefault("bodies", [])
                if spans is not None:
                    if len(spans) == MAX_BODY_SPANS:
                        # Never guess from a partial list of owners in dense/minified code.
                        chunks[i]["bodies"] = None
                    else:
                        spans.append((max(0, start - offset), min(end, limit) - offset, name, kind))
            i += 1
