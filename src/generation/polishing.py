from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TypeAlias

from generation.arguments import bind_operator_arguments
from generation.catalog import (
    GenerationCatalog,
    OperatorDefinition,
    OperatorParameter,
)
from generation.formula import (
    Binary,
    Call,
    CallArgument,
    Expression,
    Literal,
    Prefix,
    formula_fingerprint,
    render_formula,
)
from generation.logic import prepare_formula_logic
from generation.unit_validation import find_coarse_unit_issues
from generation.validation import validate_formula


SINGLE_WINDOW_MUTATION = "single_window_mutation"
POLISHING_FAMILIES = (SINGLE_WINDOW_MUTATION,)

_Path: TypeAlias = tuple[str | int, ...]


@dataclass(frozen=True, slots=True)
class WindowMutationChange:
    location: str
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class WindowMutationLeaf:
    leaf_id: str
    formula_fingerprint: str
    family: str
    expression: Expression
    change: WindowMutationChange
    nearby: bool = False


@dataclass(frozen=True, slots=True)
class _WindowSite:
    path: _Path
    value: int
    # For a coupled parameter the edit covers the whole ratio. Each path
    # inside the ratio gets the new period plus its own fixed offset.
    ratio: Binary | None = None
    offsets: tuple[tuple[_Path, int], ...] = ()

    def edit(self, value: int) -> Expression:
        if self.ratio is None:
            return Literal(str(value), "integer")
        result: Expression = self.ratio
        for path, offset in self.offsets:
            result = _replace_at(result, path, Literal(str(value + offset), "integer"))
        return result


def _neighbors(days: int) -> tuple[int, ...]:
    if days <= 0:
        return ()
    step = max(1, (days + 5) // 10)
    return tuple(n for n in (days - step, days + step) if n > 0)


def iter_window_mutation_leaves(
    expression: Expression,
    catalog: GenerationCatalog,
    *,
    include_nearby: bool = False,
) -> Iterator[WindowMutationLeaf]:
    if not isinstance(catalog, GenerationCatalog):
        raise ValueError("polishing_catalog_invalid")
    parent_validation = validate_formula(expression, catalog)
    if not parent_validation.is_valid or find_coarse_unit_issues(expression, catalog):
        raise ValueError("polishing_parent_invalid")
    parent_logic = prepare_formula_logic(expression)
    # A leading negative weight normalizes to a different tree that writes the same.
    if parent_logic.issue is not None or render_formula(parent_logic.expression) != render_formula(expression):
        return

    windows = catalog.window_values()
    if not windows:
        return
    used_fingerprints: set[str] = set()
    # Generate catalog edits first so an identical neighbor never gets two
    # places. SC repair verification deliberately uses only the catalog.
    for nearby in ((False, True) if include_nearby else (False,)):
        for site in _window_sites(expression, catalog, linked=nearby):
            choices = _neighbors(site.value) if nearby else windows
            for value in choices:
                if value == site.value or (nearby and site.ratio is None and value in windows):
                    continue
                replacement = site.edit(value)
                transformed = _replace_at(expression, site.path, replacement)
                prepared = _prepare_leaf(transformed, catalog)
                if prepared is None:
                    continue
                fingerprint = formula_fingerprint(prepared)
                if fingerprint in used_fingerprints:
                    continue
                used_fingerprints.add(fingerprint)
                yield WindowMutationLeaf(
                    leaf_id=f"{SINGLE_WINDOW_MUTATION}:{fingerprint}",
                    formula_fingerprint=fingerprint,
                    family=SINGLE_WINDOW_MUTATION,
                    expression=prepared,
                    change=WindowMutationChange(
                        location=_render_location(site.path),
                        before=render_formula(site.ratio) if site.ratio else str(site.value),
                        after=render_formula(replacement),
                    ),
                    nearby=nearby,
                )


_FILL_OPERATORS = frozenset({"ts_backfill", "group_backfill"})


def _paired_period(ratio: Binary, catalog: GenerationCatalog, path: _Path) -> _WindowSite | None:
    """Recognize a template locally, even inside an unrelated outer expression."""
    left, right = ratio.left, ratio.right
    left_path: _Path = ("left",)
    if isinstance(left, Prefix) and left.operator == "-":
        left, left_path = left.operand, left_path + ("operand",)
    deviation = isinstance(left, Binary) and left.operator == "-"
    if deviation:
        source = left.left
        left, left_path = left.right, left_path + ("right",)
    if not isinstance(left, Call) or not isinstance(right, Call):
        return None
    # Bind only actual window arguments, preserving named argument positions.
    periods = []
    for call, prefix in ((left, left_path), (right, ("right",))):
        operator = catalog.operator(call.operator)
        if operator is None or len(call.arguments) != 2:
            return None
        bound = _bind_arguments(call, operator)
        if len(bound) != 2 or {p.kind for p, _, _ in bound} != {"expr", "window"}:
            return None
        series, = (arg for p, arg, _ in bound if p.kind == "expr")
        (days, index), = ((_integer_value(arg), i) for p, arg, i in bound if p.kind == "window")
        if days is None or days <= 0:
            return None
        periods.append((series, days, prefix + (index,)))
    (x, a, first), (y, b, second) = periods
    if deviation:
        if (left.operator, right.operator) == ("ts_mean", "ts_std_dev") and x == y == source and a == b:
            return _WindowSite(path, a, ratio, ((first, 0), (second, 0)))
    elif left.operator == right.operator == "ts_delay" and x == y and a < b:
        # Momentum keeps its skip and varies only the measured span.
        return _WindowSite(path, b - a, ratio, ((second, a),))
    elif ((left.operator, right.operator) == ("ts_delta", "ts_mean") and b == a + 1
          and isinstance(y, Call) and y.operator == "abs" and len(y.arguments) == 1
          and y.arguments[0].value == x):
        return _WindowSite(path, a, ratio, ((first, 0), (second, 1)))
    return None


def _window_sites(
    expression: Expression,
    catalog: GenerationCatalog,
    *,
    path: _Path = (),
    linked: bool = False,
) -> Iterator[_WindowSite]:
    if isinstance(expression, Call):
        operator = catalog.operator(expression.operator)
        # A fill lookback only matters on days with missing data: ts_backfill(x,5) and
        # ts_backfill(x,22) backtested alike (correlation 0.996-1.000, five times on 10-23).
        if operator is not None and expression.operator not in _FILL_OPERATORS:
            for parameter, value, argument_index in _bind_arguments(
                expression,
                operator,
            ):
                if parameter.kind == "window":
                    integer = _integer_value(value)
                    if integer is not None:
                        yield _WindowSite(path + (argument_index,), integer)
        for index, argument in enumerate(expression.arguments):
            yield from _window_sites(
                argument.value,
                catalog,
                path=path + (index,),
                linked=linked,
            )
        return
    if isinstance(expression, Binary):
        if linked and expression.operator == "/":
            paired = _paired_period(expression, catalog, path)
            if paired is not None:
                yield paired
                return
        yield from _window_sites(
            expression.left,
            catalog,
            path=path + ("left",),
            linked=linked,
        )
        yield from _window_sites(
            expression.right,
            catalog,
            path=path + ("right",),
            linked=linked,
        )
        return
    if isinstance(expression, Prefix):
        yield from _window_sites(
            expression.operand,
            catalog,
            path=path + ("operand",),
            linked=linked,
        )


def _bind_arguments(
    call: Call,
    operator: OperatorDefinition,
) -> tuple[tuple[OperatorParameter, Expression, int], ...]:
    binding = bind_operator_arguments(
        operator.parameters,
        tuple(argument.name for argument in call.arguments),
    )
    return tuple(
        (
            assignment.parameter,
            call.arguments[assignment.argument_index].value,
            assignment.argument_index,
        )
        for assignment in binding.assignments
    )


def _prepare_leaf(
    expression: Expression,
    catalog: GenerationCatalog,
) -> Expression | None:
    validation = validate_formula(expression, catalog)
    if not validation.is_valid or find_coarse_unit_issues(expression, catalog):
        return None
    logic = prepare_formula_logic(expression)
    if logic.issue is not None:
        return None
    prepared_validation = validate_formula(logic.expression, catalog)
    if not prepared_validation.is_valid or find_coarse_unit_issues(
        logic.expression,
        catalog,
    ):
        return None
    return logic.expression


def _replace_at(
    expression: Expression,
    path: _Path,
    replacement: Expression,
) -> Expression:
    if not path:
        return replacement
    head, *tail = path
    remaining = tuple(tail)
    if isinstance(expression, Binary) and head == "left":
        return Binary(
            expression.operator,
            _replace_at(expression.left, remaining, replacement),
            expression.right,
        )
    if isinstance(expression, Binary) and head == "right":
        return Binary(
            expression.operator,
            expression.left,
            _replace_at(expression.right, remaining, replacement),
        )
    if isinstance(expression, Prefix) and head == "operand":
        return Prefix(
            expression.operator,
            _replace_at(expression.operand, remaining, replacement),
        )
    if isinstance(expression, Call) and isinstance(head, int):
        arguments = list(expression.arguments)
        argument = arguments[head]
        arguments[head] = CallArgument(
            _replace_at(argument.value, remaining, replacement),
            name=argument.name,
        )
        return Call(expression.operator, tuple(arguments))
    raise ValueError("polishing_path_invalid")


def _integer_value(expression: Expression) -> int | None:
    if isinstance(expression, Literal) and expression.kind == "integer":
        try:
            return int(expression.value)
        except ValueError:
            return None
    if (
        isinstance(expression, Prefix)
        and expression.operator in {"+", "-"}
        and isinstance(expression.operand, Literal)
        and expression.operand.kind == "integer"
    ):
        try:
            value = int(expression.operand.value)
        except ValueError:
            return None
        return value if expression.operator == "+" else -value
    return None


def _render_location(path: _Path) -> str:
    location = "formula"
    for part in path:
        if isinstance(part, int):
            location += f".arguments[{part}]"
        else:
            location += f".{part}"
    return location
