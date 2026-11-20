import ast
import base64
import io
import math
from dataclasses import dataclass

import numpy as np
from flask import Flask, render_template, request
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

app = Flask(__name__)

Polynomial = tuple[float, float, float]
MAX_EXPRESSION_LENGTH = 200
MAX_COEFFICIENT = 1e100


class ExpressionError(ValueError):
    """Raised when an input is not a supported polynomial expression."""


@dataclass(frozen=True)
class IntersectionResult:
    A: float
    B: float
    C: float
    D: float | None
    status: str
    points: list[tuple[float, float]]


def _validate_polynomial(coefficients: Polynomial) -> Polynomial:
    if not all(math.isfinite(value) for value in coefficients):
        raise ExpressionError("The expression produces a number that is too large.")
    if any(abs(value) > MAX_COEFFICIENT for value in coefficients):
        raise ExpressionError("Please use smaller coefficients.")
    return coefficients


def _add(left: Polynomial, right: Polynomial) -> Polynomial:
    return _validate_polynomial(tuple(a + b for a, b in zip(left, right)))


def _multiply(left: Polynomial, right: Polynomial) -> Polynomial:
    result = [0.0, 0.0, 0.0]
    for left_degree, left_value in enumerate(left):
        for right_degree, right_value in enumerate(right):
            if left_value == 0 or right_value == 0:
                continue
            degree = left_degree + right_degree
            if degree > 2:
                raise ExpressionError("Only expressions of degree 2 or lower are supported.")
            result[degree] += left_value * right_value
    return _validate_polynomial(tuple(result))


def _parse_node(node: ast.AST) -> Polynomial:
    if (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and isinstance(node.value, (int, float))
    ):
        try:
            value = float(node.value)
        except OverflowError as exc:
            raise ExpressionError("Please use smaller coefficients.") from exc
        return _validate_polynomial((value, 0.0, 0.0))
    if isinstance(node, ast.Name) and node.id == "x":
        return (0.0, 1.0, 0.0)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        polynomial = _parse_node(node.operand)
        if isinstance(node.op, ast.USub):
            return tuple(-value for value in polynomial)
        return polynomial
    if isinstance(node, ast.BinOp):
        left = _parse_node(node.left)
        right = _parse_node(node.right)
        if isinstance(node.op, ast.Add):
            return _add(left, right)
        if isinstance(node.op, ast.Sub):
            return _add(left, tuple(-value for value in right))
        if isinstance(node.op, ast.Mult):
            return _multiply(left, right)
        if isinstance(node.op, ast.Div):
            if right[1] != 0 or right[2] != 0 or right[0] == 0:
                raise ExpressionError("Division is only supported by a non-zero constant.")
            return _validate_polynomial(tuple(value / right[0] for value in left))
        if isinstance(node.op, ast.Pow):
            exponent = right[0]
            if right[1] != 0 or right[2] != 0 or not exponent.is_integer() or exponent < 0:
                raise ExpressionError("Powers must be whole numbers from 0 to 2.")
            if exponent > 2:
                raise ExpressionError("Only expressions of degree 2 or lower are supported.")
            result: Polynomial = (1.0, 0.0, 0.0)
            for _ in range(int(exponent)):
                result = _multiply(result, left)
            return result
    raise ExpressionError(
        "Use numbers, x, +, -, *, division by constants, powers 0-2, and parentheses."
    )


def parse_expression(expression: str) -> Polynomial:
    """Convert a safe expression in x to (constant, linear, quadratic) coefficients."""
    if not expression or not expression.strip():
        raise ExpressionError("Enter a function expression.")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ExpressionError("Keep each expression under 200 characters.")
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError("That expression is not valid. Use explicit * for multiplication.") from exc
    return _parse_node(tree.body)


def evaluate(polynomial: Polynomial, x: float) -> float:
    constant, linear, quadratic = polynomial
    return quadratic * x * x + linear * x + constant


def find_intersections(first: Polynomial, second: Polynomial) -> IntersectionResult:
    first_constant, first_linear, first_quadratic = first
    second_constant, second_linear, second_quadratic = second
    A = first_quadratic - second_quadratic
    B = first_linear - second_linear
    C = first_constant - second_constant
    is_zero = lambda value: math.isclose(value, 0.0, abs_tol=1e-12)

    if is_zero(A) and is_zero(B):
        if is_zero(C):
            return IntersectionResult(A, B, C, None, "coincident", [])
        return IntersectionResult(A, B, C, None, "none", [])

    if is_zero(A):
        x_value = -C / B
        point = (x_value, evaluate(first, x_value))
        return IntersectionResult(A, B, C, None, "one", [point])

    discriminant = B * B - 4 * A * C
    if not math.isfinite(discriminant):
        raise ExpressionError("The coefficients are too large to calculate intersections.")
    if discriminant < -1e-12:
        return IntersectionResult(A, B, C, discriminant, "none", [])

    discriminant = max(discriminant, 0.0)
    root = math.sqrt(discriminant)
    x_values = [-B / (2 * A)] if is_zero(discriminant) else [
        (-B + root) / (2 * A),
        (-B - root) / (2 * A),
    ]
    points = [(x_value, evaluate(first, x_value)) for x_value in x_values]
    if not all(math.isfinite(value) for point in points for value in point):
        raise ExpressionError("The coefficients are too large to calculate intersections.")
    return IntersectionResult(A, B, C, discriminant, "one" if len(points) == 1 else "two", points)


def create_plot(first: Polynomial, second: Polynomial, points: list[tuple[float, float]]) -> str:
    x_limits = [-2.0, 4.0]
    if points:
        x_limits[0] = min(x_limits[0], min(x for x, _ in points))
        x_limits[1] = max(x_limits[1], max(x for x, _ in points))
    padding = 0.1 * (x_limits[1] - x_limits[0])
    x_values = np.linspace(x_limits[0] - padding, x_limits[1] + padding, 500)

    figure = Figure(figsize=(7, 4.5), tight_layout=True)
    axes = figure.subplots()
    axes.plot(x_values, first[2] * x_values**2 + first[1] * x_values + first[0], label="f₁(x)")
    axes.plot(x_values, second[2] * x_values**2 + second[1] * x_values + second[0], label="f₂(x)")
    if points:
        axes.scatter(
            [x for x, _ in points],
            [y for _, y in points],
            color="red",
            zorder=3,
            label="Intersection",
        )
    axes.set_title("Intersection of the functions")
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    axes.grid(alpha=0.3)
    axes.axhline(0, color="black", linewidth=0.5)
    axes.axvline(0, color="black", linewidth=0.5)
    axes.legend()

    image = io.BytesIO()
    FigureCanvasAgg(figure).print_png(image)
    return "data:image/png;base64," + base64.b64encode(image.getvalue()).decode("ascii")


@app.route("/", methods=["GET", "POST"])
def index():
    first_expression = request.form.get("first", "x^2 - 3*x + 2")
    second_expression = request.form.get("second", "x^2 - x")
    error = None
    result = None
    plot_url = None

    if request.method == "POST":
        try:
            first = parse_expression(first_expression)
            second = parse_expression(second_expression)
            result = find_intersections(first, second)
            plot_url = create_plot(first, second, result.points)
        except ExpressionError as exc:
            error = str(exc)

    return render_template(
        "index.html",
        first_expression=first_expression,
        second_expression=second_expression,
        result=result,
        plot_url=plot_url,
        error=error,
    )


if __name__ == "__main__":
    app.run()
