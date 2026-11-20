import unittest

from app import app, find_intersections, parse_expression


class PolynomialParsingTests(unittest.TestCase):
    def test_parses_quadratic_expression_and_caret_power(self):
        self.assertEqual(parse_expression("x^2 - 3*x + 2"), (2.0, -3.0, 1.0))

    def test_parses_parentheses_and_constant_division(self):
        self.assertEqual(parse_expression("(x + 1)^2 / 2"), (0.5, 1.0, 0.5))

    def test_rejects_unsupported_or_unsafe_expressions(self):
        for expression in ("x^3", "x / (x + 1)", "__import__('os')", "x + unknown"):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    parse_expression(expression)


class IntersectionTests(unittest.TestCase):
    def test_linear_difference_returns_intersection_and_no_discriminant(self):
        result = find_intersections(
            parse_expression("x^2 - 3*x + 2"),
            parse_expression("x^2 - x"),
        )

        self.assertEqual((result.A, result.B, result.C, result.D), (0.0, -2.0, 2.0, None))
        self.assertEqual(result.status, "one")
        self.assertEqual(result.points, [(1.0, 0.0)])

    def test_quadratic_difference_returns_two_intersections(self):
        result = find_intersections(parse_expression("x^2"), parse_expression("1"))

        self.assertEqual(result.D, 4.0)
        self.assertEqual(result.status, "two")
        self.assertEqual(result.points, [(1.0, 1.0), (-1.0, 1.0)])

    def test_handles_no_real_roots_and_coincident_functions(self):
        no_roots = find_intersections(parse_expression("x^2 + 1"), parse_expression("0"))
        same_functions = find_intersections(parse_expression("x^2 + 1"), parse_expression("x^2 + 1"))

        self.assertEqual(no_roots.status, "none")
        self.assertEqual(no_roots.D, -4.0)
        self.assertEqual(same_functions.status, "coincident")
        self.assertEqual(same_functions.points, [])

    def test_tangent_functions_return_one_intersection(self):
        result = find_intersections(parse_expression("x^2"), parse_expression("0"))

        self.assertEqual(result.status, "one")
        self.assertEqual(result.D, 0.0)
        self.assertEqual(result.points, [(0.0, 0.0)])


class FlaskPageTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_post_displays_calculations_intersection_and_plot(self):
        response = self.client.post("/", data={"first": "x^2 - 3*x + 2", "second": "x^2 - x"})

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"One intersection point", response.data)
        self.assertIn(b"1, 0", response.data)
        self.assertIn(b"data:image/png;base64,", response.data)

    def test_post_displays_expression_validation_error(self):
        response = self.client.post("/", data={"first": "x^3", "second": "x"})

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Only expressions of degree 2 or lower", response.data)


if __name__ == "__main__":
    unittest.main()
