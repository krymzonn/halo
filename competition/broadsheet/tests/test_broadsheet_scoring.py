"""Regression coverage for source evidence written in MathJax LaTeX."""

import unittest

from scripts.broadsheet.scoring import _terms, prepare_source


def equation_values(source):
    return [claim.value for claim in prepare_source(source).claims if claim.category == "equation"]


class LatexMathTests(unittest.TestCase):
    def test_aligned_rows_match_rendered_math(self):
        source = (r"$$\begin{align*}\displaystyle x &= \dfrac{\sqrt{\theta}}{\omega} \\[4pt] "
                  r"y &= \sin\left(\alpha\right) \cdot \cos\left(\pi\right) \ldotp \end{align*}$$")
        rendered = "x = sqrt(θ) / ω\ny = sin(α) · cos(π)"
        values = equation_values(source)
        self.assertEqual(len(values), 2)
        self.assertEqual(values, equation_values(rendered))
        self.assertNotEqual(values, equation_values(rendered.replace("cos", "tan")))

    def test_accents_and_large_operators_match_rendered_math(self):
        source = (r"$$\vec{x}_{1} = \hat{y} \times \mu$$" "\n"
                  r"$$s = \sum_{i=1}^{N} b_i$$" "\n"
                  r"$$j = \int_0^1 x^2 d x$$")
        rendered = "vec(x)_1 = hat(y) × µ\ns = ∑_(i=1)^N b_i\nj = ∫_0^1 x^2 d x"
        values = equation_values(source)
        self.assertEqual(len(values), 3)
        self.assertEqual(values, equation_values(rendered))
        self.assertNotEqual(values, equation_values(rendered.replace("∑", "∏")))

    def test_terms_keep_content_and_drop_latex_layout(self):
        source = (r"$$\begin{aligned}\displaystyle \mathbf{V} = \frac{\text{peak voltage}}"
                  r"{\mathrm{gain}} \times \Delta \ldotp \end{aligned}$$")
        self.assertEqual(_terms(source, {}), _terms("bold(V) = peak voltage / gain × Δ", {}))
        self.assertEqual(_terms("sum and integral", {}), ("sum", "integral"))
