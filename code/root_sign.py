"""Exact signs of rational polynomials at an isolated real algebraic number."""
from dataclasses import dataclass
import sympy as sp


@dataclass
class IsolatedRoot:
    polynomial: sp.Poly
    lower: object
    upper: object

    def sign(self, expression):
        poly = sp.Poly(expression, self.polynomial.gens[0], domain=sp.QQ)
        if poly.degree() >= self.polynomial.degree():
            poly = poly.rem(self.polynomial)
        if poly.is_zero:
            return 0
        if self.lower == self.upper:
            return int(sp.sign(poly.eval(self.lower)))
        checked_common = False
        while True:
            lo = hi = sp.S.Zero
            for coeff in poly.all_coeffs():
                products = (lo*self.lower, lo*self.upper, hi*self.lower, hi*self.upper)
                lo, hi = min(products)+coeff, max(products)+coeff
            if lo > 0:
                return 1
            if hi < 0:
                return -1
            if not checked_common:
                common = self.polynomial.gcd(poly)
                if common.degree() > 0:
                    interior = common.count_roots(self.lower, self.upper)
                    interior -= int(common.eval(self.lower) == 0)
                    interior -= int(common.eval(self.upper) == 0)
                    if interior > 0:
                        return 0
                checked_common = True
            self.lower, self.upper = self.polynomial.refine_root(
                self.lower, self.upper, steps=8)
            if self.lower == self.upper:
                return int(sp.sign(poly.eval(self.lower)))
