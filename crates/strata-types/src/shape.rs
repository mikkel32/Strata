use std::collections::BTreeMap;
use std::fmt;

use strata_syntax::Span;

/// Strongly typed symbolic dimension parameter identifier scoped to a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DimVarId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimParam {
    pub id: DimVarId,
    pub name: String,
    pub span: Span,
}

/// Canonical symbolic dimension algebra expression.
///
/// All constructors maintain normalized form:
/// - `Add` and `Mul` are flattened, constant-folded, and sorted canonically.
/// - Algebraic identities (`x + 0`, `x * 1`, `x / 1`, `x - 0`, `x - x`, `(c * x) / c`) are reduced.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DimExpr {
    Const(u64),
    Var(DimVarId),
    Add(Vec<DimExpr>),
    Mul(Vec<DimExpr>),
    Sub(Box<DimExpr>, Box<DimExpr>),
    Div(Box<DimExpr>, Box<DimExpr>),
}

impl DimExpr {
    #[must_use]
    pub const fn constant(value: u64) -> Self {
        Self::Const(value)
    }

    #[must_use]
    pub const fn var(id: DimVarId) -> Self {
        Self::Var(id)
    }

    #[must_use]
    pub fn sum(lhs: Self, rhs: Self) -> Self {
        let mut terms = Vec::new();
        let mut const_acc: u64 = 0;

        for side in [lhs, rhs] {
            match side {
                Self::Const(c) => const_acc = const_acc.saturating_add(c),
                Self::Add(inner) => {
                    for item in inner {
                        if let Self::Const(c) = item {
                            const_acc = const_acc.saturating_add(c);
                        } else {
                            terms.push(item);
                        }
                    }
                }
                other => terms.push(other),
            }
        }

        // Cancel `(X - d) + c -> X + (c - d)` when `c >= d` (e.g. `(T - 1) + 1 -> T`).
        let mut simplified = Vec::with_capacity(terms.len());
        for t in terms {
            if let Self::Sub(num, sub) = &t
                && let Self::Const(d) = sub.as_ref()
                && const_acc >= *d
            {
                const_acc -= *d;
                match num.as_ref() {
                    Self::Const(nc) => const_acc = const_acc.saturating_add(*nc),
                    other => simplified.push(other.clone()),
                }
            } else {
                simplified.push(t);
            }
        }
        let mut terms = simplified;

        if const_acc > 0 {
            terms.push(Self::Const(const_acc));
        }

        // Merge identical symbolic terms (`E + E -> 2 * E`, enabling `(D / 2) + (D / 2) -> D`).
        terms.sort();
        let mut merged: Vec<Self> = Vec::with_capacity(terms.len());
        let mut idx = 0;
        while idx < terms.len() {
            let mut end = idx + 1;
            while end < terms.len() && terms[end] == terms[idx] {
                end += 1;
            }
            let count = (end - idx) as u64;
            if count > 1 {
                merged.push(Self::product(Self::Const(count), terms[idx].clone()));
            } else {
                merged.push(terms[idx].clone());
            }
            idx = end;
        }

        match merged.len() {
            0 => Self::Const(0),
            1 => merged.into_iter().next().unwrap_or(Self::Const(0)),
            _ => {
                merged.sort();
                Self::Add(merged)
            }
        }
    }

    #[must_use]
    pub fn product(lhs: Self, rhs: Self) -> Self {
        let mut factors = Vec::new();
        let mut const_acc: u64 = 1;

        for side in [lhs, rhs] {
            match side {
                Self::Const(0) => return Self::Const(0),
                Self::Const(c) => const_acc = const_acc.saturating_mul(c),
                Self::Mul(inner) => {
                    for item in inner {
                        match item {
                            Self::Const(0) => return Self::Const(0),
                            Self::Const(c) => const_acc = const_acc.saturating_mul(c),
                            other => factors.push(other),
                        }
                    }
                }
                other => factors.push(other),
            }
        }

        // Cancel `c * (X / d) -> (c / d) * X` when `d` divides `c` evenly (e.g. `2 * (D / 2) -> D`).
        let mut simplified = Vec::with_capacity(factors.len());
        for f in factors {
            if let Self::Div(num, denom) = &f
                && let Self::Const(d) = denom.as_ref()
                && *d > 0
                && const_acc.is_multiple_of(*d)
            {
                const_acc /= *d;
                match num.as_ref() {
                    Self::Const(nc) => const_acc = const_acc.saturating_mul(*nc),
                    other => simplified.push(other.clone()),
                }
            } else {
                simplified.push(f);
            }
        }
        let mut factors = simplified;

        if const_acc != 1 {
            factors.push(Self::Const(const_acc));
        }

        match factors.len() {
            0 => Self::Const(1),
            1 => factors.into_iter().next().unwrap_or(Self::Const(1)),
            _ => {
                factors.sort();
                Self::Mul(factors)
            }
        }
    }

    /// Returns `None` if constant subtraction underflows below zero.
    #[must_use]
    pub fn checked_sub(lhs: Self, rhs: Self) -> Option<Self> {
        if rhs == Self::Const(0) {
            return Some(lhs);
        }
        if lhs == rhs {
            return Some(Self::Const(0));
        }
        if let (Self::Const(a), Self::Const(b)) = (&lhs, &rhs) {
            return a.checked_sub(*b).map(Self::Const);
        }
        // Cancel `(a + b) - b -> a`.
        if let Self::Add(mut terms) = lhs.clone()
            && let Some(pos) = terms.iter().position(|t| t == &rhs)
        {
            terms.remove(pos);
            let reduced = match terms.len() {
                0 => Self::Const(0),
                1 => terms.into_iter().next().unwrap_or(Self::Const(0)),
                _ => Self::Add(terms),
            };
            return Some(reduced);
        }
        Some(Self::Sub(Box::new(lhs), Box::new(rhs)))
    }

    /// Returns `None` on division by zero or non-exact constant division.
    #[must_use]
    pub fn checked_div(lhs: Self, rhs: Self) -> Option<Self> {
        if rhs == Self::Const(0) {
            return None;
        }
        if rhs == Self::Const(1) {
            return Some(lhs);
        }
        if lhs == rhs {
            return Some(Self::Const(1));
        }
        if let (Self::Const(a), Self::Const(b)) = (&lhs, &rhs) {
            if a % b == 0 {
                return Some(Self::Const(a / b));
            }
            return None;
        }
        // Cancel `(c * x) / c -> x` when `c` appears as an exact factor.
        if let Self::Mul(mut factors) = lhs.clone()
            && let Some(pos) = factors.iter().position(|t| t == &rhs)
        {
            factors.remove(pos);
            let reduced = match factors.len() {
                0 => Self::Const(1),
                1 => factors.into_iter().next().unwrap_or(Self::Const(1)),
                _ => Self::Mul(factors),
            };
            return Some(reduced);
        }
        Some(Self::Div(Box::new(lhs), Box::new(rhs)))
    }

    #[must_use]
    pub const fn as_const(&self) -> Option<u64> {
        match self {
            Self::Const(c) => Some(*c),
            Self::Var(_) | Self::Add(_) | Self::Mul(_) | Self::Sub(_, _) | Self::Div(_, _) => None,
        }
    }

    /// Substitute symbolic dimension variables according to `env`, re-normalizing the result.
    #[must_use]
    pub fn substitute(&self, env: &BTreeMap<DimVarId, Self>) -> Option<Self> {
        match self {
            Self::Const(c) => Some(Self::Const(*c)),
            Self::Var(id) => Some(env.get(id).cloned().unwrap_or(Self::Var(*id))),
            Self::Add(terms) => {
                let mut acc = Self::Const(0);
                for term in terms {
                    acc = Self::sum(acc, term.substitute(env)?);
                }
                Some(acc)
            }
            Self::Mul(factors) => {
                let mut acc = Self::Const(1);
                for factor in factors {
                    acc = Self::product(acc, factor.substitute(env)?);
                }
                Some(acc)
            }
            Self::Sub(a, b) => Self::checked_sub(a.substitute(env)?, b.substitute(env)?),
            Self::Div(a, b) => Self::checked_div(a.substitute(env)?, b.substitute(env)?),
        }
    }

    /// Unify a callee parameter dimension `pattern` against a caller's `actual` dimension.
    pub fn unify(pattern: &Self, actual: &Self, bindings: &mut BTreeMap<DimVarId, Self>) -> bool {
        match pattern {
            Self::Var(id) => {
                if let Some(existing) = bindings.get(id) {
                    existing == actual
                } else {
                    bindings.insert(*id, actual.clone());
                    true
                }
            }
            Self::Const(c) => actual == &Self::Const(*c),
            Self::Mul(factors) if factors.len() == 2 => {
                // Handle common linear patterns `c * V` against concrete `a`.
                if let (Self::Const(c), Self::Var(id), Self::Const(a)) =
                    (&factors[0], &factors[1], actual)
                    && *c > 0
                    && a % c == 0
                {
                    return Self::unify(&Self::Var(*id), &Self::Const(a / c), bindings);
                }
                pattern
                    .substitute(bindings)
                    .is_some_and(|sub| &sub == actual)
            }
            Self::Add(terms) if terms.len() == 2 => {
                if let (Self::Const(c), Self::Var(id), Self::Const(a)) =
                    (&terms[0], &terms[1], actual)
                    && a > c
                {
                    return Self::unify(&Self::Var(*id), &Self::Const(a - c), bindings);
                }
                pattern
                    .substitute(bindings)
                    .is_some_and(|sub| &sub == actual)
            }
            Self::Add(_) | Self::Mul(_) | Self::Sub(_, _) | Self::Div(_, _) => pattern
                .substitute(bindings)
                .is_some_and(|sub| &sub == actual),
        }
    }

    #[must_use]
    pub fn format_with(&self, params: &[DimParam]) -> String {
        match self {
            Self::Const(c) => c.to_string(),
            Self::Var(id) => params
                .iter()
                .find(|p| p.id == *id)
                .map_or_else(|| format!("D{}", id.0), |p| p.name.clone()),
            Self::Add(terms) => terms
                .iter()
                .map(|t| t.format_with(params))
                .collect::<Vec<_>>()
                .join(" + "),
            Self::Mul(factors) => factors
                .iter()
                .map(|f| match f {
                    Self::Add(_) | Self::Sub(_, _) => format!("({})", f.format_with(params)),
                    Self::Const(_) | Self::Var(_) | Self::Mul(_) | Self::Div(_, _) => {
                        f.format_with(params)
                    }
                })
                .collect::<Vec<_>>()
                .join(" * "),
            Self::Sub(a, b) => format!("({} - {})", a.format_with(params), b.format_with(params)),
            Self::Div(a, b) => format!("({} / {})", a.format_with(params), b.format_with(params)),
        }
    }
}

impl fmt::Display for DimExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_with(&[]))
    }
}

/// Ordered, non-empty tensor shape `[D_0, D_1, ...]`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<DimExpr>,
}

impl Shape {
    #[must_use]
    pub fn new(dims: Vec<DimExpr>) -> Self {
        Self { dims }
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    #[must_use]
    pub fn dims(&self) -> &[DimExpr] {
        &self.dims
    }

    #[must_use]
    pub fn has_zero_const(&self) -> bool {
        self.dims.iter().any(|d| d.as_const() == Some(0))
    }

    /// Returns concrete element product if all dimensions are positive constants.
    #[must_use]
    pub fn concrete_num_elements(&self) -> Option<u64> {
        let mut prod: u64 = 1;
        for d in &self.dims {
            let v = d.as_const()?;
            if v == 0 {
                return None;
            }
            prod = prod.checked_mul(v)?;
        }
        Some(prod)
    }

    #[must_use]
    pub fn concrete_dims(&self) -> Option<Vec<usize>> {
        let mut out = Vec::with_capacity(self.dims.len());
        for d in &self.dims {
            let v = d.as_const()?;
            if v == 0 {
                return None;
            }
            out.push(usize::try_from(v).ok()?);
        }
        Some(out)
    }

    #[must_use]
    pub fn substitute(&self, env: &BTreeMap<DimVarId, DimExpr>) -> Option<Self> {
        let mut dims = Vec::with_capacity(self.dims.len());
        for d in &self.dims {
            dims.push(d.substitute(env)?);
        }
        Some(Self { dims })
    }

    /// Canonical symbolic product of all dimensions (for compile-time `reshape` verification).
    #[must_use]
    pub fn total_elements_expr(&self) -> DimExpr {
        let mut acc = DimExpr::constant(1);
        for d in &self.dims {
            acc = DimExpr::product(acc, d.clone());
        }
        acc
    }

    #[must_use]
    pub fn replace_dim(&self, axis: usize, dim: DimExpr) -> Option<Self> {
        if axis >= self.dims.len() {
            return None;
        }
        let mut dims = self.dims.clone();
        dims[axis] = dim;
        Some(Self { dims })
    }

    #[must_use]
    pub fn swap_dims(&self, d0: usize, d1: usize) -> Option<Self> {
        if d0 >= self.dims.len() || d1 >= self.dims.len() {
            return None;
        }
        let mut dims = self.dims.clone();
        dims.swap(d0, d1);
        Some(Self { dims })
    }

    #[must_use]
    pub fn format_with(&self, params: &[DimParam]) -> String {
        let inner = self
            .dims
            .iter()
            .map(|d| d.format_with(params))
            .collect::<Vec<_>>()
            .join(", ");
        format!("[{inner}]")
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_with(&[]))
    }
}
