//! What the analysis knows about a value: one evaluation's [`Val`], and a state variable's
//! [`Cover`] of every value it may hold
//!
//! A [`Val`] is a canonical value wherever the evaluation knows it exactly, which is the
//! common case: the solver evaluates each root once per concrete pre-state it may start from.
//! Only a variable whose cover grew past [`EXACT_LIMIT`] distinct values is read as an
//! abstract value, an integer interval or a sequence or set of bounded size, and only the
//! operations the transfer functions prove on those shapes accept one. A cover never stands
//! for "nothing known": a variable with no value has no cover at all, and a cover that cannot
//! hold what it must is a [`Lost`] the analysis declines on

use std::rc::Rc;

use warpspec_value::canon::{CanonValue, Name, Node};

/// TLC's least integer
pub(crate) const INT_MIN: i64 = i32::MIN as i64;

/// TLC's greatest integer
pub(crate) const INT_MAX: i64 = i32::MAX as i64;

/// Distinct canonical values a cover holds one by one before it generalizes to a shape
pub(crate) const EXACT_LIMIT: usize = 256;

/// A cover that would have to hold a value it has no shape for: values of several kinds past
/// [`EXACT_LIMIT`], or of a kind with no abstract shape
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Lost(pub String);

/// The integers from [`Iv::min`] to [`Iv::max`]
///
/// A side marked open was widened: it reaches TLC's limit, and `lo` or `hi` keeps the last
/// value proven before widening, the seed a layout sizes the open side's room from
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Iv {
    pub lo: i64,
    pub hi: i64,
    pub open_lo: bool,
    pub open_hi: bool,
}

impl Iv {
    /// The integers `lo..hi`, which must not be empty
    pub fn closed(lo: i64, hi: i64) -> Self {
        debug_assert!(lo <= hi);
        Iv {
            lo,
            hi,
            open_lo: false,
            open_hi: false,
        }
    }

    /// The least integer the interval holds
    pub fn min(self) -> i64 {
        match self.open_lo {
            true => INT_MIN,
            false => self.lo,
        }
    }

    /// The greatest integer the interval holds
    pub fn max(self) -> i64 {
        match self.open_hi {
            true => INT_MAX,
            false => self.hi,
        }
    }

    /// The one integer a closed interval of width one holds
    pub fn single(self) -> Option<i64> {
        (self.min() == self.max()).then_some(self.min())
    }

    /// The least closed interval covering the exact integer values
    pub fn enclosing(mut values: impl Iterator<Item = i64>) -> Option<Self> {
        let first = values.next()?;
        Some(values.fold(Self::closed(first, first), |iv, n| {
            iv.join(Self::closed(n, n))
        }))
    }

    /// The least interval holding both
    pub fn join(self, o: Iv) -> Iv {
        Iv {
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
            // an open side reaches TLC's limit, so no join can close it
            open_lo: self.open_lo || o.open_lo,
            open_hi: self.open_hi || o.open_hi,
        }
    }

    /// `newer`, a later round's interval, with every side that moved past `self` opened, so
    /// a growing interval settles within one more round; a side already open keeps the seed
    /// it was opened at, so the seed stops moving too
    pub fn widen(self, newer: Iv) -> Iv {
        let j = self.join(newer);
        Iv {
            lo: match self.open_lo {
                true => self.lo,
                false => self.lo.min(newer.lo),
            },
            hi: match self.open_hi {
                true => self.hi,
                false => self.hi.max(newer.hi),
            },
            open_lo: j.open_lo || newer.min() < self.min(),
            open_hi: j.open_hi || newer.max() > self.max(),
        }
    }
}

/// A set TLC holds unconverted (infinite or lazy compound), which the analysis tests
/// membership in without materializing all members
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Lazy {
    /// `Nat`
    Nat,
    /// `Int`
    Int,
    /// `STRING`
    Strings,
    /// `Seq(S)`
    SeqOf(Box<Val>),
    /// `SUBSET S` tested by membership
    Subset(Box<Val>),
    /// `[D -> R]` tested by membership (finite domain `dom`, range `rng`)
    FuncSet { dom: CanonValue, rng: Box<Val> },
    /// `[a : S, b : T, ...]` tested by membership
    RecordSet(Vec<(Name, Val)>),
    /// `S \X T \X ...` tested by membership
    Product(Vec<Val>),
}

/// What one evaluation yields on one path
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Val {
    /// Exactly this canonical value
    Canon(CanonValue),
    /// Some integer of this interval, which holds more than one
    Int(Iv),
    /// Some sequence of a length in `len` whose elements `elem` covers; none where every
    /// such sequence is empty
    Seq { len: Iv, elem: Option<Rc<Cover>> },
    /// Some finite set of a size in `card` whose members `elem` covers; none where every such
    /// set is empty
    Set { card: Iv, elem: Option<Rc<Cover>> },
    /// An infinite set TLC holds unconverted
    Lazy(Lazy),
}

impl Val {
    /// The length a sequence temporary needs, apart from the stored states
    pub fn sequence_room(&self) -> Option<u32> {
        match self {
            Self::Canon(c) => match c.node() {
                Node::Seq(items) => u32::try_from(items.len()).ok(),
                _ => None,
            },
            Self::Seq { len, .. } if !len.open_hi => u32::try_from(len.hi).ok(),
            _ => None,
        }
    }
}

/// Every value a state variable (or the VIEW) may hold
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Cover {
    /// Exactly these canonical values: at least one, all distinct
    Exact(Vec<CanonValue>),
    /// Integers of this interval
    Int(Iv),
    /// Sequences of a length in `len`, elements in `elem` (none where all are empty)
    Seq { len: Iv, elem: Option<Box<Cover>> },
    /// Finite sets of a size in `card`, members in `elem` (none where all are empty)
    Set { card: Iv, elem: Option<Box<Cover>> },
}

/// The coarse kind of a canonical value, which decides the shape it generalizes to
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Int,
    Seq,
    Set,
    Other,
}

fn kind(v: &CanonValue) -> Kind {
    match v.node() {
        Node::Int(_) => Kind::Int,
        Node::Seq(_) => Kind::Seq,
        Node::Set(_) => Kind::Set,
        Node::Bool(_) | Node::Str(_) | Node::Model(_) | Node::Rec(_) | Node::Fun(_) => Kind::Other,
    }
}

impl Cover {
    /// The cover of exactly one value
    pub fn of_val(v: &Val) -> Result<Cover, Lost> {
        match v {
            Val::Canon(c) => Ok(Cover::Exact(vec![c.clone()])),
            Val::Int(iv) => Ok(Cover::Int(*iv)),
            Val::Seq { len, elem } => Ok(Cover::Seq {
                len: *len,
                elem: elem.as_ref().map(|e| Box::new((**e).clone())),
            }),
            Val::Set { card, elem } => Ok(Cover::Set {
                card: *card,
                elem: elem.as_ref().map(|e| Box::new((**e).clone())),
            }),
            Val::Lazy(_) => Err(Lost(
                "a state would hold an infinite set TLC cannot fingerprint".into(),
            )),
        }
    }

    /// The values one evaluation may read from this cover, one per exact value
    pub fn choices(&self) -> Vec<Val> {
        match self {
            Cover::Exact(vs) => vs.iter().cloned().map(Val::Canon).collect(),
            Cover::Int(iv) => vec![Val::Int(*iv)],
            Cover::Seq { len, elem } => vec![Val::Seq {
                len: *len,
                elem: elem.as_ref().map(|e| Rc::new((**e).clone())),
            }],
            Cover::Set { card, elem } => vec![Val::Set {
                card: *card,
                elem: elem.as_ref().map(|e| Rc::new((**e).clone())),
            }],
        }
    }

    /// Whether the cover holds its values one by one
    pub fn is_exact(&self) -> bool {
        match self {
            Cover::Exact(_) => true,
            Cover::Int(_) | Cover::Seq { .. } | Cover::Set { .. } => false,
        }
    }

    /// How many distinct values the cover holds, where that is known
    pub fn count(&self) -> Option<u64> {
        match self {
            Cover::Exact(vs) => u64::try_from(vs.len()).ok(),
            Cover::Int(iv) if !iv.open_lo && !iv.open_hi => {
                u64::try_from(i128::from(iv.hi) - i128::from(iv.lo) + 1).ok()
            }
            Cover::Int(_) | Cover::Seq { .. } | Cover::Set { .. } => None,
        }
    }

    /// How many choices [`Cover::choices`] gives
    pub fn width(&self) -> usize {
        match self {
            Cover::Exact(vs) => vs.len(),
            Cover::Int(_) | Cover::Seq { .. } | Cover::Set { .. } => 1,
        }
    }

    /// The least cover holding both, generalizing exact values past [`EXACT_LIMIT`]
    pub fn join(&self, o: &Cover) -> Result<Cover, Lost> {
        match (self, o) {
            (Cover::Exact(a), Cover::Exact(b)) => {
                let mut all = a.clone();
                for v in b {
                    if !all.contains(v) {
                        all.push(v.clone());
                    }
                }
                match all.len() <= EXACT_LIMIT {
                    true => Ok(Cover::Exact(all)),
                    false => generalize(&all),
                }
            }
            (Cover::Exact(a), b) => generalize(a)?.join(b),
            (a, Cover::Exact(b)) => a.join(&generalize(b)?),
            (Cover::Int(a), Cover::Int(b)) => Ok(Cover::Int(a.join(*b))),
            (Cover::Seq { len: a, elem: x }, Cover::Seq { len: b, elem: y }) => Ok(Cover::Seq {
                len: a.join(*b),
                elem: join_elem(x, y)?,
            }),
            (Cover::Set { card: a, elem: x }, Cover::Set { card: b, elem: y }) => Ok(Cover::Set {
                card: a.join(*b),
                elem: join_elem(x, y)?,
            }),
            (Cover::Int(_) | Cover::Seq { .. } | Cover::Set { .. }, _) => Err(Lost(
                "a variable holds values of several kinds past the exact limit".into(),
            )),
        }
    }

    /// The join of `self` and `newer`, with every abstract bound that grew past `self`
    /// opened, so the rounds of a solve settle
    pub fn widen(&self, newer: &Cover) -> Result<Cover, Lost> {
        let j = self.join(newer)?;
        Ok(match (self, j) {
            (Cover::Int(a), Cover::Int(b)) => Cover::Int(a.widen(b)),
            (Cover::Seq { len: a, elem: x }, Cover::Seq { len: b, elem: y }) => Cover::Seq {
                len: a.widen(b),
                elem: widen_elem(x, y)?,
            },
            (Cover::Set { card: a, elem: x }, Cover::Set { card: b, elem: y }) => Cover::Set {
                card: a.widen(b),
                elem: widen_elem(x, y)?,
            },
            (_, j) => j,
        })
    }

    /// The cover with every exact part generalized to its shape, for a pre-state product too
    /// large to enumerate
    pub fn coarsen(&self) -> Result<Cover, Lost> {
        match self {
            Cover::Exact(vs) if vs.len() > 1 => generalize(vs),
            other => Ok(other.clone()),
        }
    }
}

fn join_elem(a: &Option<Box<Cover>>, b: &Option<Box<Cover>>) -> Result<Option<Box<Cover>>, Lost> {
    Ok(match (a, b) {
        (Some(x), Some(y)) => Some(Box::new(x.join(y)?)),
        (Some(x), None) | (None, Some(x)) => Some(x.clone()),
        (None, None) => None,
    })
}

fn widen_elem(
    old: &Option<Box<Cover>>,
    new: Option<Box<Cover>>,
) -> Result<Option<Box<Cover>>, Lost> {
    Ok(match (old, new) {
        (Some(o), Some(n)) => Some(Box::new(o.widen(&n)?)),
        (_, n) => n,
    })
}

/// The shape of many exact values of one kind: integers by their range, sequences by their
/// lengths and elements, sets by their sizes and members
fn generalize(vs: &[CanonValue]) -> Result<Cover, Lost> {
    let Some(first) = vs.first() else {
        return Err(Lost("an empty exact cover".into()));
    };
    let k = kind(first);
    if vs.iter().any(|v| kind(v) != k) {
        return Err(Lost(
            "a variable holds values of several kinds past the exact limit".into(),
        ));
    }
    let count = |n: usize| i64::try_from(n).unwrap_or(INT_MAX);
    match k {
        Kind::Int => {
            let ints = vs.iter().filter_map(|v| match v.node() {
                Node::Int(i) => Some(i64::from(i)),
                _ => None,
            });
            Ok(Cover::Int(
                Iv::enclosing(ints).expect("nonempty integer cover"),
            ))
        }
        Kind::Seq | Kind::Set => {
            let mut parts: Vec<CanonValue> = Vec::new();
            let (mut lo, mut hi) = (usize::MAX, 0usize);
            for v in vs {
                let xs = match v.node() {
                    Node::Seq(xs) | Node::Set(xs) => xs,
                    _ => &[][..],
                };
                lo = lo.min(xs.len());
                hi = hi.max(xs.len());
                parts.extend(xs.iter().cloned());
            }
            let mut elem: Option<Box<Cover>> = None;
            for p in parts {
                let one = Cover::Exact(vec![p]);
                elem = Some(Box::new(match elem {
                    Some(e) => e.join(&one)?,
                    None => one,
                }));
            }
            let size = Iv::closed(count(lo), count(hi));
            Ok(match k {
                Kind::Seq => Cover::Seq { len: size, elem },
                _ => Cover::Set { card: size, elem },
            })
        }
        Kind::Other => Err(Lost(format!(
            "more than {EXACT_LIMIT} distinct records, functions, strings or model values \
             have no shape to generalize to"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{Cover, INT_MAX, INT_MIN, Iv};

    #[test]
    fn widening_opens_only_the_side_that_grew() {
        let a = Iv::closed(0, 5);
        let b = Iv::closed(0, 6);
        let w = a.widen(b);
        assert_eq!((w.lo, w.hi, w.open_lo, w.open_hi), (0, 6, false, true));
        assert_eq!((w.min(), w.max()), (0, INT_MAX));
        // a settled interval stays closed
        assert_eq!(a.widen(a), a);
        // an open side keeps its seed however far a later round reaches
        let further = w.widen(Iv::closed(0, 9));
        assert_eq!((further.hi, further.open_hi), (6, true));
        let c = Cover::Int(a).widen(&Cover::Int(b)).unwrap();
        assert_eq!(c, Cover::Int(w));
    }

    #[test]
    fn a_join_never_closes_an_open_side() {
        let open = Iv {
            lo: 0,
            hi: 6,
            open_lo: true,
            open_hi: true,
        };
        // a closed side past TLC's integers still leaves the open side open
        let past = Iv::closed(INT_MIN - 5, INT_MAX + 5);
        for j in [open.join(past), past.join(open)] {
            assert!(j.open_lo && j.open_hi, "{j:?}");
            assert_eq!((j.lo, j.hi), (INT_MIN - 5, INT_MAX + 5));
        }
        let closed = Iv::closed(1, 3).join(Iv::closed(-2, 2));
        assert_eq!(closed, Iv::closed(-2, 3));
    }
}
