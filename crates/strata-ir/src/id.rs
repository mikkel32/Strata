use std::fmt;
use std::marker::PhantomData;

/// Trait implemented by distinct newtype arena indices so mismatched IDs cannot compile.
pub trait ArenaId: Copy + Eq + fmt::Debug {
    fn index(self) -> usize;
    fn from_index(index: usize) -> Option<Self>;
}

macro_rules! define_arena_id {
    ($name:ident, $prefix:literal) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub u32);

        impl ArenaId for $name {
            fn index(self) -> usize {
                self.0 as usize
            }

            fn from_index(index: usize) -> Option<Self> {
                u32::try_from(index).ok().map(Self)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", $prefix, self.0)
            }
        }
    };
}

define_arena_id!(FuncId, "@f");
define_arena_id!(BlockId, "bb");
define_arena_id!(ValueId, "%v");
define_arena_id!(InstId, "inst");
define_arena_id!(TypeId, "ty");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaOverflowError;

impl fmt::Display for ArenaOverflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IR arena capacity exceeded u32::MAX entries")
    }
}

impl std::error::Error for ArenaOverflowError {}

/// Typed contiguous arena indexed exclusively by its strongly typed `Id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arena<Id: ArenaId, T> {
    items: Vec<T>,
    _marker: PhantomData<Id>,
}

impl<Id: ArenaId, T> Default for Arena<Id, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Id: ArenaId, T> Arena<Id, T> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: Vec::new(),
            _marker: PhantomData,
        }
    }

    pub fn push(&mut self, value: T) -> Result<Id, ArenaOverflowError> {
        let id = Id::from_index(self.items.len()).ok_or(ArenaOverflowError)?;
        self.items.push(value);
        Ok(id)
    }

    #[must_use]
    pub fn get(&self, id: Id) -> Option<&T> {
        self.items.get(id.index())
    }

    #[must_use]
    pub fn get_mut(&mut self, id: Id) -> Option<&mut T> {
        self.items.get_mut(id.index())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (Id, &T)> {
        self.items
            .iter()
            .enumerate()
            .filter_map(|(i, item)| Id::from_index(i).map(|id| (id, item)))
    }
}
