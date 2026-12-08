// SPDX-License-Identifier: GPL-3.0-or-later
//! Dense, index-addressed entity storage.
//!
//! Every IR entity (value, instruction, block) lives in an [`Arena`] and is
//! referred to by a typed 32-bit id. Ids are handed out in insertion order,
//! which keeps numbering deterministic (`CONTRIBUTING.md` §6) and makes entities
//! cheap to copy and compare.

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Index, IndexMut};

/// A typed index into an [`Arena`].
pub trait EntityId: Copy + Eq + Ord + fmt::Debug {
    /// Builds an id from a dense index.
    ///
    /// # Panics
    /// Panics if `index` does not fit the 32-bit id space. Arenas are bounded
    /// far below that by the frontends' work budgets.
    fn from_index(index: usize) -> Self;
    /// Returns the dense index of this id.
    fn index(self) -> usize;
}

/// Declares a `u32`-backed entity id type implementing [`EntityId`].
#[macro_export]
macro_rules! entity_id {
    ($(#[$meta:meta])* $vis:vis struct $name:ident = $prefix:literal;) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        $vis struct $name(u32);

        impl $crate::arena::EntityId for $name {
            #[inline]
            fn from_index(index: usize) -> Self {
                match u32::try_from(index) {
                    Ok(raw) if raw != u32::MAX => Self(raw),
                    _ => panic!(concat!(stringify!($name), " id space exhausted")),
                }
            }
            #[inline]
            fn index(self) -> usize {
                self.0 as usize
            }
        }

        impl $name {
            /// Raw numeric value of this id.
            #[must_use]
            pub const fn as_u32(self) -> u32 {
                self.0
            }
        }

        impl core::fmt::Debug for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, concat!($prefix, "{}"), self.0)
            }
        }

        impl core::fmt::Display for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, concat!($prefix, "{}"), self.0)
            }
        }
    };
}

/// Append-only storage addressed by a typed id.
pub struct Arena<K, V> {
    items: Vec<V>,
    _key: PhantomData<fn(K) -> K>,
}

impl<K: EntityId, V> Arena<K, V> {
    /// Creates an empty arena.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: Vec::new(),
            _key: PhantomData,
        }
    }

    /// Stores `value` and returns its id.
    pub fn push(&mut self, value: V) -> K {
        let id = K::from_index(self.items.len());
        self.items.push(value);
        id
    }

    /// Returns the entity for `id`, if it exists.
    #[must_use]
    pub fn get(&self, id: K) -> Option<&V> {
        self.items.get(id.index())
    }

    /// Returns the entity for `id` mutably, if it exists.
    pub fn get_mut(&mut self, id: K) -> Option<&mut V> {
        self.items.get_mut(id.index())
    }

    /// Returns `true` if `id` names an entity of this arena.
    #[must_use]
    pub fn contains(&self, id: K) -> bool {
        id.index() < self.items.len()
    }

    /// Number of stored entities.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if the arena is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Iterates `(id, entity)` pairs in id order.
    pub fn iter(&self) -> impl Iterator<Item = (K, &V)> + '_ {
        self.items
            .iter()
            .enumerate()
            .map(|(i, v)| (K::from_index(i), v))
    }

    /// Iterates ids in order.
    pub fn keys(&self) -> impl Iterator<Item = K> + '_ {
        (0..self.items.len()).map(K::from_index)
    }
}

impl<K: EntityId, V> Default for Arena<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V: Clone> Clone for Arena<K, V> {
    fn clone(&self) -> Self {
        Self {
            items: self.items.clone(),
            _key: PhantomData,
        }
    }
}

impl<K, V: fmt::Debug> fmt::Debug for Arena<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.items.iter()).finish()
    }
}

impl<K: EntityId, V> Index<K> for Arena<K, V> {
    type Output = V;
    fn index(&self, id: K) -> &V {
        &self.items[id.index()]
    }
}

impl<K: EntityId, V> IndexMut<K> for Arena<K, V> {
    fn index_mut(&mut self, id: K) -> &mut V {
        &mut self.items[id.index()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::entity_id! {
        /// Test id.
        struct TestId = "t";
    }

    #[test]
    fn ids_are_dense_and_ordered() {
        let mut arena: Arena<TestId, &str> = Arena::new();
        let a = arena.push("a");
        let b = arena.push("b");
        assert!(a < b);
        assert_eq!(arena[a], "a");
        assert_eq!(arena[b], "b");
        assert_eq!(format!("{b}"), "t1");
        assert_eq!(b.as_u32(), 1);
        assert_eq!(
            arena.iter().map(|(_, v)| *v).collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert!(arena.get(TestId::from_index(2)).is_none());
    }
}
