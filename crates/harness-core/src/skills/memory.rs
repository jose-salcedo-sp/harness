//! In-memory fake for [`SkillIndex`].

use std::sync::Arc;

use futures::future::BoxFuture;

use super::{InvalidSkillName, Skill, SkillIndex, SkillIndexError};

/// Serves a fixed skill list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemorySkillIndex {
    skills: Arc<[Skill]>,
}

impl MemorySkillIndex {
    /// Creates a sorted skill index from `(fallback_name, SKILL.md)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidSkillName`] when a document does not yield a valid
    /// invocation name.
    pub fn new(
        skills: impl IntoIterator<Item = (impl AsRef<str>, impl Into<String>)>,
    ) -> Result<Self, InvalidSkillName> {
        let mut skills = skills
            .into_iter()
            .map(|(name, contents)| Skill::parse(name.as_ref(), contents))
            .collect::<Result<Vec<_>, _>>()?;
        skills.sort_by(|left, right| left.name().cmp(right.name()));
        skills.dedup_by(|left, right| left.name() == right.name());
        Ok(Self {
            skills: skills.into(),
        })
    }
}

impl SkillIndex for MemorySkillIndex {
    fn skills(&self) -> BoxFuture<'static, Result<Vec<Skill>, SkillIndexError>> {
        Box::pin(std::future::ready(Ok(self.skills.to_vec())))
    }
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;

    use super::*;

    #[test]
    fn sorts_and_deduplicates_by_parsed_name() {
        let index = MemorySkillIndex::new([
            ("z", "# beta\nB"),
            ("x", "# alpha\nA"),
            ("y", "# alpha\nDuplicate"),
        ])
        .unwrap();
        let names: Vec<_> = block_on(index.skills())
            .unwrap()
            .into_iter()
            .map(|skill| skill.name().as_str().to_owned())
            .collect();
        assert_eq!(names, ["alpha", "beta"]);
    }
}
