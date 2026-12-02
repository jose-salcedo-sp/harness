//! Workspace skills available to invoke with `/`, and the [`SkillIndex`] port.
//!
//! A workspace adapter discovers `.agents/skills/<directory>/SKILL.md` below
//! the same root used by file tools. [`MemorySkillIndex`] is the in-memory fake
//! used by tests.

mod fuzzy;
mod memory;
mod mention;
mod workspace;

use std::{
    fmt,
    path::{Path, PathBuf},
};

use futures::future::BoxFuture;
use serde::Deserialize;

pub use fuzzy::{SkillMatch, match_skills};
pub use memory::MemorySkillIndex;
pub use mention::{SkillMention, SkillToken};
pub use workspace::WorkspaceSkills;

use crate::files::MentionEdit;

/// A skill name accepted after `/`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SkillName(String);

/// Returned when a skill name cannot form one `/` token.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("`{name}` is not a valid skill name")]
pub struct InvalidSkillName {
    /// The rejected input.
    pub name: String,
}

impl SkillName {
    /// Parses a non-empty name made of letters, digits, `.`, `_`, or `-`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidSkillName`] when `name` is empty or contains another
    /// character.
    pub fn new(name: impl Into<String>) -> Result<Self, InvalidSkillName> {
        let name = name.into();
        if !name.is_empty()
            && name
                .chars()
                .all(|ch| ch.is_alphanumeric() || matches!(ch, '.' | '_' | '-'))
        {
            Ok(Self(name))
        } else {
            Err(InvalidSkillName { name })
        }
    }

    /// The name text, without its `/` invocation prefix.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SkillName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A discovered skill and the instructions injected when it is invoked.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Skill {
    name: SkillName,
    description: String,
    instructions: String,
}

impl Skill {
    /// Parses one `SKILL.md`.
    ///
    /// Valid YAML frontmatter supplies `name` and `description`. Missing or
    /// malformed frontmatter falls back to the first Markdown heading (or
    /// non-empty line) for the name and the next non-empty body line for the
    /// description. `fallback_name`, normally the containing directory, is
    /// used when the document has no usable name.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidSkillName`] when both metadata and body produce a name
    /// that cannot be represented as one `/` token.
    pub fn parse(
        fallback_name: &str,
        instructions: impl Into<String>,
    ) -> Result<Self, InvalidSkillName> {
        let instructions = instructions.into();
        let (frontmatter, body) = split_frontmatter(&instructions);
        let metadata = frontmatter.and_then(|yaml| serde_yml::from_str::<Metadata>(yaml).ok());
        let fallback = fallback_metadata(body);
        let name = metadata
            .as_ref()
            .and_then(|value| value.name.as_deref())
            .filter(|value| !value.trim().is_empty())
            .or(fallback.name.as_deref())
            .unwrap_or(fallback_name)
            .trim();
        let description = metadata
            .as_ref()
            .and_then(|value| value.description.as_deref())
            .filter(|value| !value.trim().is_empty())
            .map(ToOwned::to_owned)
            .or(fallback.description)
            .unwrap_or_else(|| name.to_owned())
            .trim()
            .to_owned();
        Ok(Self {
            name: SkillName::new(name)?,
            description,
            instructions,
        })
    }

    /// The invocation name.
    pub fn name(&self) -> &SkillName {
        &self.name
    }

    /// A short explanation shown in completion rows.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// The complete `SKILL.md` text injected for the invoked turn.
    pub fn instructions(&self) -> &str {
        &self.instructions
    }

    /// The edit that replaces a `/query` token with this skill.
    pub fn mention_edit(&self, mention: &SkillMention) -> MentionEdit {
        mention.accept(self.name())
    }
}

#[derive(Debug, Deserialize)]
struct Metadata {
    name: Option<String>,
    description: Option<String>,
}

#[derive(Debug, Default)]
struct FallbackMetadata {
    name: Option<String>,
    description: Option<String>,
}

fn split_frontmatter(document: &str) -> (Option<&str>, &str) {
    let Some(rest) = document.strip_prefix("---\n") else {
        return (None, document);
    };
    let Some(end) = rest.find("\n---") else {
        return (None, document);
    };
    let after_delimiter = end + "\n---".len();
    let body = rest
        .get(after_delimiter..)
        .and_then(|tail| tail.strip_prefix('\n'))
        .unwrap_or_default();
    (rest.get(..end), body)
}

fn fallback_metadata(body: &str) -> FallbackMetadata {
    let mut lines = body.lines().map(str::trim).filter(|line| !line.is_empty());
    let Some(first) = lines.next() else {
        return FallbackMetadata::default();
    };
    let name = first
        .strip_prefix('#')
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .unwrap_or(first)
        .to_owned();
    let description = lines
        .find(|line| !line.starts_with('#'))
        .map(ToOwned::to_owned);
    FallbackMetadata {
        name: Some(name),
        description,
    }
}

/// Why workspace skills could not be discovered.
#[derive(Debug, thiserror::Error)]
pub enum SkillIndexError {
    /// The workspace root could not be read.
    #[error("workspace root `{}` is not readable", path.display())]
    RootUnreadable {
        /// The root containing `.agents/skills`.
        path: PathBuf,
        /// The underlying IO error.
        #[source]
        source: std::io::Error,
    },
    /// A discovered skill file could not be read.
    #[error("skill file `{}` is not readable", path.display())]
    SkillUnreadable {
        /// The `SKILL.md` path.
        path: PathBuf,
        /// The underlying IO error.
        #[source]
        source: std::io::Error,
    },
}

/// Port: lists skills available under a workspace root.
pub trait SkillIndex: Send + Sync {
    /// Every available skill, sorted by invocation name.
    fn skills(&self) -> BoxFuture<'static, Result<Vec<Skill>, SkillIndexError>>;
}

pub(crate) fn skill_file(root: &Path, directory: &str) -> PathBuf {
    root.join(".agents")
        .join("skills")
        .join(directory)
        .join("SKILL.md")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_yaml_frontmatter() {
        let skill = Skill::parse(
            "fallback",
            "---\nname: review\ndescription: Review a change\n---\n# Ignored\nSteps",
        )
        .unwrap();
        assert_eq!(skill.name().as_str(), "review");
        assert_eq!(skill.description(), "Review a change");
    }

    #[test]
    fn missing_frontmatter_uses_heading_and_next_line() {
        let skill = Skill::parse("fallback", "# explain\nExplain this code clearly.").unwrap();
        assert_eq!(skill.name().as_str(), "explain");
        assert_eq!(skill.description(), "Explain this code clearly.");
    }

    #[test]
    fn malformed_frontmatter_falls_back_to_body() {
        let skill = Skill::parse(
            "fallback",
            "---\nname: [not valid\ndescription: broken\n---\n# summarize\nSummarize a file.",
        )
        .unwrap();
        assert_eq!(skill.name().as_str(), "summarize");
        assert_eq!(skill.description(), "Summarize a file.");
    }

    #[test]
    fn empty_document_uses_directory_name() {
        let skill = Skill::parse("demo-skill", "").unwrap();
        assert_eq!(skill.name().as_str(), "demo-skill");
        assert_eq!(skill.description(), "demo-skill");
    }
}
