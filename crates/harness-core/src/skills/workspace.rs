//! File-system adapter for [`SkillIndex`].

use std::path::{Path, PathBuf};

use futures::future::BoxFuture;

use super::{Skill, SkillIndex, SkillIndexError, skill_file};
use crate::tool::FsTools;

/// Discovers `.agents/skills/<directory>/SKILL.md` under a workspace.
///
/// The returned future performs blocking file IO when polled and must run on
/// a background executor.
#[derive(Debug, Clone)]
pub struct WorkspaceSkills {
    root: PathBuf,
}

impl WorkspaceSkills {
    /// Uses the exact workspace root exposed by `tools`.
    pub fn new(tools: &FsTools) -> Self {
        Self {
            root: tools.root().to_path_buf(),
        }
    }

    /// The workspace root.
    pub fn root(&self) -> &Path {
        &self.root
    }
}

impl SkillIndex for WorkspaceSkills {
    fn skills(&self) -> BoxFuture<'static, Result<Vec<Skill>, SkillIndexError>> {
        let root = self.root.clone();
        Box::pin(async move { discover(&root) })
    }
}

fn discover(root: &Path) -> Result<Vec<Skill>, SkillIndexError> {
    std::fs::read_dir(root).map_err(|source| SkillIndexError::RootUnreadable {
        path: root.to_path_buf(),
        source,
    })?;
    let skills_root = root.join(".agents").join("skills");
    let directories = match std::fs::read_dir(&skills_root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(SkillIndexError::SkillUnreadable {
                path: skills_root,
                source,
            });
        }
    };

    let mut skills = Vec::new();
    for entry in directories.filter_map(Result::ok) {
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let Some(directory) = entry.file_name().to_str().map(ToOwned::to_owned) else {
            continue;
        };
        let path = skill_file(root, &directory);
        let contents = match std::fs::read_to_string(&path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(SkillIndexError::SkillUnreadable { path, source });
            }
        };
        if let Ok(skill) = Skill::parse(&directory, contents) {
            skills.push(skill);
        }
    }
    skills.sort_by(|left, right| left.name().cmp(right.name()));
    skills.dedup_by(|left, right| left.name() == right.name());
    Ok(skills)
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("harness-skills-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn write(&self, path: &str, contents: &str) {
            let path = self.0.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, contents).unwrap();
        }

        fn index(&self) -> WorkspaceSkills {
            WorkspaceSkills::new(&FsTools::new(&self.0).unwrap())
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn discovers_only_skill_documents_at_the_expected_depth() {
        let dir = TempDir::new("discovery");
        dir.write(
            ".agents/skills/review/SKILL.md",
            "---\nname: review\ndescription: Review changes\n---\nDo it.",
        );
        dir.write(".agents/skills/no-document/README.md", "ignored");
        dir.write(".agents/skills/nested/child/SKILL.md", "# ignored");
        dir.write("elsewhere/SKILL.md", "# ignored");
        let skills = block_on(dir.index().skills()).unwrap();
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0].name().as_str(), "review");
        assert_eq!(skills[0].description(), "Review changes");
        assert_eq!(skills[0].instructions().lines().last(), Some("Do it."));
    }

    #[test]
    fn missing_skills_directory_is_an_empty_index() {
        let dir = TempDir::new("missing");
        assert_eq!(block_on(dir.index().skills()).unwrap(), []);
    }

    #[test]
    fn root_matches_file_tools_root() {
        let dir = TempDir::new("root");
        let tools = FsTools::new(&dir.0).unwrap();
        assert_eq!(WorkspaceSkills::new(&tools).root(), tools.root());
    }
}
