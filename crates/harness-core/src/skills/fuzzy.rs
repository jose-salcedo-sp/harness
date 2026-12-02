//! Fuzzy ranking of skill names.

use std::ops::Range;

use super::Skill;
use crate::fuzzy;

/// One skill that matched a query.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SkillMatch {
    skill: Skill,
    highlights: Vec<Range<usize>>,
}

impl SkillMatch {
    /// The matched skill.
    pub fn skill(&self) -> &Skill {
        &self.skill
    }

    /// Matched byte ranges in the skill name.
    pub fn highlights(&self) -> &[Range<usize>] {
        &self.highlights
    }
}

/// Ranks skills by invocation name using the same nucleo matcher as files.
pub fn match_skills(skills: &[Skill], query: &str, limit: usize) -> Vec<SkillMatch> {
    if query.is_empty() {
        return skills
            .iter()
            .take(limit)
            .cloned()
            .map(|skill| SkillMatch {
                skill,
                highlights: Vec::new(),
            })
            .collect();
    }
    let names: Vec<_> = skills.iter().map(|skill| skill.name().as_str()).collect();
    fuzzy::matches(&names, query, limit)
        .into_iter()
        .filter_map(|(index, highlights)| {
            skills
                .get(index)
                .cloned()
                .map(|skill| SkillMatch { skill, highlights })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skill(name: &str) -> Skill {
        Skill::parse(name, format!("---\nname: {name}\ndescription: {name}\n---")).unwrap()
    }

    #[test]
    fn ranks_and_highlights_skill_names() {
        let skills = [skill("explain"), skill("review-code")];
        let found = match_skills(&skills, "rvw", 8);
        assert_eq!(found[0].skill().name().as_str(), "review-code");
        assert_eq!(found[0].highlights(), [0..1, 2..3, 5..6]);
    }
}
