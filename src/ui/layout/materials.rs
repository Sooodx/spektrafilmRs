use crate::engine::{FilmInfo, FilmKind, MaterialUse, PaperInfo};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ui) enum FilmCategory {
    StillNegative,
    CineNegative,
    Positive,
}

impl FilmCategory {
    pub(super) const ALL: [Self; 3] = [Self::StillNegative, Self::CineNegative, Self::Positive];

    pub(in crate::ui) fn of(film: &FilmInfo) -> Self {
        match (film.kind, film.use_kind) {
            (FilmKind::Negative, MaterialUse::Still) => Self::StillNegative,
            (FilmKind::Negative, MaterialUse::Cine) => Self::CineNegative,
            (FilmKind::Positive, _) => Self::Positive,
        }
    }

    pub(super) const fn id(self) -> &'static str {
        match self {
            Self::StillNegative => "film-category-still",
            Self::CineNegative => "film-category-cine",
            Self::Positive => "film-category-positive",
        }
    }

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::StillNegative => "静帧负片",
            Self::CineNegative => "电影负片",
            Self::Positive => "反转片",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ui) enum PaperCategory {
    Paper,
    CinePrint,
}

impl PaperCategory {
    pub(super) const ALL: [Self; 2] = [Self::Paper, Self::CinePrint];

    pub(in crate::ui) fn of(paper: &PaperInfo) -> Self {
        match paper.use_kind {
            MaterialUse::Still => Self::Paper,
            MaterialUse::Cine => Self::CinePrint,
        }
    }

    pub(super) const fn id(self) -> &'static str {
        match self {
            Self::Paper => "paper-category-paper",
            Self::CinePrint => "paper-category-cine",
        }
    }

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Paper => "相纸",
            Self::CinePrint => "电影拷贝片",
        }
    }
}

pub(super) fn film_indices(category: FilmCategory, films: &[FilmInfo]) -> Vec<usize> {
    films
        .iter()
        .enumerate()
        .filter_map(|(index, film)| (FilmCategory::of(film) == category).then_some(index))
        .collect()
}

pub(super) fn paper_indices(category: PaperCategory, papers: &[PaperInfo]) -> Vec<usize> {
    papers
        .iter()
        .enumerate()
        .filter_map(|(index, paper)| (PaperCategory::of(paper) == category).then_some(index))
        .collect()
}

pub(in crate::ui) fn sync_film_category(
    current: FilmCategory,
    old_film: usize,
    new_film: usize,
    films: &[FilmInfo],
) -> FilmCategory {
    if new_film != old_film
        && let Some(film) = films.get(new_film)
    {
        FilmCategory::of(film)
    } else {
        current
    }
}

pub(in crate::ui) fn sync_paper_category(
    current: PaperCategory,
    old_paper: usize,
    new_paper: usize,
    papers: &[PaperInfo],
) -> PaperCategory {
    if new_paper != old_paper
        && let Some(paper) = papers.get(new_paper)
    {
        PaperCategory::of(paper)
    } else {
        current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{AntihalationLevel, FILM_INFOS, PAPER_INFOS};

    fn film(kind: FilmKind, use_kind: MaterialUse) -> FilmInfo {
        FilmInfo {
            id: "synthetic-film",
            name: "Synthetic Film",
            kind,
            use_kind,
            tag: "synthetic",
            antihalation: AntihalationLevel::Strong,
        }
    }

    fn paper(use_kind: MaterialUse) -> PaperInfo {
        PaperInfo {
            id: "synthetic-paper",
            name: "Synthetic Paper",
            use_kind,
            tag: "synthetic",
        }
    }

    #[test]
    fn film_catalog_partitions_cleanly_across_all_categories() {
        let mut seen = Vec::new();
        for category in FilmCategory::ALL {
            let indices = film_indices(category, &FILM_INFOS);
            assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
            for &index in &indices {
                assert_eq!(FilmCategory::of(&FILM_INFOS[index]), category);
            }
            seen.extend(indices);
        }
        seen.sort_unstable();
        let expected: Vec<usize> = (0..FILM_INFOS.len()).collect();
        assert_eq!(seen, expected);
    }

    #[test]
    fn paper_catalog_partitions_cleanly_across_all_categories() {
        let mut seen = Vec::new();
        for category in PaperCategory::ALL {
            let indices = paper_indices(category, &PAPER_INFOS);
            assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
            for &index in &indices {
                assert_eq!(PaperCategory::of(&PAPER_INFOS[index]), category);
            }
            seen.extend(indices);
        }
        seen.sort_unstable();
        let expected: Vec<usize> = (0..PAPER_INFOS.len()).collect();
        assert_eq!(seen, expected);
    }

    #[test]
    fn category_mapping_covers_all_film_and_paper_variants() {
        assert_eq!(
            FilmCategory::of(&film(FilmKind::Negative, MaterialUse::Still)),
            FilmCategory::StillNegative
        );
        assert_eq!(
            FilmCategory::of(&film(FilmKind::Negative, MaterialUse::Cine)),
            FilmCategory::CineNegative
        );
        assert_eq!(
            FilmCategory::of(&film(FilmKind::Positive, MaterialUse::Still)),
            FilmCategory::Positive
        );
        assert_eq!(
            FilmCategory::of(&film(FilmKind::Positive, MaterialUse::Cine)),
            FilmCategory::Positive
        );

        assert_eq!(
            PaperCategory::of(&paper(MaterialUse::Still)),
            PaperCategory::Paper
        );
        assert_eq!(
            PaperCategory::of(&paper(MaterialUse::Cine)),
            PaperCategory::CinePrint
        );
    }

    #[test]
    fn synthetic_twenty_films_and_eight_papers_partition_in_catalog_order() {
        let mut films = Vec::with_capacity(20);
        // Mix categories to ensure grouping preserves exact catalog indices regardless of order.
        for _ in 0..8 {
            films.push(film(FilmKind::Negative, MaterialUse::Still));
        }
        for _ in 0..3 {
            films.push(film(FilmKind::Negative, MaterialUse::Cine));
        }
        for _ in 0..2 {
            films.push(film(FilmKind::Positive, MaterialUse::Still));
        }
        for _ in 0..3 {
            films.push(film(FilmKind::Negative, MaterialUse::Still));
        }
        for _ in 0..2 {
            films.push(film(FilmKind::Negative, MaterialUse::Cine));
        }
        films.push(film(FilmKind::Positive, MaterialUse::Still));
        films.push(film(FilmKind::Positive, MaterialUse::Cine));
        assert_eq!(films.len(), 20);

        let still = film_indices(FilmCategory::StillNegative, &films);
        let cine = film_indices(FilmCategory::CineNegative, &films);
        let positive = film_indices(FilmCategory::Positive, &films);

        assert_eq!(still, vec![0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15]);
        assert_eq!(cine, vec![8, 9, 10, 16, 17]);
        assert_eq!(positive, vec![11, 12, 18, 19]);
        assert_eq!(still.len(), 11);
        assert_eq!(cine.len(), 5);
        assert_eq!(positive.len(), 4);

        let mut all_film_indices = [still, cine, positive].concat();
        all_film_indices.sort_unstable();
        assert_eq!(all_film_indices, (0..20).collect::<Vec<_>>());

        let papers = [
            paper(MaterialUse::Still),
            paper(MaterialUse::Still),
            paper(MaterialUse::Cine),
            paper(MaterialUse::Still),
            paper(MaterialUse::Still),
            paper(MaterialUse::Still),
            paper(MaterialUse::Cine),
            paper(MaterialUse::Still),
        ];
        assert_eq!(papers.len(), 8);

        let still_papers = paper_indices(PaperCategory::Paper, &papers);
        let cine_prints = paper_indices(PaperCategory::CinePrint, &papers);

        assert_eq!(still_papers, vec![0, 1, 3, 4, 5, 7]);
        assert_eq!(cine_prints, vec![2, 6]);
        assert_eq!(still_papers.len(), 6);
        assert_eq!(cine_prints.len(), 2);

        let mut all_paper_indices = [still_papers, cine_prints].concat();
        all_paper_indices.sort_unstable();
        assert_eq!(all_paper_indices, (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn category_sync_only_updates_when_selected_material_changes() {
        let films = [
            film(FilmKind::Negative, MaterialUse::Still),
            film(FilmKind::Negative, MaterialUse::Cine),
            film(FilmKind::Positive, MaterialUse::Still),
        ];
        // Browsing another tab is preserved when film index does not change.
        assert_eq!(
            sync_film_category(FilmCategory::CineNegative, 0, 0, &films),
            FilmCategory::CineNegative
        );
        // Switching to a film in another category reveals its tab.
        assert_eq!(
            sync_film_category(FilmCategory::StillNegative, 0, 2, &films),
            FilmCategory::Positive
        );
        assert_eq!(
            sync_film_category(FilmCategory::Positive, 2, 1, &films),
            FilmCategory::CineNegative
        );

        let papers = [paper(MaterialUse::Still), paper(MaterialUse::Cine)];
        assert_eq!(
            sync_paper_category(PaperCategory::CinePrint, 0, 0, &papers),
            PaperCategory::CinePrint
        );
        assert_eq!(
            sync_paper_category(PaperCategory::Paper, 0, 1, &papers),
            PaperCategory::CinePrint
        );
        assert_eq!(
            sync_paper_category(PaperCategory::CinePrint, 1, 0, &papers),
            PaperCategory::Paper
        );
    }
}
