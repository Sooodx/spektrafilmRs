#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeteringMethod {
    #[default]
    CenterWeighted,
    Average,
    Median,
    Partial,
    Matrix,
    MultiZone,
    HighlightWeighted,
}

#[allow(dead_code)] // The mode picker uses the method list, IDs, and labels.
impl MeteringMethod {
    pub const ALL: [Self; 7] = [
        Self::CenterWeighted,
        Self::Average,
        Self::Median,
        Self::Partial,
        Self::Matrix,
        Self::MultiZone,
        Self::HighlightWeighted,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::CenterWeighted => "center-weighted",
            Self::Average => "average",
            Self::Median => "median",
            Self::Partial => "partial",
            Self::Matrix => "matrix",
            Self::MultiZone => "multi-zone",
            Self::HighlightWeighted => "highlight-weighted",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::CenterWeighted => "中心加权",
            Self::Average => "全图平均",
            Self::Median => "中位数",
            Self::Partial => "局部 15%",
            Self::Matrix => "矩阵 5×5",
            Self::MultiZone => "多区测光",
            Self::HighlightWeighted => "高光加权",
        }
    }
}
