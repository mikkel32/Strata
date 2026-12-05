use std::fmt;

use strata_syntax::ast::MemoryTierSyntax;

/// Explicit hardware memory hierarchy tiers enforced by the Strata type system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryTier {
    Hbm,
    Sram,
    Reg,
}

impl MemoryTier {
    #[must_use]
    pub const fn from_syntax(syn: MemoryTierSyntax) -> Self {
        match syn {
            MemoryTierSyntax::Hbm => Self::Hbm,
            MemoryTierSyntax::Sram => Self::Sram,
            MemoryTierSyntax::Reg => Self::Reg,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hbm => "HBM",
            Self::Sram => "SRAM",
            Self::Reg => "REG",
        }
    }

    /// Only adjacent hops along `HBM <-> SRAM <-> REG` are legal hardware transfers.
    #[must_use]
    pub const fn can_transfer_to(self, dst: Self) -> bool {
        matches!(
            (self, dst),
            (Self::Hbm, Self::Sram)
                | (Self::Sram, Self::Reg)
                | (Self::Reg, Self::Sram)
                | (Self::Sram, Self::Hbm)
        )
    }

    /// Concrete fix hint for moving a tensor from `self` to `target`.
    #[must_use]
    pub const fn move_hint(self, target: Self) -> &'static str {
        match (self, target) {
            (Self::Hbm, Self::Reg) => {
                "stage through SRAM first: `load_reg(load_sram(x))` (direct HBM -> REG is illegal)"
            }
            (Self::Reg, Self::Hbm) => {
                "spill through SRAM first: `store_hbm(store_sram(x))` (direct REG -> HBM is illegal)"
            }
            (Self::Hbm, Self::Sram) => "move from HBM to SRAM with `load_sram(x)`",
            (Self::Sram, Self::Reg) => "move from SRAM to REG with `load_reg(x)`",
            (Self::Reg, Self::Sram) => "move from REG to SRAM with `store_sram(x)`",
            (Self::Sram, Self::Hbm) => "move from SRAM to HBM with `store_hbm(x)`",
            (Self::Hbm, Self::Hbm) | (Self::Sram, Self::Sram) | (Self::Reg, Self::Reg) => {
                "tensor is already in the target memory tier; remove the redundant transfer"
            }
        }
    }
}

impl fmt::Display for MemoryTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
