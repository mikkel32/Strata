use std::fmt;

use strata_syntax::ast::MemoryTierSyntax;

/// Explicit hardware memory hierarchy tiers enforced by the Strata type system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryTier {
    Hbm,
    Sram,
    /// Blackwell (`sm_100a` / B200) dedicated 256 KiB/SM Tensor Memory for `tcgen05` accumulators.
    Tmem,
    Reg,
}

impl MemoryTier {
    #[must_use]
    pub const fn from_syntax(syn: MemoryTierSyntax) -> Self {
        match syn {
            MemoryTierSyntax::Hbm => Self::Hbm,
            MemoryTierSyntax::Sram => Self::Sram,
            MemoryTierSyntax::Tmem => Self::Tmem,
            MemoryTierSyntax::Reg => Self::Reg,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hbm => "HBM",
            Self::Sram => "SRAM",
            Self::Tmem => "TMEM",
            Self::Reg => "REG",
        }
    }

    /// Only adjacent hardware hops along `HBM <-> SRAM <-> {REG, TMEM}` and `TMEM <-> REG` are legal.
    #[must_use]
    pub const fn can_transfer_to(self, dst: Self) -> bool {
        matches!(
            (self, dst),
            (Self::Hbm, Self::Sram)
                | (Self::Sram, Self::Reg)
                | (Self::Reg, Self::Sram)
                | (Self::Sram, Self::Hbm)
                | (Self::Sram, Self::Tmem)
                | (Self::Tmem, Self::Sram)
                | (Self::Tmem, Self::Reg)
                | (Self::Reg, Self::Tmem)
        )
    }

    /// Concrete fix hint for moving a tensor from `self` to `target`.
    #[must_use]
    pub const fn move_hint(self, target: Self) -> &'static str {
        match (self, target) {
            (Self::Hbm, Self::Reg) => {
                "stage through SRAM first: `load_reg(load_sram(x))` (direct HBM -> REG is illegal)"
            }
            (Self::Hbm, Self::Tmem) => {
                "stage through SRAM first: `load_tmem(load_sram(x))` (direct HBM -> TMEM is illegal)"
            }
            (Self::Reg, Self::Hbm) => {
                "spill through SRAM first: `store_hbm(store_sram(x))` (direct REG -> HBM is illegal)"
            }
            (Self::Tmem, Self::Hbm) => {
                "drain TMEM via REG/SRAM first: `store_hbm(store_sram(load_reg(x)))` (direct TMEM -> HBM is illegal)"
            }
            (Self::Hbm, Self::Sram) => "move from HBM to SRAM with `load_sram(x)`",
            (Self::Sram, Self::Reg) | (Self::Tmem, Self::Reg) => "move to REG with `load_reg(x)`",
            (Self::Sram, Self::Tmem) => "stage into Blackwell Tensor Memory with `load_tmem(x)`",
            (Self::Reg, Self::Tmem) => "store registers into Blackwell TMEM with `store_tmem(x)`",
            (Self::Reg, Self::Sram) | (Self::Tmem, Self::Sram) => {
                "move to SRAM with `store_sram(x)`"
            }
            (Self::Sram, Self::Hbm) => "move from SRAM to HBM with `store_hbm(x)`",
            (Self::Hbm, Self::Hbm)
            | (Self::Sram, Self::Sram)
            | (Self::Tmem, Self::Tmem)
            | (Self::Reg, Self::Reg) => {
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
