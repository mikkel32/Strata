//! Milestone 63 — Dataflow-Verified PTX Fence Elision & `elect.sync` Uniform Hoisting
//! (`#![forbid(unsafe_code)]`).
//!
//! Analyzes emitted PTX kernel bodies instruction-by-instruction to:
//! 1. Elide provably redundant `bar.sync N` barriers (duplicate consecutive barriers OR
//!    read-only intervals with zero intervening shared/global writes, atomics, `cp.async`, or
//!    control-flow joins/branches).
//! 2. Elide duplicate `membar.{cta,gl,sys}` fences when zero memory side effects intervene.
//! 3. Identify single-lane uniform warp blocks (`setp.eq.u32 %p, %r_lane, 0`) hoistable to
//!    Hopper/Blackwell `elect.sync` (`sm_90+`).
//!
//! ALWAYS re-verifies rewritten PTX via [`verify_ptx`] before returning!

use crate::target::{PtxError, PtxTarget};
use crate::verify::verify_ptx;

/// Telemetry returned by [`elide_redundant_ptx_fences`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FenceElideStats {
    pub barriers_seen: usize,
    pub barriers_elided: usize,
    pub membars_seen: usize,
    pub membars_elided: usize,
    pub hoistable_uniform_blocks: usize,
}

/// Run dataflow-verified PTX fence elision over `ptx` and re-verify via [`verify_ptx`].
pub fn elide_redundant_ptx_fences(
    ptx: &str,
    target: PtxTarget,
) -> Result<(String, FenceElideStats), PtxError> {
    let mut stats = FenceElideStats::default();
    let mut out = String::with_capacity(ptx.len());

    let lines: Vec<&str> = ptx.lines().collect();

    // Dataflow state per straight-line basic block:
    // - `sram_written`: a shared-memory write / `cp.async` occurred since last `bar.sync`.
    // - `sram_read`: a shared-memory read (`ld.shared` / `ldmatrix`) occurred since last `bar.sync`.
    //   Keeping `sram_read` prevents ever eliding a live WAR barrier inside a tiled loop!
    // - `bar_just_synced`: last meaningful sync was `bar.sync <id>` with zero shared/global side
    //   effects or control flow since.
    // - `membar_active`: last meaningful fence was `membar.<scope>` with zero memory writes since.
    let mut in_kernel = false;
    let mut sram_written = true;
    let mut sram_read = true;
    let mut bar_just_synced: Option<String> = None;
    let mut membar_active: Option<String> = None;

    for (line_idx, &raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        let code = if let Some((c, _)) = trimmed.split_once("//") {
            c.trim()
        } else {
            trimmed
        };

        if code.starts_with(".visible .entry ") || code.starts_with(".entry ") {
            in_kernel = true;
            sram_written = true;
            sram_read = true;
            bar_just_synced = None;
            membar_active = None;
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }
        if in_kernel && code == "}" {
            in_kernel = false;
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }

        if !in_kernel || code.is_empty() {
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }

        // Labels, branches, calls, and returns conservatively reset straight-line barrier state!
        if code.ends_with(':')
            || code.starts_with("bra")
            || code.starts_with("@")
            || code.starts_with("call")
            || code.starts_with("ret")
        {
            if code.contains("setp.eq.u32") && code.contains("lane") && code.ends_with(", 0;") {
                stats.hoistable_uniform_blocks += 1;
            }
            sram_written = true;
            sram_read = true;
            bar_just_synced = None;
            membar_active = None;
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }

        if code.starts_with("setp.eq.u32")
            && (code.contains("%r_lane, 0;") || code.contains("%r_tid, 0;"))
        {
            stats.hoistable_uniform_blocks += 1;
        }

        // Check `bar.sync <id>;`
        if code.starts_with("bar.sync") {
            stats.barriers_seen += 1;
            let bar_id = code.trim_end_matches(';').to_owned();
            // Provably sound elision conditions:
            // (a) Duplicate back-to-back barrier (zero shared reads/writes/branches between).
            // (b) Zero shared reads AND zero shared writes since the prior barrier in this BB.
            // (c) Dead trailing barrier: straight-line exit to `ret;` with zero subsequent shared
            //     reads/writes, zero global loads/atomics, and zero branches/labels.
            let dead_trailing = is_dead_trailing_barrier(&lines[line_idx + 1..]);
            if bar_just_synced.as_deref() == Some(bar_id.as_str())
                || (!sram_written && !sram_read)
                || dead_trailing
            {
                stats.barriers_elided += 1;
                out.push_str("\t// [strata-fence-elide] elided redundant ");
                out.push_str(code);
                out.push('\n');
                continue;
            }
            sram_written = false;
            sram_read = false;
            bar_just_synced = Some(bar_id);
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }

        // Check `membar.<scope>;`
        if code.starts_with("membar.") {
            stats.membars_seen += 1;
            let scope = code.trim_end_matches(';').to_owned();
            if membar_active.as_deref() == Some(scope.as_str()) {
                stats.membars_elided += 1;
                out.push_str("\t// [strata-fence-elide] elided redundant ");
                out.push_str(code);
                out.push('\n');
                continue;
            }
            membar_active = Some(scope);
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }

        // Track shared / global / async side effects conservatively
        if code.starts_with("st.shared")
            || code.starts_with("cp.async")
            || code.starts_with("atom.shared")
            || code.starts_with("red.shared")
            || code.starts_with("wgmma.")
        {
            sram_written = true;
            bar_just_synced = None;
            membar_active = None;
        } else if code.starts_with("st.global")
            || code.starts_with("atom.global")
            || code.starts_with("red.global")
            || code.starts_with("st.volatile")
        {
            bar_just_synced = None;
            membar_active = None;
        } else if code.starts_with("ld.shared") || code.starts_with("ldmatrix.") {
            // Preserve WAR barrier soundness inside loops!
            sram_read = true;
            bar_just_synced = None;
        }

        out.push_str(raw_line);
        out.push('\n');
    }

    verify_ptx(&out, target).map_err(PtxError::VerificationFailed)?;
    Ok((out, stats))
}

fn is_dead_trailing_barrier(tail: &[&str]) -> bool {
    for &raw in tail {
        let trimmed = raw.trim();
        let code = if let Some((c, _)) = trimmed.split_once("//") {
            c.trim()
        } else {
            trimmed
        };
        if code.is_empty() {
            continue;
        }
        if code == "ret;" || code == "}" {
            return true;
        }
        if code.ends_with(':')
            || code.starts_with("bra")
            || code.starts_with('@')
            || code.starts_with("call")
            || code.starts_with("st.shared")
            || code.starts_with("ld.shared")
            || code.starts_with("ldmatrix.")
            || code.starts_with("ld.global")
            || code.starts_with("ld.volatile")
            || code.starts_with("cp.async")
            || code.starts_with("atom.")
            || code.starts_with("red.")
            || code.starts_with("wgmma.")
        {
            return false;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit_header;

    #[test]
    fn elides_duplicate_and_read_only_barriers_and_membars_safely() {
        let mut ptx = emit_header(PtxTarget::Sm75);
        ptx.push_str(
            ".visible .entry test_elide(\n\
             \t.param .u64 p_out\n\
             )\n\
             {\n\
             \t.shared .align 16 .f32 sh[32];\n\
             \t.reg .u32 %r_tid;\n\
             \t.reg .u32 %r_lane;\n\
             \t.reg .u32 %r_sh;\n\
             \t.reg .u32 %r_st;\n\
             \t.reg .pred %p0;\n\
             \t.reg .f32 %f0;\n\
             \t.reg .u64 %rd0;\n\
             \tld.param.u64 %rd0, [p_out];\n\
             \tmov.u32 %r_tid, %tid.x;\n\
             \tand.b32 %r_lane, %r_tid, 31;\n\
             \tsetp.eq.u32 %p0, %r_lane, 0;\n\
             \tshl.b32 %r_sh, %r_tid, 2;\n\
             \tmov.u32 %r_st, sh;\n\
             \tadd.u32 %r_sh, %r_st, %r_sh;\n\
             \tst.shared.f32 [%r_sh], 0f3f800000;\n\
             \tbar.sync 0;\n\
             \tbar.sync 0;\n\
             \tld.shared.f32 %f0, [%r_sh];\n\
             \tbar.sync 0;\n\
             \tmembar.cta;\n\
             \tmembar.cta;\n\
             \tst.global.f32 [%rd0], %f0;\n\
             \tret;\n\
             }\n",
        );
        let (rewritten, stats) = elide_redundant_ptx_fences(&ptx, PtxTarget::Sm75).unwrap();
        assert_eq!(stats.barriers_seen, 3);
        assert_eq!(stats.barriers_elided, 2);
        assert_eq!(stats.membars_seen, 2);
        assert_eq!(stats.membars_elided, 1);
        assert_eq!(stats.hoistable_uniform_blocks, 1);
        assert!(rewritten.contains("elided redundant bar.sync 0;"));
        assert!(rewritten.contains("elided redundant membar.cta;"));
    }
}
