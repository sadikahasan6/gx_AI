//! gx_ai library root.
//! Local QA model, web/CLI server, and experimental LM tools.

pub const log = @import("log.zig");
pub const qa = @import("qa.zig");
pub const facts = @import("facts.zig");
pub const server = @import("server.zig");
pub const train = @import("train.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const bpe = @import("bpe.zig");
pub const gx_bundle = @import("gx_bundle.zig");
pub const lm_bundle = @import("lm_bundle.zig");
pub const init_cmd = @import("init_cmd.zig");
pub const lm = @import("lm.zig");
pub const lm_cmd = @import("lm_cmd.zig");
pub const skills = @import("skills.zig");
pub const docs = @import("docs.zig");
pub const rlm = @import("rlm.zig");
pub const rlm_cmd = @import("rlm_cmd.zig");
pub const lp = @import("lp.zig");
pub const trinary = @import("trinary.zig");
pub const trit_text = @import("trit_text.zig");
pub const eval_cmd = @import("eval_cmd.zig");
pub const bench_cmd = @import("bench_cmd.zig");
pub const doctor_cmd = @import("doctor_cmd.zig");

test {
    _ = @import("log.zig");
    _ = @import("qa.zig");
    _ = @import("facts.zig");
    _ = @import("server.zig");
    _ = @import("train.zig");
    _ = @import("tokenizer.zig");
    _ = @import("bpe.zig");
    _ = @import("gx_bundle.zig");
    _ = @import("lm_bundle.zig");
    _ = @import("lm.zig");
    _ = @import("lm_cmd.zig");
    _ = @import("init_cmd.zig");
    _ = @import("skills.zig");
    _ = @import("docs.zig");
    _ = @import("lp.zig");
    _ = @import("rlm.zig");
    _ = @import("rlm_cmd.zig");
    _ = @import("trinary.zig");
    _ = @import("trit_text.zig");
    _ = @import("eval_cmd.zig");
    _ = @import("bench_cmd.zig");
}
