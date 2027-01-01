# Native learning runs on demand

All five scheduled runs on `e154923` failed at Clippy. Rust 1.101 flagged
unnecessary closures in EXIF conversion and fill progress. The EXIF warning
also failed the regular push build. The conversion now calls Rawler's
`as_f32` after checking both fields, and fill progress uses `then_some`.

The daily trigger is gone so a toolchain change cannot generate another
failure email every morning on unchanged code. Run the three-platform
matrix with `gh workflow run native-learning.yml`. Add `-f verify_corpus=true`
to include the installed reconstruction model. Push, pull request and
release triggers are unchanged.
