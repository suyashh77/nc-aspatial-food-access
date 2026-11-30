# CLAUDE.md

Read `README.md` for the layout and `PIPELINE_GUIDE.md` for the method. If this repo sits inside the project folder, also read `../../CLAUDE.md`.

Rules:
1. Open the review databases read-only (`?mode=ro`). A data change means a new freeze and a new checksum.
2. Never refit the step 2/3 topic model: it renumbers topics and voids the human topic check.
3. Pipeline A stays Teresa's method. Improvements go in Pipeline B, one switch each, tested against A. B never writes into `NC Pipeline/`.
4. Licensed data (Advan, SafeGraph/Dewey) never goes to git, Drive, email or outside services.
5. After any pipeline change, update `PIPELINE_GUIDE.md` with a changelog line and keep the tests green.
6. Ask the owner before pushing.
