# Figures from all three analyses

[Open the figure collection](index.html). The gallery contains 55 image files: 18 SCOPe40, 19 midi-plus/Pfam, and 18 time-split. Some notebook images also have separately saved exports; these are retained rather than silently discarded.

All saved PNG outputs from notebooks 277 (10), 252 (4), and 280 (9) are included. Related report exports include the 0.5 calibration figures recovered from commit d09b7253caa9b87225537ad990cd42ec3b287a6f. The collection also includes two new SCOPe40 comparisons and the updated 0.6 pilot leaderboard screenshot. The archive records image hashes, source files, source checkout commits, and the original notebook captions in manifest.json. Source checkout commits identify the checkout; image hashes identify the exact recovered bytes.

New SCOPe40 panels use 5,713 fixed queries and database-relative denominators. Historical panels retain their original denominators and are labeled accordingly. The alphabet comparison is sorted by 0.6 fold sensitivity, with Fold first, then Superfamily and Family. The settings remain selected by family sensitivity, so the reorder does not change the comparison.

Missing 0.6 panels are stated on the page: per-query curves, shuffled controls, combined alphabets and calibration; a full nine-species Pfam comparison; and a time-split held-out evaluation. The time-split pilot has no held-out test instances. Historical plots are not substitutes for those missing results.

Rebuild with scripts/build_benchmark_figure_gallery.py, passing --source-scope, --source-results, --source-midi (the source checkouts), and --leaderboard-image. The source-results checkout must contain the recorded calibration commit. The comparison plots are rebuilt separately with scripts/compare_scope40_versions.py. The gallery is static and works offline; it has no external scripts or fonts. Its image files must remain beside index.html.
