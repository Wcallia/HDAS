# Training diagnostics figure contract

Question: do the fixed 32k training logs establish a stable training regime?
Claim boundary: show all four seeds and fixed training windows; reaching 32k is not convergence proof.
Quantitative grid, two columns (Flat-MAPPO / Adapted MADQN), first row completed-episode four-cell macro WSR,
second row optimizer loss. Top row shows learning outcomes; bottom row optimizer behavior, which cannot substitute for WSR.
Different loss scales/definitions are explicit. The source table retains each cell and every update/episode remains archived.
No final-test results are used. Eight fixed 4k windows; incomplete tails retained but excluded from completed-episode curve.
Each line is one training seed (not a mean); no CI implied. Matplotlib/Python follows the existing Python experiment workflow.
Report artifact, not a manuscript submission. 180 x 130 mm; 8pt text minimum; SVG/PDF/PNG; alignment and collision QA.
