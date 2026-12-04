# LVIS seen/unseen review: evidence from COCO overlap (P3, 2026-11-30)

**Status (2026-12-02): P3 (Divya) and P5 (Sharvani) accepted the 25% rule below.** The reviewed file is `data/lvis_category_review_p3.json` (P2's proposal with the rule applied: 118 categories moved to seen, giving 360 seen / 843 unseen of 1,203; `pipe` kept seen; P2's `validate_category_review` passes). P5 added `team_review.p5` in commit `e367576`; both agreement references are now recorded. Binding to the official annotations succeeded; production status and artifacts: [`p2_lvis_production.md`](p2_lvis_production.md). P2's original proposal
(`data/lvis_category_proposal.json` on `p2/complete-data-handoffs`) labels 242 LVIS categories seen and 961 unseen
from WordNet relations. LVIS images are COCO images, so we can also check the labels against the data: for every
LVIS-val object, `scripts/p3_category_overlap.py` finds the best mask IoU with any COCO train/val annotation on the
same image. An object with IoU >= 0.5 is, in effect, also a COCO object (the corrector was trained on COCO masks),
whatever its LVIS name. Counts are raw LVIS-val annotations, before P2's object filters. Per-category numbers: `results/category_overlap/category_overlap.csv` (CPU job 67032723).

## Result

| proposed | categories with val objects | objects | share of objects matching a COCO object |
|---|---|---|---|
| seen | 216 | 101693 | 47.6% |
| unseen | 819 | 143014 | 5.1% |

The proposal separates the two groups well overall (seen objects are not 100% matched because COCO does not
annotate every instance LVIS does). But **118 proposed-unseen categories (8783 objects) have at least
25% of their objects matching a COCO object**, mostly as clothing on a COCO person, containers that COCO labels
bottle/cup/bowl, and near-synonyms (control/remote, cub/bear, urinal/toilet, stool/chair, mattress/bed).

## Proposed rule (to agree)

1. **unseen** = proposed unseen **and** COCO overlap < 25%: 701 categories, 134231 val objects.
2. The 118 categories below are **not counted as unseen**. Label them `seen` in the review (the prepare step
   needs a label for every category; `seen` is the conservative choice for an unseen claim) with the note
   "COCO overlap >= 25%".
3. **pipe** (LVIS 786 val objects, proposed seen via COCO *fire hydrant*): the taxonomy link looks wrong and only
   0.1% of its objects match a COCO object. Either keep it seen (conservative) or relabel unseen; decide explicitly.
4. Everything else as P2 proposed.

The 25% threshold is a judgement call; at 10% another 71 categories (12,921 objects) would move. Report the
threshold with the RQ3 result.

## Proposed-unseen categories with COCO overlap >= 25%

| LVIS id | name | val objects | matching a COCO object | most common COCO category |
|---|---|---|---|---|
| 813 | 216 | 4 | 100% | sandwich |
| 619 | 225 | 1 | 100% | teddy bear |
| 937 | 232 | 1 | 100% | knife |
| 691 | 231 | 1 | 100% | cup |
| 671 | 217 | 1 | 100% | wine glass |
| 783 | 229 | 1 | 100% | handbag |
| 317 | 228 | 1 | 100% | person |
| 349 | 227 | 1 | 100% | hair drier |
| 251 | 226 | 1 | 100% | cake |
| 632 | 230 | 1 | 100% | sandwich |
| 364 | 224 | 1 | 100% | book |
| 266 | 223 | 1 | 100% | orange |
| 413 | 222 | 1 | 100% | cake |
| 383 | 221 | 1 | 100% | surfboard |
| 930 | 220 | 4 | 100% | kite |
| 731 | 219 | 1 | 100% | vase |
| 600 | 218 | 1 | 100% | person |
| 340 | 233 | 13 | 92% | bear |
| 791 | 234 | 16 | 88% | bottle |
| 394 | 235 | 23 | 83% | person |
| 732 | 236 | 17 | 82% | bottle |
| 794 | 237 | 27 | 81% | cat |
| 485 | 238 | 5 | 80% | bottle |
| 153 | 239 | 14 | 79% | handbag |
| 1177 | 240 | 443 | 75% | person |
| 573 | 241 | 19 | 74% | bottle |
| 870 | 242 | 25 | 72% | person |
| 736 | 243 | 21 | 71% | cup |
| 608 | 244 | 7 | 71% | person |
| 315 | 245 | 10 | 70% | person |
| 299 | 246 | 440 | 69% | remote |
| 79 | 247 | 19 | 68% | bed |
| 762 | 248 | 50 | 68% | kite |
| 172 | 249 | 3 | 67% | sandwich |
| 1144 | 250 | 3 | 67% | bottle |
| 1033 | 251 | 51 | 65% | person |
| 206 | 252 | 21 | 62% | cup |
| 986 | 253 | 55 | 62% | bowl |
| 680 | 254 | 15 | 60% | cup |
| 384 | 255 | 25 | 60% | horse |
| 888 | 256 | 10 | 60% | person |
| 801 | 257 | 22 | 59% | cake |
| 1120 | 258 | 7 | 57% | bicycle |
| 320 | 259 | 7 | 57% | kite |
| 935 | 260 | 71 | 55% | bottle |
| 622 | 261 | 42 | 55% | spoon |
| 1044 | 262 | 23 | 52% | carrot |
| 264 | 263 | 41 | 51% | bottle |
| 404 | 264 | 94 | 51% | suitcase |
| 1192 | 265 | 8 | 50% | bowl |
| 829 | 266 | 10 | 50% | person |
| 69 | 267 | 2 | 50% | cake |
| 1031 | 268 | 4 | 50% | bowl |
| 991 | 269 | 2 | 50% | airplane |
| 620 | 270 | 4 | 50% | person |
| 907 | 271 | 2 | 50% | pizza |
| 398 | 272 | 2 | 50% | bottle |
| 310 | 273 | 6 | 50% | sandwich |
| 1001 | 274 | 2 | 50% | person |
| 501 | 275 | 132 | 49% | sheep |
| 1018 | 276 | 128 | 49% | chair |
| 97 | 277 | 47 | 49% | book |
| 152 | 278 | 23 | 48% | person |
| 689 | 279 | 19 | 47% | bottle |
| 1136 | 280 | 237 | 47% | toilet |
| 1 | 281 | 11 | 45% | bottle |
| 555 | 282 | 9 | 44% | airplane |
| 74 | 283 | 16 | 44% | chair |
| 860 | 284 | 92 | 43% | bed |
| 651 | 285 | 33 | 42% | bottle |
| 679 | 286 | 74 | 42% | bed |
| 5 | 287 | 149 | 42% | bottle |
| 749 | 288 | 54 | 41% | person |
| 1081 | 290 | 5 | 40% | cell phone |
| 564 | 289 | 5 | 40% | bottle |
| 724 | 291 | 96 | 40% | book |
| 707 | 292 | 154 | 37% | cake |
| 205 | 293 | 11 | 36% | person |
| 979 | 294 | 263 | 36% | bottle |
| 169 | 295 | 300 | 36% | hot dog |
| 37 | 296 | 68 | 35% | donut |
| 423 | 297 | 23 | 35% | cow |
| 949 | 298 | 70 | 34% | handbag |
| 454 | 306 | 3 | 33% | person |
| 711 | 303 | 3 | 33% | suitcase |
| 939 | 304 | 3 | 33% | bottle |
| 974 | 305 | 3 | 33% | cup |
| 909 | 302 | 3 | 33% | bottle |
| 936 | 301 | 9 | 33% | kite |
| 989 | 300 | 3 | 33% | bowl |
| 191 | 299 | 15 | 33% | truck |
| 1052 | 307 | 501 | 32% | dining table |
| 1149 | 308 | 22 | 32% | sandwich |
| 277 | 309 | 702 | 30% | person |
| 1043 | 310 | 258 | 30% | person |
| 290 | 311 | 10 | 30% | bowl |
| 67 | 312 | 10 | 30% | person |
| 222 | 313 | 10 | 30% | bowl |
| 505 | 314 | 7 | 29% | car |
| 861 | 315 | 14 | 29% | teddy bear |
| 472 | 316 | 7 | 29% | hot dog |
| 589 | 317 | 1569 | 28% | person |
| 868 | 318 | 40 | 28% | boat |
| 392 | 319 | 619 | 27% | person |
| 26 | 320 | 11 | 27% | bottle |
| 832 | 321 | 217 | 27% | bottle |
| 1042 | 322 | 365 | 27% | person |
| 1111 | 323 | 15 | 27% | truck |
| 904 | 324 | 53 | 26% | bowl |
| 1143 | 325 | 38 | 26% | book |
| 658 | 326 | 329 | 26% | book |
| 814 | 327 | 115 | 26% | cup |
| 373 | 328 | 74 | 26% | oven |
| 520 | 329 | 4 | 25% | handbag |
| 470 | 330 | 4 | 25% | truck |
| 971 | 331 | 4 | 25% | person |
| 901 | 332 | 12 | 25% | backpack |
| 934 | 333 | 8 | 25% | cup |
