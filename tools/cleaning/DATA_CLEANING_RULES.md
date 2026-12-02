# Data cleaning rules

These rules decide which images are removed from the dataset before training.
They were written **before** reviewing, and they apply the same way to every class
(military, civilian, neither) and every split (train, val, test).

## Ground rules

1. **Remove only images that break a rule below.** Never remove an image because it is
   *hard* (small, far away, dark, hazy, backlit, partly hidden). Hard photos are real photos.
2. **Never look at the model's predictions while reviewing.** Removing the images a model
   gets wrong would make its score look better than it really is. This matters most for val and test.
3. **Every removal gets a reason code** (below), recorded in `exclusions.csv`.
4. **When unsure, keep the image.**

## Remove the image if...

| Code | Rule | Examples |
|---|---|---|
| `not_photo` | It is not a photograph: poster, flyer, brochure, infographic, comparison chart, box art, drawing, cartoon, clip art, quote image | "C-17 vs Y-20" comparison, "Republic Day" flyer, cartoon birds, bird silhouettes clip art |
| `satellite` | It is a satellite or map view looking straight down from orbit | airport or airbase seen from space |
| `no_object` | The aircraft / bird / drone cannot be found in the image at all | troops in a field, a ladder by a fence, an empty parking lot, an empty sky, a person with no drone visible |
| `part_only` | Only a part is visible and you could not tell what kind of object it is from this image alone | view out of a cockpit, close-up of a wing surface, interior shots |
| `screenshot` | Video or app screenshot with large overlays (subtitles, channel logos, UI) covering much of the image | news/TV frames with big captions |
| `toy_model` | A toy, RC model or scale model presented as the object | RC helicopter in `neither`, plastic model kits |
| `wrong_label` | The object belongs to a different class | an airliner in `military`, a fighter jet in `civilian` |
| `duplicate` | The same photo (or a near-identical video frame) already appears elsewhere. Keep one copy; if the copies are in different splits, keep the one in **train** | the same parking-lot drone photo several times, the same person on a beach |

## Keep the image (not a reason to remove)

- Small or distant objects, as long as you can find them.
- Several objects in one photo (formations, flocks).
- Aircraft on the ground, in hangars, on ships, with people around them.
- Business jets and regional jets in `civilian`: they are civilian aircraft.
- Military transports and tankers that look like airliners: they are still military.
- Stock-photo watermarks (iStock, Shutterstock, Alamy, Dreamstime, Getty) and photo credit lines,
  **unless** the watermark covers the object. Watermarks are handled by cropping, not by removing
  the image (see "Open decisions").

## Open decisions

- **Watermarked stock photos in `neither`.** About 1 in 5 bird/drone photos carries a stock watermark,
  and only `neither` has them, so the watermark itself is a shortcut. Removing them all would cut
  `neither` too much (there are almost no spare bird/drone images). Plan: keep them for now; the
  object-crop step removes most of the watermark. Revisit if Grad-CAM still lights up on watermarks.
- **Airliners.net credit lines in `civilian`.** `preprocess.py` already cuts the bottom 4%; the faint
  "AIRLINERS.NET" text at the top of some photos stays. Same plan: handled by the crop step.
