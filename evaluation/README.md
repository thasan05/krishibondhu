# Comparing models

`compare_models.py` sends labelled crop photos to two models with the app's own diagnosis prompt and counts how often each one names the right crop and disease:

- **gemma**: the app's existing Gemma path, with its usual fallback between Gemma models.
- **claude**: `claude-opus-5-6`.

Use it before deciding on any switch. It does not change the app, which still uses only Gemma. The hackathon rules also require Gemma to be the only model, so check them before switching the app itself.

No photos, labels or results are included. You need to supply the photos.

## Photos

One folder per crop, and inside it one folder per disease:

```
photos/
  rice/
    blast/
      photo1.jpg
    sheath_blight/
      photo2.jpg
    healthy/
      photo3.jpg
  potato/
    late_blight/
      photo4.jpg
```

- The folder names are the correct answers. Use the same spelling everywhere, and `healthy` for healthy plants.
- The models choose from the folder names, so this is easier than a real farmer's question. To add a wrong choice, make an empty folder for a disease you have no photo of.
- JPG, PNG or WebP, up to 7 MB each.
- Have someone who knows crop diseases confirm each label. A wrong label counts against the model that was right.
- Use photos like the ones farmers send, and the same photos for both models. With fewer than about 100, a small difference means little.
- Ask permission before using a farmer's photo, and remove its location data first. The photos go to Google and Anthropic.

`evaluation/photos/` is ignored by git, so you can keep them there.

## Run it

```bash
pip install -r evaluation/requirements.txt
export GEMMA_API_KEY=...
export ANTHROPIC_API_KEY=...

python evaluation/compare_models.py evaluation/photos --limit 5    # a cheap trial
python evaluation/compare_models.py evaluation/photos
```

Each photo is one paid Claude request. Use `--delay 5` if the free Gemma key hits its rate limit, and `--provider gemma` or `--provider claude` to run only one.

## Results

Each run makes a folder in `evaluation/results/`:

- `summary.md`: the scores, side by side and for each disease. A photo counts only if both requests went through.
- `replies.csv`: every full reply, with token counts and two empty columns for an agronomist.

"Said it could not tell" is counted apart from "Wrong disease", because sending a farmer to the agriculture office is safer than a wrong diagnosis.

## Dosage advice needs an agronomist

The scores cover the crop and the disease only. They say nothing about whether the treatment, dose or safety advice is right, and wrong pesticide advice can harm people and crops. Before any switch, a qualified agronomist should read the advice in `replies.csv` for both models and fill in the last two columns.

## Tests

```bash
python -m unittest discover -s evaluation
```

They use stand-in models and make no requests.
