# org-recommender

Suggests employers that resemble the organizations already in [jobs-feed](https://github.com/dmehta94/jobs-feed)'s `orgs.csv`. This is a private baseline. Dev plans to build his own version later, as a public project.

## What it does

1. **Collects candidate employers.** These come from jobs-feed postings whose employer isn't in `orgs.csv` (Edtech.com, City & State, NYN Jobs and the other boards), plus a dozen searches of Tech Jobs for Good. Agency feeds (NYC Jobs, StateJobsNY, USAJOBS) are left out because the collector already reads them.
   It also reads the [Civic Tech Field Guide](https://civictech.guide) directory, through its public API (no key; data under CC BY 4.0), once a week. It keeps active US organizations (nonprofits, government, research groups, think tanks, advocacy groups) and caches them in `data/ctfg_directory.json`. A directory entry that matches a target or a job-board candidate adds its description to that employer's mission view. Any other entry becomes a candidate with no postings: it's ranked on the mission view alone and reported in its own list, with its website.
2. **Keeps a running profile** of each employer's postings in `data/profiles.json` for 180 days, so a target organization with nothing open today still has text to compare against.
3. **Represents each employer two ways.** Each view is the mean of its postings' TF-IDF vectors, or sentence-embedding vectors on Sundays.
   - **Role view:** the full postings, which mostly describe the work.
   - **Mission view:** the opening of each posting plus impact-area tags, which mostly describe the employer.
4. **Scores each candidate.** A view's score is the mean cosine similarity to the candidate's 3 nearest targets, minus half its similarity to the nearest employer Dev turned down. The final score mixes the two views.
5. **Applies the hard lines:**
   - policing, corrections, intelligence and military employers
   - defense contractors
   - frontier AI and big-tech AI employers (DeepMind excepted)
   - charter and private schools
   - finance firms
   - employers whose every posting is somewhere Dev can't work
6. **Writes `data/suggestions.md` and `.json`.** That's the 8 top scores plus 2 where the role and mission views disagree most, because a yes or no on those teaches the weight fastest. Each suggestion names its closest targets, sample postings, and the hiring platform when a posting's URL shows one the collector can read.

## Choosing the model

- **Vectorizer:** chosen by leave-one-out. Each target is hidden in turn, and the vectorizer that ranks the hidden target higher among the candidates wins. This is a positive-unlabeled setup: some "candidates" are good employers nobody has labeled yet. So the numbers are for comparing options on the same data, not a measure of accuracy.
- **Role/mission weight:** stays at 0.5 until `labels.csv` has 12 labeled employers with profiles. After that, it's the weight from {0, .25, .5, .75, 1} with the best AUC on Dev's yeses against his nos.

## Labels

`labels.csv` holds one row per decision: `employer,label,date,note`, where label is `yes` or `no`.
- **No:** the employer leaves the suggestions and pushes similar ones down.
- **Yes:** the employer counts as a target until it's added to jobs-feed's `orgs.csv`.

## Unanswered suggestions

`data/history.json` records the ISO weeks each employer was suggested in. An employer suggested in 2 earlier weeks with no yes or no is set aside for 8 weeks after the second one. It isn't counted as a no, because skipping a week isn't the same as declining.

## Running

```
JOBS_FEED=path/to/jobs-feed python -m recommender.run          # OFFLINE=1 skips Tech Jobs for Good
python -m pytest -q tests
```

The workflow runs daily at 06:47 UTC, after jobs-feed's backup collection, and on Sundays at 07:47 UTC with embeddings. It commits `data/`.
