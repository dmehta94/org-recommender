# org-recommender

Suggests employers that resemble the organizations already in [jobs-feed](https://github.com/dmehta94/jobs-feed)'s `orgs.csv`. This is a private baseline. Dev plans to build his own version later, as a public project.

## What it does

1. **Collects candidate employers.** These come from jobs-feed postings whose employer isn't in `orgs.csv` (Edtech.com, City & State, NYN Jobs and the other boards), plus a dozen searches of Tech Jobs for Good. Agency feeds (NYC Jobs, StateJobsNY, USAJOBS) are left out because the collector already reads them.
   City & State and NYN Jobs rarely add candidates. Their RSS feeds list only the newest dozen or so postings, and jobs-feed keeps only those with data or research titles in places Dev can work, so most days none get through (since October, only the NYC Independent Budget Office has). That's expected, not a bug.
   Tech Jobs for Good's search cards carry only a short snippet, so each card's posting page is read for its full description, capped like every other source. Descriptions are cached by URL in `data/tjfg_details.json`, so a daily run reads only new cards (at most 150, a second apart). A card whose page can't be read keeps its card text and is tried again the next day.
   It also reads the [Civic Tech Field Guide](https://civictech.guide) directory, through its public API (no key; data under CC BY 4.0), once a week. It keeps active US organizations (nonprofits, government, research groups, think tanks, advocacy groups) and caches them in `data/ctfg_directory.json`. A directory entry that matches a target or a job-board candidate adds its description to that employer's mission view. Any other entry becomes a candidate with no postings: it's ranked on the mission view alone and reported in its own list, with its website.
2. **Keeps a running profile** of each employer's postings in `data/profiles.json` for 180 days, so a target organization with nothing open today still has text to compare against.
3. **Represents each employer two ways.** Each view is the mean of its postings' TF-IDF vectors, or sentence-embedding vectors on Sundays.
   - **Role view:** the full postings whose titles look like Dev's work. That's jobs-feed's own title rule (data, research, analyst, evaluation, policy and similar, minus senior, sales, clinical and software-engineering titles), without its curriculum and instructional-design titles, plus GIS and spatial work. Targets and candidates are filtered the same way. An employer with no such postings has no role view and is scored on the mission view alone.
   - **Mission view:** the opening of each posting plus impact-area tags, which mostly describe the employer.
4. **Scores each candidate.** A view's score is the mean cosine similarity to the candidate's 3 nearest targets, minus half its similarity to the nearest employer Dev turned down for its work. The final score mixes the two views.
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

`labels.csv` holds one row per decision: `employer,label,date,note,reason`, where label is `yes` or `no`. A no's reason is `work` (not his kind of work or employer) or `hard_line` (ideology, national security, finance, charter schools, policing, or another hard line). A yes leaves reason blank.
- **Work no:** the employer leaves the suggestions and pushes similar ones down.
- **Hard-line no:** the employer leaves the suggestions but doesn't push similar ones down, since the reason is the employer, not its work. Hard-line no's are also left out when the labels choose the role/mission weight.
- **Yes:** the employer counts as a target until it's added to jobs-feed's `orgs.csv`.

## Unanswered suggestions

`data/history.json` records the ISO weeks each employer was suggested in. An employer suggested in 2 earlier weeks with no yes or no is set aside for 8 weeks after the second one. It isn't counted as a no, because skipping a week isn't the same as declining.

## Running

```
JOBS_FEED=path/to/jobs-feed python -m recommender.run          # OFFLINE=1 skips Tech Jobs for Good
python -m pytest -q tests
```

The workflow runs daily at 06:47 UTC, after jobs-feed's backup collection, and on Sundays at 07:47 UTC with embeddings. It commits `data/`.
