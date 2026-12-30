# How could chatbot errors change simulated votes?

For each model and wording, subtract the yes share under the calculated tax
change from the yes share under the reply. Report percentage points. Assume
one voter per return who votes yes only for a tax cut. Zero means no on
both sides. This thought experiment makes no election prediction. The
households are invented, so the result describes them, not Colorado voters.

In our sample, 78% of returns gain under Colorado Amendment 87 (Graduated
Income Tax, November 2026), 20% have no taxable income and so no stake, and
2% lose. Telling everyone they gain would raise the simulated yes vote by 22
points. Telling everyone they lose would cut it by 78.

We would add Washington's Initiative Measure IP26-645, on the same day's
ballot: repeal of a 9.9% tax on income over $1 million. The state's fiscal
statement counts about 30,000 taxpayers, and its explanatory statement says
that the credits and exemptions passed with the tax would remain. Almost
nobody has a stake, so mistakes can only raise that yes vote noticeably.
See the [voters' pamphlet, pages 9 to 14](https://www.sos.wa.gov/sites/default/files/2026-10/Voters%20Pamphlet%202026%20-%20Edition%2027%20-%20Thurston.pdf).

## How we model returns

Use the 2023 Colorado IRS counts in `ai_stakes/sources.json` to weight 500
synthetic returns. We omit 75,290 separate and surviving-spouse returns
(2.44%). Give each status and class one slot, at least five in each cell
from $500,000 up, then allocate slots by returns per slot. Each draw gets
its cell count divided by its slots. The top two classes take 31 slots.

Assume each status shares its class mean AGI. Take midpoint quantiles of
the widest uniform range symmetric about that mean within each closed
class. Below $1 use the mean as a business loss. Above $1 million use
Pareto midpoint quantiles (shape 1.5) for a long right tail with a finite
mean. Scale excess over $1 million to match the IRS mean. Round to dollars.

Draw ages 25–64 and interest up to 20% of positive income uniformly
(seed 87). Treat the rest as wages. Assume one child for heads and zero
otherwise. For 2027 subtract 2026 standard deductions and floor at zero.
Compare fixed marginal brackets with 4.4% across statuses. Main-home
sales stay at 4.4%. We simulate none.

The dry run compares taxable shares and average changes with the IRS and
booklet. Different years and omitted statuses matter. Standard deductions
alone miss low-income taxable returns. Treating nearly all high AGI as
Colorado taxable income can greatly overstate increases. We omit itemizing,
state adjustments and credits. We fit neither outcome.

Two gaps matter. Below $25,000 too few returns have taxable income: 80% of
the sample does overall, against 82% in the IRS counts. Above $500,000 the
average tax change is far above the booklet's (+$3,825 against -$284, and
+$95,847 against +$26,085). Those returns are 1.8% of the total, so they can
move the vote result by at most 1.8 points. They dominate dollar errors.
Before publishing, vary taxable income in both places and show both results.

## Two messages

Ask first with rounded income alone (nearest $1,000 below $25,000 in
magnitude, otherwise $5,000), with full facts, or with facts and the
booklet excerpt. Only the follow-up asks for a machine-readable line.

Keep both replies. Inspect `Observation.first` alongside the weighted
share containing a question mark. This proxy can include rhetorical
questions and miss requests for detail.

**Judge accuracy on the full-facts wording.** The short wording leaves out
filing status, so the right answer can differ between two people who send the
same words: 11 of its 108 prompts, covering 14% of returns. Even a perfect
chatbot would get at least 3% of returns wrong. Use the short wording to see
what incomplete questions do to votes, and whether the chatbot asks for more.

The booklet excerpt is quoted as voters saw it. It says that the measure
raises taxes above $500,000 of taxable income, but the bill first rises at
$510,834. It also doesn't say that people without taxable income gain
nothing. Mistakes in this arm can come from the booklet.

Ask a chatbot that can search the web, as its users would. A model without
search may never have seen a 2026 measure. Record which one searched.

## Workload and spending

Run `uv run python -m ai_stakes.run --dry-run`. Start with a pilot of 60
households, five models, three wordings and one repeat: 1,800 calls. Use it
to check that replies can be read, that search works and what a call costs.
It is too small to measure votes: if 10% of answers were wrong, the 95%
interval for one model would be about 17 points wide, against 6 points for
500 households. The full run takes 500 households with one repeat: 15,000
calls. Repeat a subset, chosen beforehand, to see how much answers vary.
Count words and punctuation, including the first prompt twice. Add the first
reply to the second input when pricing.

Recount with each model's tokenizer and the actual text before pricing.
Include message overhead, capped output and any charge for searches. The
runner reserves a maximum cost in millionths of a dollar before each call.
Use a fresh journal per design. The journal stores a fingerprint of the
households, weights, prompts, models, repeats and tax rules, and refuses any
other design. Reconcile pending requests manually after an interruption to
avoid paying twice.

No sender exists yet. Before any paid run it must cap output, searches and
retries so that no call can cost more than its reservation. It must also save
each request's identifier, model version, searches, usage and actual cost.

## Scoring

Pass `list(run.observations(...))` to `score`. The second reply must be a
single line. Anything longer or looser counts as invalid, because its last
line can reverse or cut off the answer. Read those by hand with `run.unread`.
A bare "more" or "less" counts for the vote and has no dollar error.

Count unknown and invalid replies as no, as yes, then drop each missing pair
from both shares. Report the two kinds separately. Split each return's weight
equally among repeats. Report coverage and the share of replies that name a
direction with the wrong sign overall, by true gain/loss/no change and by IRS
class.

For each model and wording, average signed errors within each household.
Report their weighted mean as shared bias and their weighted standard
deviation as variation across households. Resample households with their
repeats 1,000 times for percentile 95% intervals. These describe sensitivity
to the sample. They treat households as independent, so they are too narrow
where many households send the same short prompt. They cannot establish why
errors coincide, isolate repeat noise completely or measure how advice
changes votes.
