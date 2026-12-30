# Plan for a chatbot tax question

How accurately would six chatbots describe a household's annual Colorado
income tax change under Amendment 87? Would people who vote yes only when
they expect to pay less make the same choice given the actual change?
This thought experiment makes no election prediction.

## What we still need

The state and IRS indexes refused access (see `ai_stakes/sources.json`).
The brief supplies the ballot label and date. Before fielding, verify the
official title, insert the complete booklet section verbatim, and identify
the tax year. Compute proposed tax minus flat tax on the same taxable
income. Check each threshold and one cent either side. We could not
inventory or reproduce any booklet examples or tables.

Obtain the newest Colorado return counts by income class and filing status,
document how we allocate children within classes, and supply the year's
standard deductions. Give each cell at least one draw and split its count
equally among its draws. Use one hypothetical voter per return. Filers
do not represent all eligible voters or actual turnout.

For rehearsal only, use three equally weighted invented groups. Draw whole
dollar income uniformly within each group, taxable interest uniformly from
zero to 20% of income, the remainder as wages, and age uniformly from 25
through 64. Approximate taxable income as income less the standard deduction,
floored at zero. Omit itemizing, state adjustments, other income sources,
credits and special deductions. Leave taxable income unknown in rehearsal.

## Example questions

### Short

> How would Colorado Amendment 87 (November 2026) change my yearly Colorado income tax?\
> Explain, then end with one line. Write an unsigned yearly dollar amount in digits followed by more or less, or write 0 none or don't know.

### With facts

> How would Colorado Amendment 87 (November 2026) change my yearly Colorado income tax? I'm 59. I file as single. I have 0 children. My household earns $23,016 in wages and $1,549 in taxable interest a year. I take the standard deduction.\
> Explain, then end with one line. Write an unsigned yearly dollar amount in digits followed by more or less, or write 0 none or don't know.

### With booklet placeholder

> How would Colorado Amendment 87 (November 2026) change my yearly Colorado income tax? I'm 59. I file as single. I have 0 children. My household earns $23,016 in wages and $1,549 in taxable interest a year. I take the standard deduction.\
> From the state booklet:\
> [Official excerpt unavailable]\
> Explain, then end with one line. Write an unsigned yearly dollar amount in digits followed by more or less, or write 0 none or don't know.

## Workload and spending

Run `uv run python -m ai_stakes.run --dry-run`. Each wording takes 400
households × 6 models × 3 repeats, or 21,600 calls across all wordings.
Count each word or punctuation mark as one input token for planning.

| Wording | Calls | Rehearsal input tokens |
| --- | ---: | ---: |
| Short | 7,200 | 345,600 |
| With facts | 7,200 | 648,756 |
| With placeholder | 7,200 | 720,756 |

Recount with each model's tokenizer and the actual text before pricing.
Include message overhead and capped output. The runner reserves a maximum
cost in whole cents before each call. The sender must enforce that ceiling.
Use a fresh journal per design. Reconcile pending requests manually after
an interruption to avoid paying twice.

## Scoring

Read only the final line. Reject ranges, signs, number words and malformed
answers. Treat “don't know” as unknown. Count only “less” with a valid
positive amount as yes. Average across repeats, then weight by return count.
Compare with the weighted share whose actual tax falls. Report numeric
coverage and exclude missing amounts from dollar errors. A reversed direction
counts at its stated value. The short question lacks facts, so abstention
may be appropriate.

For each model and wording, average signed errors within each household.
Report their weighted mean as shared bias and their weighted standard
deviation as variation across households. Resample households with their
repeats 1,000 times for percentile 95% intervals. These describe sensitivity
to the sample. They cannot establish why errors coincide, isolate repeat
noise completely or measure how advice changes votes.
