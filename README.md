# AI201 Project 4: r/soccer Comment Classification

## Project Overview

This project builds a classifier for public `r/soccer` posts and comments. The goal is to classify each comment by discourse type: supported football analysis, ordinary reasoned takes, unsupported hot takes, or banter/meta reaction.

The intended use case is a community tool that can help organize discussion, surface higher-quality football analysis, and separate sincere football claims from jokes or unsupported reactions. The classifier is not intended to automatically punish users.

## Model files

The fine-tuned model is not included in this repository because GitHub has file-size limits.

## Community

I chose `r/soccer`, a large public Reddit community for global football discussion. It is a good classification target because the discourse is varied: match threads contain jokes and emotional reactions, post-match threads contain tactical discussion, transfer threads contain speculation, and Daily Discussion threads mix serious arguments with fan identity and meta-commentary.

That variation makes the task harder than simple sentiment classification. Two comments can both be negative, for example, but one may be evidence-backed analysis while another is only a short hot take.

## Labels

| Label | Definition | Example posts |
|---|---|---|
| Evidence-backed analysis | A post is evidence-backed analysis when it makes a football claim and supports it with multiple concrete observations, a specific statistic, or a clear explanation of how the evidence supports the claim. | "Newcastle fans talking about a robbery. We had a controversially disallowed penalty, you had a controversially disallowed penalty. 20-8 shots, 7-3 shots on target, 64%-36% possession, 2.31-0.56 xG. Nick Pope is the only reason Newcastle had the lead to begin with. Arsenal fully deserved the win."<br><br>"Kvara has 6/6 dribbles completed, 4 chances created, 11/15 duels won, 7 passes to the final third, 6 ball recoveries, 2 interceptions, and 2 successful tackles." |
| Reasoned football take | A post is a reasoned football take when it gives a sincere football evaluation with at least one reason, observation, or causal explanation, but not enough support to qualify as evidence-backed analysis. | "His positioning is off because he hops left before jumping, and if he started slightly farther left he probably reaches the slow shot."<br><br>"I would keep the same front three next week. The movement was not perfect, but at least they stretched the pitch and gave the midfield simple passes forward." |
| Unsubstantiated hot take | A post is an unsubstantiated hot take when it gives a football verdict, prediction, criticism, or factual-sounding claim without a meaningful reason or concrete support. | "He was absolutely good enough for Barcelona."<br><br>"Signing of the window so far." |
| Banter or meta reaction | A post is banter or meta reaction when its main purpose is humor, sarcasm, fandom, social reaction, or commentary about users, media, language, or community behavior rather than a sincere football evaluation. | "lmao. just Pep things."<br><br>"The post-match thread is just therapy with flairs." |

The hardest boundary is between Evidence-backed analysis and Reasoned football take. A comment with one observation is usually reasoned; a comment with multiple match details, tactical mechanisms, or statistics is evidence-backed. Another hard boundary is Banter/meta vs. Unsubstantiated hot take, because short comments can look similar unless the main purpose is clearly humor or social reaction.

## Data

The original collected assignment dataset is:

`data/soccer_labeled_comments.csv`

It contains 200 public `r/soccer` examples with `text`, `label`, and `notes` columns.

| Label | Original count |
|---|---:|
| Unsubstantiated hot take | 105 |
| Reasoned football take | 59 |
| Evidence-backed analysis | 24 |
| Banter or meta reaction | 12 |
| Total | 200 |

The largest original class is 52.5% of the dataset, which is under the 70% imbalance limit. However, the class distribution was still practically imbalanced, especially for Banter/meta and Evidence-backed analysis.

I also used a balanced experimental dataset:

`data/soccer_labeled_comments_balanced.csv`

This file is an experimental balancing file used to study model behavior after the original 200-example public-comment dataset produced weak minority-class performance. It should be interpreted separately from the original collected dataset because it was created for a balancing experiment rather than as the raw public-comment collection.

| Label | Balanced count |
|---|---:|
| Evidence-backed analysis | 105 |
| Reasoned football take | 105 |
| Unsubstantiated hot take | 105 |
| Banter or meta reaction | 105 |
| Total | 420 |

The newer model results below are from the balanced dataset run, where the notebook produced a 63-example test set.

## Difficult Annotation Examples

| Example | Possible labels | Final label | Decision |
|---|---|---|---|
| "PSG threw this tie, at 5-2 you are practically already in the final... You need to sit back and hit on the counter." | Evidence-backed analysis / Reasoned football take | Evidence-backed analysis | I labeled it Evidence-backed because it gives a tactical prescription tied to a concrete game state, scoreline, and counter-attacking explanation. |
| "There absolutely would be space for Cherki if Amad is a right wingback long term. Cherki is cheap and elite in the final third..." | Unsubstantiated hot take / Reasoned football take | Unsubstantiated hot take | I labeled it Hot take because it is mostly a transfer-fit verdict with broad claims like "cheap and elite"; it has some rationale, but not enough concrete evidence. |
| "The post-match thread is just therapy with flairs." | Banter or meta reaction / Unsubstantiated hot take | Banter or meta reaction | I labeled it Banter/meta because the target is community behavior and the main purpose is a joke, not a sincere football claim. |
| "Source: I made it the fuck up" | Banter or meta reaction / Unsubstantiated hot take | Unsubstantiated hot take | I labeled it Hot take in this dataset because it directly signals lack of evidence, but this is a weak spot in my guide because it is also clearly joking. |

## Modeling Approach

I evaluated two models:

1. A baseline prompt classifier using Groq with `llama-3.3-70b-versatile`.
2. A fine-tuned `distilbert-base-uncased` classifier trained through the project notebook workflow using Hugging Face Transformers in a Colab-style notebook environment.

The baseline prompt included the community name, the four label definitions, one example per label, and an instruction to output only the exact label name.

The main training decision was to run the fine-tuned model on the balanced 420-example file after the original imbalanced run performed poorly on minority labels. I kept the notebook training setup fixed and changed the data distribution because the earlier model behavior showed a class-collapse problem: it learned to overpredict the most common label instead of learning the intended boundaries. The balanced run produced a 63-example test set with nearly equal support per class, which made macro F1 and per-class recall much more meaningful.

## Evaluation Metrics

Accuracy alone is not enough for this task. The original dataset was imbalanced, and a model can look acceptable by overpredicting the majority class. I therefore report per-class precision, recall, F1, macro averages, weighted averages, and a confusion matrix.

The run summary is saved in [`evaluation_results.json`](evaluation_results.json), including baseline accuracy, fine-tuned accuracy, improvement, test-set size, label map, and model name.

## Baseline Results

Overall baseline accuracy: **0.635** on **63/63 parseable responses**.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Evidence-backed analysis | 1.00 | 0.44 | 0.61 | 16 |
| Reasoned football take | 0.52 | 0.81 | 0.63 | 16 |
| Unsubstantiated hot take | 1.00 | 0.31 | 0.48 | 16 |
| Banter or meta reaction | 0.58 | 1.00 | 0.73 | 15 |
| Accuracy |  |  | 0.63 | 63 |
| Macro avg | 0.77 | 0.64 | 0.61 | 63 |
| Weighted avg | 0.78 | 0.63 | 0.61 | 63 |

The baseline model used all four labels and had strong precision for Evidence-backed analysis and Unsubstantiated hot take. Its main weakness was recall: it missed many Evidence-backed and Hot take examples, often shifting them into broader-looking labels like Reasoned take or Banter/meta.

## Fine-Tuned Model Results

Overall fine-tuned model accuracy: **0.857** on the 63-example test set.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Evidence-backed analysis | 1.00 | 1.00 | 1.00 | 16 |
| Reasoned football take | 0.92 | 0.75 | 0.83 | 16 |
| Unsubstantiated hot take | 0.72 | 0.81 | 0.76 | 16 |
| Banter or meta reaction | 0.81 | 0.87 | 0.84 | 15 |
| Accuracy |  |  | 0.86 | 63 |
| Macro avg | 0.86 | 0.86 | 0.86 | 63 |
| Weighted avg | 0.87 | 0.86 | 0.86 | 63 |

The fine-tuned model improved substantially over the baseline. Most importantly, macro F1 rose from **0.61** to **0.86**, meaning the improvement was not just majority-class accuracy. Evidence-backed analysis became the strongest class, with perfect precision and recall on this test split.

## Fine-Tuned Confusion Matrix

Rows are true labels. Columns are predicted labels.

The matrix is saved as [`confusion_matrix.png`](confusion_matrix.png) and embedded below. It is also written out as a markdown table so the README is readable without opening the image.

![Fine-tuned model confusion matrix](confusion_matrix.png)

| True label \\ Predicted label | Evidence-backed analysis | Reasoned football take | Unsubstantiated hot take | Banter or meta reaction |
|---|---:|---:|---:|---:|
| Evidence-backed analysis | 16 | 0 | 0 | 0 |
| Reasoned football take | 0 | 12 | 3 | 1 |
| Unsubstantiated hot take | 0 | 1 | 13 | 2 |
| Banter or meta reaction | 0 | 0 | 2 | 13 |

The main remaining error pattern is no longer model collapse. Instead, the errors are concentrated around nearby discourse boundaries:

- Reasoned football take sometimes becomes Unsubstantiated hot take.
- Unsubstantiated hot take sometimes becomes Banter/meta.
- Banter/meta sometimes becomes Unsubstantiated hot take.

That makes sense for this task because short comments, jokes, and lightly supported opinions often share surface features.

## Error Analysis

The fine-tuned model made **9 wrong predictions out of 63**. The full wrong-prediction list I logged is:

| # | Short text | True label | Predicted label | Confidence |
|---:|---|---|---|---:|
| 1 | "Like buying Zirkzee after buying Hojlund a season before?..." | Reasoned football take | Unsubstantiated hot take | 0.34 |
| 2 | "Imagine making a movie about all that..." | Reasoned football take | Banter or meta reaction | 0.36 |
| 3 | "What if Redditors weren't exhausting melts?..." | Reasoned football take | Unsubstantiated hot take | 0.31 |
| 4 | "I did think it was sarcasm..." | Reasoned football take | Unsubstantiated hot take | 0.32 |
| 5 | "Pretty much the standard set by this point..." | Unsubstantiated hot take | Banter or meta reaction | 0.33 |
| 6 | "If you want more sponsors on the kit..." | Unsubstantiated hot take | Banter or meta reaction | 0.31 |
| 7 | "There absolutely would be space for Cherki..." | Unsubstantiated hot take | Reasoned football take | 0.41 |
| 8 | "Kid's hair is cool with the Barca colours." | Banter or meta reaction | Unsubstantiated hot take | 0.34 |
| 9 | "The post-match thread is just therapy with flairs." | Banter or meta reaction | Unsubstantiated hot take | 0.31 |

### Wrong Example 1: Reasoned Take Predicted As Hot Take

Text:

> "Like buying Zirkzee after buying Hojlund a season before? I don't remember Hojlund being injured either. All this while also buying Chido from us who was on the bench."

True label: **Reasoned football take**  
Fine-tuned prediction: **Unsubstantiated hot take**  
Confidence: **0.34**

This error confuses Reasoned football take with Unsubstantiated hot take. The comment is written as a skeptical question, so it has the tone of a hot take. But it does include a reasoned roster argument: the user points to a sequence of purchases and asks why another forward was needed. The boundary is hard because the evidence is contextual and compact rather than a statistic or a fully explained tactical mechanism.

To fix this, I would add more short transfer-window comments where a post uses questions, sarcasm, or incomplete sentences but still contains a real reason.

### Wrong Example 2: Reasoned Take Predicted As Banter

Text:

> "Imagine making a movie about all that. It all sounds so unbelievable but then in the middle of the movie the owner dies in a helicopter crash outside the stadium as the players look on."

True label: **Reasoned football take**  
Fine-tuned prediction: **Banter or meta reaction**  
Confidence: **0.36**

This error comes from story-like language. The post is making a sincere observation that the real events sound unbelievable enough for a movie, but the phrasing is dramatic and conversational. The model likely learned that "imagine..." and exaggerated narrative framing often signal Banter/meta.

This is partly a data problem. I need more serious-but-expressive comments so the model does not treat all dramatic phrasing as humor.

### Wrong Example 3: Banter Predicted As Hot Take

Text:

> "The post-match thread is just therapy with flairs."

True label: **Banter or meta reaction**  
Fine-tuned prediction: **Unsubstantiated hot take**  
Confidence: **0.31**

This error confuses Banter/meta with Unsubstantiated hot take. The comment has a claim-like structure, but its target is the community itself, not football performance. The model likely saw an unsupported generalization and chose Hot take, while the intended label depends on recognizing the meta-discussion target.

To fix this, the dataset needs more community-directed jokes and meta-comments, especially short ones without obvious laughter markers like "lol" or emojis.

### Systematic Error Pattern

The strongest systematic pattern is that **none of the errors involve Evidence-backed analysis**. All 16 Evidence-backed test examples were classified correctly. The remaining mistakes are concentrated in two nearby boundaries:

- **Reasoned football take vs. Unsubstantiated hot take:** 4 total errors across the pair, including 3 Reasoned examples predicted as Hot take.
- **Unsubstantiated hot take vs. Banter/meta:** 4 total errors across the pair, split evenly across both directions.

This shows the model learned the "evidence" boundary best, probably because statistics and multiple concrete observations are easy signals. It struggled more with communicative purpose: whether a short unsupported sentence is a sincere football claim, a light joke, or a compact reasoned argument.

## Confidence Calibration

The available confidence log contains confidence values for the **9 wrong predictions**. Those wrong predictions were all low-confidence:

| Group | Count | Min confidence | Mean confidence | Max confidence |
|---|---:|---:|---:|---:|
| Wrong predictions | 9 | 0.31 | 0.34 | 0.41 |

This is a useful partial calibration result: in the logged errors, every mistake had confidence below **0.42**. A real community tool could route predictions below **0.45** to human review instead of using them automatically.

This is not a complete calibration curve because the pasted output did not include confidence values for the 54 correct predictions. For a full stretch-feature version, I would export every test prediction with `true_label`, `predicted_label`, `confidence`, and `is_correct`, then run `calibration_analysis.py` to compare accuracy in confidence bins such as 0.30-0.45, 0.45-0.60, 0.60-0.75, and 0.75-1.00.

## Sample Classifications

These are sample fine-tuned predictions from the logged output. The rows below include the exact confidence values available from the run output. The pasted confidence log contained the wrong predictions, so the sample table is mostly useful for explaining the model's low-confidence failure cases.

| Example text | Fine-tuned prediction | Confidence |
|---|---|---:|
| "Like buying Zirkzee after buying Hojlund a season before?..." | Unsubstantiated hot take | 0.34 |
| "Imagine making a movie about all that..." | Banter or meta reaction | 0.36 |
| "There absolutely would be space for Cherki..." | Reasoned football take | 0.41 |
| "Kid's hair is cool with the Barca colours." | Unsubstantiated hot take | 0.34 |
| "The post-match thread is just therapy with flairs." | Unsubstantiated hot take | 0.31 |

The Cherki prediction is understandable even though it is wrong: the post mentions role fit, final-third quality, and work-rate concerns, which are exactly the kinds of reasons that often indicate a Reasoned football take. I labeled it Unsubstantiated hot take because the support is still mostly broad transfer opinion rather than concrete evidence.

A clearly correct example from the same test setup is an Evidence-backed analysis post such as the Newcastle/Arsenal "robbery" comment with shots, shots on target, possession, and xG. The model's perfect Evidence-backed recall in the confusion matrix means that type of example was handled correctly, and the prediction is reasonable because the comment directly uses concrete match statistics to support the conclusion.

## Deployed Interface Source

I added `app.py`, a small Gradio interface source file. It accepts a new post as input and displays the predicted label plus confidence scores for all four labels. It expects a saved Hugging Face sequence-classification model directory from the notebook, for example:

```bash
python3 app.py --model-dir ./fine_tuned_soccer_model
```

If Gradio reports that ports `7860-7959` are busy, run it on a specific open port:

```bash
python3 app.py --model-dir ./fine_tuned_soccer_model --server-port 8010
```

If that folder does not exist yet, save the fine-tuned model and tokenizer from the notebook first:

```python
model.save_pretrained("fine_tuned_soccer_model")
tokenizer.save_pretrained("fine_tuned_soccer_model")
```

The source file is meant to satisfy the deployed-interface stretch requirement when run with the exported fine-tuned model.

## Inter-Annotator Reliability

I am not claiming the inter-annotator reliability stretch point yet because it requires a second person to independently label 30+ examples. The honest way to complete it would be to give another person 30 held-out comments, have them assign one of the four labels without seeing my labels, then report percentage agreement or Cohen's kappa and discuss disagreements.

I added `inter_annotator_reliability.py` so this can be calculated once a `second_label` column exists:

```bash
python3 inter_annotator_reliability.py data/inter_annotator_sample.csv
```

## What The Model Captured vs. What I Intended

The updated fine-tuned model captured the intended task much better than the earlier imbalanced run. It learned that Evidence-backed analysis is not just "long text"; it often includes statistics, tactical mechanisms, and multiple concrete observations. It also learned Banter/meta better once the dataset had many more examples.

The remaining gap is the boundary between discourse function and surface tone. The model still sometimes treats short reasoned comments as unsupported hot takes, and it can confuse joke-like hot takes with Banter/meta. This suggests the model is partly relying on surface cues such as length, profanity, and joke structure, while the intended decision boundary is about communicative purpose and support.

## What I Would Change

The biggest improvement would be more real examples around the hard edges:

- Short Reasoned football takes with exactly one concrete reason.
- Hot takes that are short but sincere rather than joking.
- Banter/meta comments that use claim-like language but are really about the community.
- Evidence-backed comments that are informal, sarcastic, or profane but still supported.

I would also make the label hierarchy more explicit in the annotation guide, especially for posts that are both funny and unsupported.

## Spec Reflection

One way the spec helped was by requiring metrics beyond accuracy. In the first imbalanced run, accuracy alone made the fine-tuned model look better than it was. Macro F1 and the confusion matrix showed that it had collapsed into one label. That pushed me to inspect the data distribution and test a more balanced dataset.

One way my implementation diverged from the original plan was that I created a balanced experimental dataset after seeing poor minority-class performance. The original plan focused on a 200-example public-comment dataset. The balanced experiment was useful for learning how class distribution affects the model, but it changes the nature of the dataset and should be interpreted separately from the original collection.

## AI Usage

I used AI assistance in several specific places.

1. Planning and label refinement: I directed the AI tool to turn the project requirements into a `planning.md` structure for the `r/soccer` classification task. It produced sections for community choice, labels, hard edge cases, data collection, metrics, success criteria, and AI tool usage. I reviewed the output and kept the four-label design, then tightened the Evidence-backed vs. Reasoned boundary.

2. Candidate collection support: I directed the AI tool to write a script for collecting likely Evidence-backed analysis candidates from public Reddit pages. The initial script used Reddit JSON search, which was blocked, so I directed it to revise the script to use RSS search and old Reddit HTML fallback. I manually reviewed the candidate comments and did not include obvious false positives such as jokes.

3. Annotation/data balancing support: I used AI assistance while balancing the experimental dataset and while identifying stronger Evidence-backed analysis candidates. I treated the balanced file as an experiment separate from the original 200 public examples, and I overrode examples that were clearly Banter/meta or too light to count as analysis.

## Repository Files

| File | Purpose |
|---|---|
| `planning.md` | Planning document with community, labels, edge cases, data collection plan, metrics, success criteria, and AI tool plan. |
| `data/soccer_labeled_comments.csv` | Original 200-example dataset. |
| `data/soccer_labeled_comments_balanced.csv` | Balanced experimental dataset used for the newer 63-example test run. |
| `evaluation_results.json` | Saved summary of baseline accuracy, fine-tuned accuracy, improvement, test size, label map, model name, confusion matrix, and wrong-prediction confidence summary. |
| `confusion_matrix.png` | Saved fine-tuned confusion matrix image. |
| `app.py` | Gradio interface source for entering a new post and displaying predicted label plus confidence. |
| `calibration_analysis.py` | Helper for turning exported prediction confidences into a calibration table. |
| `inter_annotator_reliability.py` | Helper for computing percent agreement and Cohen's kappa after a second annotator labels examples. |
| `README.md` | Evaluation report and project reflection. |
