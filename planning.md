# Classification Planning

## Community

I chose **r/soccer**, a large public Reddit community for global football discussion. I chose it because the same community contains live-match reactions, post-match analysis, transfer arguments, player comparisons, tactical claims, league debates, jokes, and meta-commentary about fans or media. That makes it a strong fit for a classification task because the discourse is not one-note: comments range from detailed evidence-backed reasoning to short unsupported verdicts and pure banter.

This community is also useful because the labels reflect a real moderation or community-tool problem. A classifier could help surface higher-quality football analysis, separate sincere football claims from jokes, and identify unsupported hot takes without needing to judge whether a user is "right" about football.

## Labels

### Evidence-backed analysis

**Definition:** A post is evidence-backed analysis when it makes a football claim and supports it with multiple concrete observations, a specific statistic, or a clear explanation of how the evidence supports the claim.

**Example posts:**

1. "Tudor has not impressed because his main strength is supposed to be applying a style quickly, but after two months the team still looks disorganized and is only fourth because the other contenders keep dropping points too."
2. "Yamal is close to double digits in both goals and assists, and that is realistic because he takes a high volume of shots every match."

### Reasoned football take

**Definition:** A post is a reasoned football take when it gives a sincere football evaluation with at least one reason, observation, or causal explanation, but not enough support to qualify as evidence-backed analysis.

**Example posts:**

1. "His positioning is off because he hops left before jumping, and if he started slightly farther left he probably reaches the slow shot."
2. "The Premier League makes the most money because it attracts the most viewers, and it attracts viewers partly because it usually has the highest player quality."

### Unsubstantiated hot take

**Definition:** A post is an unsubstantiated hot take when it gives a football verdict, prediction, criticism, or factual-sounding claim without a meaningful reason or concrete support.

**Example posts:**

1. "This is on Kroes."
2. "He was absolutely good enough for Barcelona."

### Banter or meta reaction

**Definition:** A post is banter or meta reaction when its main purpose is humor, sarcasm, fandom, social reaction, or commentary about users, media, language, or community behavior rather than a sincere football evaluation.

**Example posts:**

1. "lmao. just Pep things."
2. "An Englishman speaking a foreign language? Surely not!"

## Hard Edge Cases

The hardest edge cases will be posts that contain both a football claim and a joke or sarcastic tone. For example, "We are not paying 5m for a 40 year old lol. The Milner ship sailed" is partly a transfer opinion and partly banter. I will handle these by labeling the main communicative purpose: if the post is mainly making an evaluative football claim, it is a hot take or reasoned take; if the point is mainly a joke, meme, or social reaction, it is banter or meta reaction.

Another difficult boundary is **Evidence-backed analysis** vs. **Reasoned football take**. A post with one observation, such as "His positioning is off because he hops left before jumping," is reasoned but not fully evidence-backed. To label a post as evidence-backed analysis, I will require either multiple concrete observations or one specific statistic/source plus an explanation.

The third difficult boundary is **Reasoned football take** vs. **Unsubstantiated hot take**. A claim like "He was good enough for Barcelona" is a hot take by itself, but "He was good enough for Barcelona because he already succeeded in Germany and Italy" becomes a reasoned take. During annotation, I will mark uncertain examples in an `annotation_notes` field and revisit them after each batch of 25 examples to keep the boundary consistent.

## Data Collection Plan

I will collect examples from r/soccer Daily Discussion threads, match threads, post-match threads, transfer/news discussion threads, and comment chains under major league or Champions League posts. I will use English-language, non-deleted comments and exclude bot posts, moderator reminders, single-word reactions, and comments that cannot be understood without missing context.

The target dataset is **200 labeled examples**, balanced as closely as possible:

- Evidence-backed analysis: 50 examples
- Reasoned football take: 50 examples
- Unsubstantiated hot take: 50 examples
- Banter or meta reaction: 50 examples

Because a natural sample from r/soccer is likely to overrepresent short hot takes, I will start with broad collection and then use targeted sampling to fill underrepresented labels. If a label has fewer than 35 examples after 200 collected comments, I will collect an additional targeted batch from threads where that label is more likely to appear. For evidence-backed analysis, I will prioritize post-match tactical comments, longer Daily Discussion arguments, and statistics-heavy player debates. For banter/meta reaction, I will sample live match threads and heavily upvoted joke chains. If a label is still under 35 after targeted collection, I will either merge it with the nearest label or revise the definition before training rather than pretending the classifier has enough data.

## Evaluation Metrics

Accuracy alone is not enough because the labels will not appear equally often in natural r/soccer data. A model that mostly predicts "Unsubstantiated hot take" could get a misleading accuracy score while failing on analysis and banter.

I will use these metrics:

- **Macro F1:** This is the primary metric because it gives each label equal importance even when the dataset is imbalanced.
- **Per-label precision and recall:** These are needed because the cost of mistakes differs by label. For example, low precision on Evidence-backed analysis would incorrectly promote unsupported comments, while low recall would fail to surface useful analysis.
- **Confusion matrix:** This will show whether most errors happen at expected boundaries, especially Evidence-backed analysis vs. Reasoned football take and Reasoned football take vs. Unsubstantiated hot take.
- **Weighted F1 and accuracy:** These will be secondary overall-health metrics that show performance on the actual class distribution.

I will evaluate on a held-out test set of at least 20% of the data, stratified by label if the final label counts allow it.

## Definition of Success

This classifier would be genuinely useful if it can separate supported analysis, ordinary reasoned takes, unsupported hot takes, and banter well enough to help organize community discussion without replacing human judgment.

For the project, I will consider the model successful if it reaches:

- Macro F1 of at least 0.70 on the held-out test set.
- Weighted F1 of at least 0.78.
- Per-label F1 of at least 0.60 for every label.
- Evidence-backed analysis precision of at least 0.70, because falsely promoting weak comments as analysis would make the tool less trustworthy.
- No single off-diagonal confusion-matrix cell accounts for more than 35% of all errors.

For deployment in a real community tool, "good enough" would be stricter: macro F1 of at least 0.78, every label above 0.68 F1, and a human-review path for low-confidence predictions. In deployment, I would use the classifier to sort or flag comments, not to automatically punish users.

These criteria are specific enough to evaluate objectively: after testing, I can calculate each metric and directly decide whether the model met the target.

## AI Tool Plan

### Label stress-testing

Before final annotation, I will give an AI tool the four label definitions, the mutual-exclusivity rules, and the edge-case descriptions. I will ask it to generate 5-10 boundary posts across these pairs: Evidence-backed analysis vs. Reasoned football take, Reasoned football take vs. Unsubstantiated hot take, and Unsubstantiated hot take vs. Banter or meta reaction.

I will then classify those generated posts myself. If I cannot classify them cleanly, I will tighten the definitions before annotating the full dataset. Generated stress-test posts will not be included as training or evaluation data; they are only for improving the label guide.

### Annotation assistance

I may use an LLM to pre-label batches of examples, but every final label will be human-reviewed by me. If I use pre-labeling, I will track it with fields such as `prelabel_model`, `prelabel`, `human_label`, `reviewed_by_human`, and `label_changed`. This makes it clear which examples were AI-assisted and allows me to disclose that workflow in the final AI usage section.

I will not let the LLM decide ambiguous cases automatically. Any example where the pre-label is low-confidence, conflicts with my judgment, or sits near an edge-case boundary will receive an annotation note and be reviewed again after the batch.

### Failure analysis

After model evaluation, I will collect the wrong predictions with the original post text, true label, predicted label, and confidence score if available. I will give that error list to an AI tool and ask it to identify patterns, such as sarcasm being confused with hot takes, short reasoned posts being treated as unsupported, or analysis requiring outside football knowledge.

I will verify those patterns myself by checking the original examples and the confusion matrix. I will only include a failure-analysis pattern in the write-up if I can point to multiple real misclassified examples that support it.
