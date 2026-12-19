import { count, fold, make } from "./investigation-ui.js";

const points = value => value == null ? "Unscored" : value.toFixed(1);

export function comparePublicScores(result, before, after) {
  const left = result.rankings.find(row => row.recipe === before);
  const right = result.rankings.find(row => row.recipe === after);
  if (!left || !right || before === after) return null;
  const first = result.outcomes.filter(item => item.recipe === before && !item.reserved);
  const second = result.outcomes.filter(item => item.recipe === after && !item.reserved);
  const detail = make("section");
  detail.append(make("p", result.reviewer_model + " · Each pair starts from the same pre-input checkpoint. " +
    "The score averages these public replies, including time and tokens. The captured input picker controls the triage prompt comparison."));
  if (left.development != null && right.development != null && first.length && first.length === second.length) {
    const profile = result.profile;
    const total = profile.latency.weight + profile.tokens.weight + profile.aspects.reduce((sum, a) => sum + a.weight, 0);
    let qualityDelta = 0;
    for (const aspect of profile.aspects) {
      const average = group => group.reduce((sum, o) => sum + o.review.ratings.find(r => r.aspect === aspect.id).rating, 0) / group.length;
      qualityDelta += (average(second) - average(first)) / 4 * aspect.weight * 100 / total;
    }
    const signed = n => (n > 0 ? "+" : "") + n.toFixed(1);
    detail.append(make("p", "Score difference · " + signed(qualityDelta) + " points from reviewer ratings · " +
      signed(right.development - left.development - qualityDelta) + " from latency and token costs."));
  }
  for (const a of first) {
    const b = second.find(item => item.case === a.case);
    if (!b) continue;
    const pair = make("section");
    pair.append(make("p", a.public.message.speaker + " · " + a.public.message.content), replyEvidence(a), replyEvidence(b));
    const ratings = a.review.ratings.map(rating => {
      const other = b.review.ratings.find(item => item.aspect === rating.aspect);
      return rating.aspect + " " + rating.rating + " → " + other.rating;
    });
    pair.prepend(make("p", ratings.join(" · ") + " (out of 4)"),
      make("p", "Elapsed " + a.public.elapsed_seconds.toFixed(1) + " → " + b.public.elapsed_seconds.toFixed(1) + " s · Tokens " +
        (a.tokens == null ? "unavailable" : count(a.tokens)) + " → " + (b.tokens == null ? "unavailable" : count(b.tokens))));
    detail.append(fold("Input " + a.case + " · " + points(a.score) + " → " + points(b.score), pair));
  }
  return fold("Public reply score · " + before + " " + points(left.development) + " → " + after + " " +
    points(right.development) + " · " + first.length + " development " + (first.length === 1 ? "input" : "inputs"), detail);
}

function replyEvidence(item) {
  const proof = make("article");
  const reply = item.public.reply;
  proof.append(make("h4", reply?.speaker || "No public reply"),
    make("p", reply?.content || "The participant settled without sending a reply."),
    make("p", item.public.elapsed_seconds.toFixed(1) + " seconds · " +
      (item.tokens == null ? "Token usage unavailable" : count(item.tokens) + " measured tokens"), "inv-note"));
  for (const rating of item.review.ratings)
    proof.append(make("p", rating.aspect + " · " + rating.rating + "/4 · " + rating.reason));
  return fold(item.recipe + " · " + points(item.score), proof);
}

export function publicReplyProgress(progress) {
  const panel = make("section", null, "inv-scorecard");
  panel.append(make("p", progress.completed + " of " + progress.total + " replies evaluated · Reviewer " + progress.reviewer_model));
  if (progress.outcome) {
    const message = progress.outcome.public.message;
    panel.append(make("h4", message.speaker), make("p", message.content), replyEvidence(progress.outcome));
  }
  return fold("Public reply evaluation in progress", panel, true);
}

export function publicReplyStudy(result) {
  const panel = make("section", null, "inv-scorecard");
  const profile = result.profile;
  const total = profile.latency.weight + profile.tokens.weight + profile.aspects.reduce((sum, item) => sum + item.weight, 0);
  const weights = [...profile.aspects, {id: "Latency", weight: profile.latency.weight},
    {id: "Tokens", weight: profile.tokens.weight}];
  const inputs = new Map(result.outcomes.map(item => [item.case, item]));
  const reserved = [...inputs.values()].filter(item => item.reserved).length;
  panel.append(make("p", "Reviewer " + result.reviewer_model +
    (result.development_winner ? " · Development leader " + result.development_winner : " · No eligible development leader")),
    make("p", (inputs.size - reserved) + " development inputs · " + reserved + " reserved " + (reserved === 1 ? "input" : "inputs")));
  const rubric = make("div");
  for (const aspect of profile.aspects) rubric.append(make("p", aspect.id + " · " + aspect.rubric));
  rubric.append(make("p", "Full latency credit through " + profile.latency.full_credit_at + " seconds. " +
    "Full token credit through " + count(profile.tokens.full_credit_at) + " measured tokens. " +
    "Above either target, its credit falls in proportion to the overage."));
  panel.append(make("p", weights.map(item => item.id + " " + Math.round(100 * item.weight / total) + "%").join(" · ")),
    fold("Scoring rubric", rubric));
  const table = make("table");
  table.setAttribute("aria-label", "Public reply scores");
  const header = make("tr");
  const aspectColumns = profile.aspects.map(aspect => aspect.id[0].toUpperCase() + aspect.id.slice(1) + " / 4");
  for (const label of ["Version", "Development / 100", "Reserved / 100", ...aspectColumns, "Mean seconds", "Mean tokens", "Gate failures"]) {
    const cell = make("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  table.createTHead().append(header);
  const body = table.createTBody();
  for (const row of result.rankings) {
    const version = make("th", row.recipe);
    version.scope = "row";
    const failures = [...row.gate_failures, ...row.confirmation_failures.map(value => "Reserved case · " + value)];
    const development = result.outcomes.filter(item => item.recipe === row.recipe && !item.reserved);
    const components = profile.aspects.map(aspect => {
      const ratings = development.flatMap(item => item.review.ratings.filter(rating => rating.aspect === aspect.id));
      return make("td", points(ratings.length ? ratings.reduce((sum, item) => sum + item.rating, 0) / ratings.length : null));
    });
    const seconds = development.length
      ? development.reduce((sum, item) => sum + item.public.elapsed_seconds, 0) / development.length : null;
    const tokens = development.length && development.every(item => Number.isFinite(item.tokens))
      ? development.reduce((sum, item) => sum + item.tokens, 0) / development.length : null;
    body.insertRow().append(version, make("td", points(row.development)), make("td", points(row.confirmation)),
      ...components, make("td", points(seconds)), make("td", tokens == null ? "Unavailable" : count(Math.round(tokens))),
      make("td", failures.join(" ") || "None"));
  }
  const wrap = make("div", null, "inv-score-table");
  wrap.append(table);
  panel.append(wrap);
  const cases = make("select");
  for (const [index, item] of inputs) {
    const conversation = item.conversation ? " · " + item.conversation : "";
    cases.add(new Option("Input " + index + conversation + (item.reserved ? " · Reserved" : " · Development"), String(index)));
  }
  const choice = make("label", "Inspect replies for ");
  choice.append(cases);
  const evidence = make("div");
  function show() {
    const group = result.outcomes.filter(outcome => String(outcome.case) === cases.value);
    if (!group.length) return;
    evidence.replaceChildren(make("h4", group[0].public.message.speaker), make("p", group[0].public.message.content));
    for (const item of group) evidence.append(replyEvidence(item));
  }
  cases.onchange = show;
  show();
  panel.append(choice, evidence);
  return fold("Public reply evaluation", panel, true);
}
