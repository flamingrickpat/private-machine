import { fold, make } from "./investigation-ui.js";

function lineDiff(lines, identical) {
  if (!lines.length) return make("p", identical, "inv-note");
  const view = make("pre", null, "projection-diff");
  view.tabIndex = 0;
  for (const line of lines.slice(2)) {
    const style = line.startsWith("+") ? "added" : line.startsWith("-") ? "removed" :
      line.startsWith("@@") ? "location" : "";
    view.append(make("span", line + "\n", style));
  }
  return view;
}

export function renderedChanges(comparison, before, after) {
  const body = comparison.lines.slice(2);
  const added = body.filter(line => line.startsWith("+")).length;
  const removed = body.filter(line => line.startsWith("-")).length;
  const panel = make("section");
  panel.append(make("p", "− " + before + " · + " + after + " · " + removed + " lines removed · " + added + " added", "inv-note"),
    lineDiff(comparison.lines, "Both recorded prompts contain the same text."));
  return fold("Changes in the recorded prompt", panel, true);
}

export function rendererChanges(comparison) {
  const panel = make("section");
  for (const [label, source] of [["Before", comparison.before], ["After", comparison.after]]) {
    for (const file of source.files) for (const symbol of file.symbols) {
      if (symbol.kind === "recipe declaration") panel.append(make("p",
        label + " · " + file.path + ":" + symbol.line + " · " + symbol.code.trim()));
    }
  }
  panel.append(make("p", "Branches show what each projection selects. Input-dependent branches retain their conditions. " +
    "An observed renderer has a recorded return for this build.", "inv-note"));
  panel.append(lineDiff(comparison.lines, "The available renderer source shows no differences."));
  for (const [label, source] of [["Before", comparison.before], ["After", comparison.after]]) {
    const files = make("div");
    if (source.warning) files.append(make("p", source.warning, "inv-note"));
    for (const file of source.files) {
      const code = make("div");
      code.append(make("p", [file.state, file.commit && "Commit " + file.commit.slice(0, 12),
        "SHA-256 " + file.digest.slice(0, 12)].filter(Boolean).join(" · "), "inv-note"));
      for (const symbol of file.symbols) {
        code.append(make("h5", symbol.symbol + " · " + symbol.kind + " · line " + symbol.line +
          (symbol.condition ? " · " + symbol.condition : "")),
          make("pre", symbol.code, "projection-diff"));
      }
      files.append(fold(file.path + " · " + file.origin, code));
    }
    const observation = source.observation == null ? "" : " · Render observation #" + source.observation;
    panel.append(fold(label + " · " + (source.projection || "Default projection") + observation + " · Source files", files));
  }
  const selectors = comparison.after.files.filter(file => file.symbols.some(symbol => symbol.kind === "selector"));
  const paths = selectors.map(file => file.path).join(", ");
  return fold("Renderer implementation diff" + (paths ? " · " + paths : ""), panel);
}
