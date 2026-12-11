// One line alignment drives both views. The line numbers refer to the full exported YAML.
import { make } from "./investigation-ui.js";

function cell(line, text, sign, kind) {
  const side = make("div", null, "yaml-line " + kind);
  side.append(
    make("span", line == null ? "" : line + 1, "yaml-number"),
    make("span", sign, "yaml-sign"),
    make("code", text),
  );
  return side;
}

export function showRecipeDiff(host, data, split, beforeName, afterName) {
  host.replaceChildren();
  if (!data) {
    host.append(make("p", "One of these recipe versions has no saved YAML.", "inv-note"));
    return;
  }
  const changed = data.changes.filter((c) => c.kind !== "equal");
  const tools = make("div", null, "yaml-tools");
  const all = make("input");
  all.type = "checkbox";
  all.checked = !changed.length;
  const label = make("label");
  label.append(all, "Show all lines");
  const format = make("small", "Normalized YAML");
  format.title =
    "Both saved recipes use the same export format here. An older downloaded file can use different quoting or line breaks.";
  tools.append(
    make(
      "strong",
      changed.length ? changed.length + (changed.length === 1 ? " change" : " changes") : "Identical YAML",
    ),
    label,
    format,
  );
  const view = make("div", null, "yaml-view" + (split ? " split" : ""));
  view.tabIndex = 0;
  view.ariaLabel = split ? "Side-by-side recipe YAML" : "Unified recipe YAML";
  const lines = make("div", null, "yaml-lines");
  const names = make("div", null, "yaml-names");
  names.append(make("span", "− Before · " + beforeName), make("span", "+ After · " + afterName));
  view.append(names, lines);
  host.append(tools, view);
  function draw() {
    const body = document.createDocumentFragment();
    function equalRow(before, after) {
      const row = make("div", null, "yaml-row");
      if (split)
        row.append(cell(before, data.before[before], "", "same"), cell(after, data.after[after], "", "same"));
      else {
        row.append(make("span", before + 1, "yaml-number"), cell(after, data.after[after], "", "same"));
      }
      return row;
    }
    for (const change of data.changes) {
      const { before_start: b, before_end: endB, after_start: a, after_end: endA } = change;
      if (change.kind === "equal") {
        for (let i = 0; i < endB - b; i++) {
          if (!all.checked && i === 3 && endB - b > 9) {
            const hidden = endB - b - 6;
            const expand = make("button", "Show " + hidden + " unchanged lines", "yaml-expand");
            expand.onclick = () => {
              const rows = document.createDocumentFragment();
              for (let j = 3; j < 3 + hidden; j++) rows.append(equalRow(b + j, a + j));
              expand.replaceWith(rows);
            };
            body.append(expand);
            i += hidden - 1;
          } else body.append(equalRow(b + i, a + i));
        }
      } else if (split) {
        for (let i = 0; i < Math.max(endB - b, endA - a); i++) {
          const row = make("div", null, "yaml-row");
          row.append(
            i < endB - b ? cell(b + i, data.before[b + i], "−", "removed") : cell(null, "", "", "blank"),
            i < endA - a ? cell(a + i, data.after[a + i], "+", "added") : cell(null, "", "", "blank"),
          );
          body.append(row);
        }
      } else {
        for (let i = b; i < endB; i++) {
          const row = make("div", null, "yaml-row removed");
          row.append(make("span", i + 1, "yaml-number"), cell(null, data.before[i], "−", "removed"));
          body.append(row);
        }
        for (let i = a; i < endA; i++) {
          const row = make("div", null, "yaml-row added");
          row.append(make("span", "", "yaml-number"), cell(i, data.after[i], "+", "added"));
          body.append(row);
        }
      }
    }
    lines.replaceChildren(body);
  }
  all.onchange = draw;
  draw();
}
