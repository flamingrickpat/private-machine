import { make, fold, control, textBlock, pretty } from "./investigation-ui.js";

// Each group edits the same captured recipe. Rebuild the inputs after an import or preset.
export async function recipeEditor(root, build, live, readBuild, request, report, openResult) {
  const saved = await readBuild("recipe");
  let recipe = saved.recipe;
  const fields = make("div"),
    actions = make("div", null, "toolbar");
  const pending = make("p", null, "inv-status");
  pending.setAttribute("role", "status");
  const errors = (msg) => {
    pending.textContent = msg;
    pending.classList.add("inv-error");
  };
  const action = (name, work) => control(name, work, errors);
  const group = (name, content, opened = false) => {
    const node = fold(name, content, opened);
    fields.append(node);
    return node;
  };
  const label = (name, input) => {
    const wrap = make("label", name);
    wrap.append(input);
    return wrap;
  };
  let operation = null;
  const uuid = () => {
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    bytes[6] = (bytes[6] & 15) | 64;
    bytes[8] = (bytes[8] & 63) | 128;
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0"))
      .join("")
      .replace(/^(.{8})(.{4})(.{4})(.{4})(.{12})$/, "$1-$2-$3-$4-$5");
  };
  const cancel = action("Cancel sample", () => request("/cancel", {}, { operation_id: operation }));
  cancel.disabled = true;
  function draw() {
    const opened = new Set([...fields.children].filter((x) => x.open).map((x) => x.firstChild.textContent));
    fields.replaceChildren();
    const instructions = make("div");
    for (const block of recipe.spec.instructions || []) {
      const input = make("textarea");
      input.value = block.text;
      input.rows = Math.min(9, Math.max(3, block.text.split("\n").length));
      input.oninput = () => {
        block.text = input.value;
      };
      instructions.append(label(block.role + " · " + pretty(block.source), input));
    }
    if (!instructions.childElementCount)
      instructions.append(make("p", "This recipe has no named instruction blocks."));
    group("System instructions", instructions, true);
    const selection = make("div", null, "inv-knobs");
    function number(name, value, min, step, set) {
      const input = make("input");
      input.type = "number";
      input.value = value ?? "";
      input.min = min;
      input.step = step;
      input.onchange = () => {
        if (input.reportValidity()) set(input.value === "" ? null : input.valueAsNumber);
      };
      return label(name, input);
    }
    for (const [k, name, step] of [
      ["candidate_cap", "Maximum optional items", 1],
      ["minimum_score", "Minimum score", 0.01],
      ["lexical_weight", "Lexical weight", "any"],
      ["salience_weight", "Salience weight", "any"],
    ]) {
      const wrap = number(name, recipe.spec.params[k], 0, step, (v) => {
        recipe.spec.params[k] = v;
      });
      wrap.querySelector("input").required = true;
      selection.append(wrap);
    }
    for (const source of recipe.spec.sources || []) {
      selection.append(
        number(pretty(source.source) + " item cap", source.cap, 0, 1, (v) => {
          source.cap = v;
        }),
      );
    }
    if (build.prompt !== "needs_appraisal") group("Context selection", selection);
    const order = make("ol", null, "inv-order");
    recipe.spec.layout.forEach((source, index) => {
      const li = make("li");
      li.append(make("span", pretty(source)));
      for (const [text, delta] of [
        ["Earlier", -1],
        ["Later", 1],
      ]) {
        const to = index + delta,
          move = action(text, () => {
            recipe.spec.layout.splice(index, 1);
            recipe.spec.layout.splice(to, 0, source);
            draw();
          });
        move.setAttribute("aria-label", text + " · " + pretty(source));
        move.disabled = to < 0 || to >= recipe.spec.layout.length;
        li.append(move);
      }
      order.append(li);
    });
    if (build.prompt !== "needs_appraisal") group("Message order", order);
    const rawGroup = (name, current, save) => {
      const wrap = make("div"),
        input = make("textarea"),
        apply = action("Apply " + name.toLowerCase(), () => {
          save(JSON.parse(input.value));
          draw();
        });
      input.setAttribute("aria-label", name);
      input.rows = 8;
      input.value = JSON.stringify(current, null, 2);
      input.oninput = () => {
        input.dataset.dirty = "true";
      };
      wrap.append(input, apply);
      return group(name, wrap);
    };
    rawGroup("Sampler", recipe.generation, (data) => {
      recipe.generation = data;
    });
    const schema = rawGroup("Wire response format", recipe.generation.response_format ?? null, (v) => {
      recipe.generation.response_format = v;
    });
    schema.append(
      action("Use host validation schema", () => {
        recipe.generation.response_format = {
          type: "json_schema",
          json_schema: { name: saved.schema_name, strict: true, schema: saved.validator },
        };
        draw();
      }),
    );
    const seed = number("Sampling seed", recipe.seed, 0, 1, (v) => {
      recipe.seed = v;
    });
    seed.querySelector("input").required = true;
    group("Sampling seed", seed);
    rawGroup("Full recipe", recipe, (v) => {
      validate(v);
      recipe = v;
    });
    group("Host validation schema", textBlock(saved.validator));
    for (const node of fields.children) if (opened.has(node.firstChild.textContent)) node.open = true;
  }
  function validate(v) {
    if (!v?.spec?.params || !Array.isArray(v.spec.layout) || !v.generation || !Number.isInteger(v.seed))
      throw Error("The recipe must contain a prompt specification, generation settings and an integer seed.");
    if (v.spec.prompt_id !== build.prompt) throw Error("This recipe belongs to a different agent.");
  }
  async function run(kind) {
    if (fields.querySelector("[data-dirty=true]"))
      throw Error("Apply the edited JSON section before running the recipe.");
    for (const input of fields.querySelectorAll("input")) if (!input.reportValidity()) return;
    validate(recipe);
    operation = uuid();
    for (const btn of actions.querySelectorAll("button")) btn.disabled = true;
    cancel.disabled = kind !== "sample";
    pending.classList.remove("inv-error");
    pending.textContent =
      kind === "preview" ? "Rendering the captured input…" : "Waiting for the configured model…";
    try {
      const outcome = await request(
        "/experiment",
        {},
        { operation: kind, build: build.id, operation_id: operation, recipe },
      );
      openResult(outcome.build);
    } finally {
      operation = null;
      for (const btn of actions.querySelectorAll("button")) btn.disabled = false;
      cancel.disabled = true;
    }
  }
  const file = make("input");
  file.type = "file";
  file.accept = ".json";
  file.onchange = async () => {
    try {
      const next = JSON.parse(await file.files[0].text());
      validate(next);
      recipe = next;
      draw();
    } catch (e) {
      errors(e.message);
    }
  };
  const exportRecipe = action("Export recipe", () => {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(recipe, null, 2)], { type: "application/json" }),
    );
    const a = make("a");
    a.href = url;
    a.download = build.prompt + "-recipe.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  });
  actions.append(
    action("Preview edits", () => run("preview")),
    action("Sample model", () => run("sample")),
    cancel,
  );
  if (live) root.append(actions);
  else pending.textContent = "The captured recipe is available to inspect and export.";
  root.append(pending, fields, fold("Presets and files", make("div")));
  const files = root.lastElementChild.lastElementChild;
  if (build.prompt === "input_triage")
    files.append(action("Load chronological recipe", async () => {
      recipe = (await readBuild("chronological")).recipe;
      draw();
      report("Chronological recipe loaded.");
    }));
  files.append(exportRecipe, label("Import recipe", file));
  draw();
}
