// Only semantic stored record IDs get an inspector link. Keep captured text and raw wire bodies exact.
import { link } from "./investigation-ui.js";

export function knoxelLink(id, label) {
  return link(label ?? "#" + id, "record/" + id, {});
}

const kindColors = ["#256694", "#70579f", "#a25b33", "#307467", "#9b4b73", "#596f3a", "#456486"];
// Keep the most frequent entries in mixed evidence lists distinguishable across every view.
const recordedColors = new Map([
  ["Dialogue", "#326da4"], ["Thought", "#7655a1"], ["SubjectiveExperience", "#277869"],
  ["StateUpdate", "#95651a"], ["appraisal", "#ad4d48"], ["AttentionFocus", "#68752d"],
  ["Entity", "#934774"], ["Intention", "#94552c"], ["ActionSchema", "#5368a2"],
  ["Stimulus", "#337486"], ["SemanticRecordKnoxel", "#4b6580"],
]);
export function kindColor(kind) {
  if (recordedColors.has(kind)) return recordedColors.get(kind);
  let code = 0;
  for (const character of kind) code = (code * 31 + character.charCodeAt(0)) >>> 0;
  return kindColors[code % kindColors.length];
}

export function typeColor(type) {
  if (type.kind === "Feature") return kindColor(type.feature_subtype || type.subtype || type.kind);
  return kindColor(type.kind);
}
